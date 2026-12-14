from __future__ import annotations

import argparse
import os
import random
from functools import partial
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import DataLoader, DistributedSampler
from torch.utils.tensorboard import SummaryWriter

import utrmar.training_utils as misc
from utrmar.predictors.mrl_evaluator import CleanMRLRewardModel, load_mar_embedding_from_checkpoint
from utrmar.training_utils import NativeScalerWithGradNormCount as NativeScaler
from utrmar.reward_data import (
    MRLRewardDataset,
    collate_mrl_reward_batch,
    compute_reward_normalization,
    load_varylen_reward_records,
    regression_metrics,
    split_records_train_val_test,
    summarize_sequence_lengths,
)
from utrmar.run_logging import RunLogger


LENGTH_BUCKETS: tuple[tuple[str, int, int], ...] = (
    ("25_40", 25, 40),
    ("41_60", 41, 60),
    ("61_80", 61, 80),
    ("81_100", 81, 100),
)


def log_console_and_file(run_logger: RunLogger | None, message: str) -> None:
    print(message, flush=True)
    if run_logger is not None:
        run_logger.log(message)


def get_args_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser("Human varying-length MRL reward training", add_help=False)
    parser.add_argument("--mar_ckpt", required=True, type=str)
    parser.add_argument("--input_csv", default="./data/GSM4084997_varying_length_25to100.csv", type=str)
    parser.add_argument("--allowed_set", default="human", type=str)
    parser.add_argument("--seq_column", default="utr", type=str)
    parser.add_argument("--reward_column", default="rl", type=str)
    parser.add_argument("--set_column", default="set", type=str)
    parser.add_argument("--id_column", default="", type=str)
    parser.add_argument("--min_seq_len", default=25, type=int)
    parser.add_argument("--max_seq_len", default=100, type=int)
    parser.add_argument("--train_fraction", default=0.90, type=float)
    parser.add_argument("--val_fraction", default=0.05, type=float)
    parser.add_argument("--test_fraction", default=0.05, type=float)

    parser.add_argument("--batch_size", default=256, type=int)
    parser.add_argument("--epochs", default=20, type=int)
    parser.add_argument("--lr", default=1e-3, type=float)
    parser.add_argument("--weight_decay", default=0.01, type=float)
    parser.add_argument("--grad_clip", default=1.0, type=float)
    parser.add_argument("--dropout", default=0.1, type=float)
    parser.add_argument("--noise_std", default=0.01, type=float)
    parser.add_argument("--freeze_mar_backbone", action="store_true")
    parser.add_argument("--no_freeze_mar_backbone", action="store_false", dest="freeze_mar_backbone")
    parser.set_defaults(freeze_mar_backbone=True)
    parser.add_argument("--num_layers", default=3, type=int)
    parser.add_argument("--num_heads", default=8, type=int)
    parser.add_argument("--huber_delta", default=1.0, type=float)
    parser.add_argument("--patience", default=10, type=int)

    parser.add_argument("--output_dir", default="./output/reward_mrl_human_varylen/default_run", type=str)
    parser.add_argument("--log_dir", default="", type=str)
    parser.add_argument("--logs_root", default="./logs/train_reward_mrl_human_varylen", type=str)
    parser.add_argument("--run_name", default="", type=str)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", default=1, type=int)
    parser.add_argument("--resume", default="", type=str)
    parser.add_argument("--start_epoch", default=0, type=int)
    parser.add_argument("--num_workers", default=0, type=int)
    parser.add_argument("--pin_mem", action="store_true")
    parser.add_argument("--no_pin_mem", action="store_false", dest="pin_mem")
    parser.set_defaults(pin_mem=False)

    parser.add_argument("--world_size", default=1, type=int)
    parser.add_argument("--local_rank", default=-1, type=int)
    parser.add_argument("--dist_on_itp", action="store_true")
    parser.add_argument("--dist_url", default="env://")
    return parser


def gather_prediction_payload(payload: Dict[str, List[object]]) -> Dict[str, List[object]]:
    if not misc.is_dist_avail_and_initialized():
        return payload
    gathered: List[Optional[Dict[str, List[object]]]] = [None for _ in range(misc.get_world_size())]
    dist.all_gather_object(gathered, payload)
    merged: Dict[str, List[object]] = {key: [] for key in payload}
    for chunk in gathered:
        if chunk is None:
            continue
        for key, values in chunk.items():
            merged[key].extend(values)
    return merged


def compute_grouped_metrics(
    payload: Dict[str, List[object]],
    group_key: str,
) -> List[Dict[str, object]]:
    grouped: Dict[str, Dict[str, List[float]]] = {}
    for prediction, target, group in zip(payload["pred_raw"], payload["target_raw"], payload[group_key]):
        key = str(group)
        grouped.setdefault(key, {"pred": [], "target": []})
        grouped[key]["pred"].append(float(prediction))
        grouped[key]["target"].append(float(target))

    rows: List[Dict[str, object]] = []
    for key, values in sorted(grouped.items()):
        metrics = regression_metrics(values["target"], values["pred"])
        rows.append(
            {
                group_key: key,
                "count": int(metrics["count"]),
                "pearson": metrics["pearson"],
                "spearman": metrics["spearman"],
                "mae": metrics["mae"],
                "rmse": metrics["rmse"],
            }
        )
    return rows


def append_rows_to_csv(path: Path, rows: Iterable[Dict[str, object]]) -> None:
    rows = list(rows)
    if not rows:
        return
    import csv

    write_header = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        if write_header:
            writer.writeheader()
        for row in rows:
            writer.writerow(row)


def length_bucket_label(length_value: int) -> str:
    for label, min_len, max_len in LENGTH_BUCKETS:
        if min_len <= length_value <= max_len:
            return label
    return "outside_range"


def save_reward_checkpoint(
    path: Path,
    *,
    epoch: int,
    model_without_ddp: CleanMRLRewardModel,
    optimizer: torch.optim.Optimizer,
    scaler: Optional[NativeScaler],
    best_val_pearson: float,
    reward_mean: float,
    reward_std: float,
    args: argparse.Namespace,
) -> None:
    payload = {
        "epoch": epoch,
        "model": model_without_ddp.state_dict(),
        "optimizer": optimizer.state_dict(),
        "amp_scaler": None if scaler is None else scaler.state_dict(),
        "best_val_pearson": best_val_pearson,
        "reward_mean": reward_mean,
        "reward_std": reward_std,
        "reward_model_config": model_without_ddp.get_config(),
        "mar_embedding_ckpt": args.mar_ckpt,
        "data_config": {
            "input_csv": args.input_csv,
            "allowed_set": args.allowed_set,
            "min_seq_len": args.min_seq_len,
            "max_seq_len": args.max_seq_len,
            "train_fraction": args.train_fraction,
            "val_fraction": args.val_fraction,
            "test_fraction": args.test_fraction,
            "noise_std": args.noise_std,
        },
        "run_args": vars(args),
    }
    payload["reward_model_config"]["ignored_architecture_args"] = {
        "num_layers": args.num_layers,
        "num_heads": args.num_heads,
        "note": "reward human-varylen ignores num_layers/num_heads because it reuses the MAR backbone from checkpoint.",
    }
    misc.save_on_master(payload, path)


def evaluate_dataset(
    model: torch.nn.Module,
    model_without_ddp: CleanMRLRewardModel,
    data_loader: DataLoader,
    *,
    reward_mean: float,
    reward_std: float,
    huber_delta: float,
) -> Optional[Dict[str, object]]:
    model.eval()
    local_payload: Dict[str, List[object]] = {
        "pred_raw": [],
        "target_raw": [],
        "sample_id": [],
        "seq_len": [],
        "length_bucket": [],
    }
    local_loss_sum = 0.0
    local_example_count = 0
    device = next(model_without_ddp.parameters()).device

    with torch.no_grad():
        for batch in data_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            reward_norm = batch["reward_norm"].to(device)
            reward_raw = batch["reward_raw"].float().cpu().numpy()
            seq_lengths = batch["seq_len"].cpu().numpy()
            with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                pred_norm = model(input_ids=input_ids, attention_mask=attention_mask, add_noise=False)
                loss = F.huber_loss(pred_norm, reward_norm, delta=huber_delta)

            pred_raw = pred_norm.float().cpu().numpy() * reward_std + reward_mean
            local_payload["pred_raw"].extend(pred_raw.tolist())
            local_payload["target_raw"].extend(reward_raw.tolist())
            local_payload["sample_id"].extend(list(batch["sample_id"]))
            local_payload["seq_len"].extend(seq_lengths.tolist())
            local_payload["length_bucket"].extend([length_bucket_label(int(length)) for length in seq_lengths.tolist()])
            local_loss_sum += float(loss.item()) * reward_raw.shape[0]
            local_example_count += int(reward_raw.shape[0])

    merged = gather_prediction_payload(local_payload)
    loss_stats = torch.tensor([local_loss_sum, float(local_example_count)], device=device)
    if misc.is_dist_avail_and_initialized():
        dist.all_reduce(loss_stats)
    if not misc.is_main_process():
        return None

    metrics = regression_metrics(merged["target_raw"], merged["pred_raw"])
    metrics["loss"] = float(loss_stats[0].item() / max(loss_stats[1].item(), 1.0))
    metrics["num_examples"] = int(len(merged["target_raw"]))
    return {"metrics": metrics, "payload": merged}


def main(args: argparse.Namespace) -> None:
    misc.init_distributed_mode(args)
    device = torch.device(args.device)
    seed = args.seed + misc.get_rank()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    cudnn.benchmark = device.type == "cuda"

    run_logger = None
    if misc.is_main_process():
        run_logger = RunLogger.create(args.logs_root, run_name=args.run_name, prefix="train_reward_mrl_human_varylen")
        log_console_and_file(run_logger, "Starting human varying-length MRL reward training run")
        log_console_and_file(run_logger, f"device={device} seed={seed}")
        run_logger.save_json("run_args.json", vars(args))
        args.log_dir = str(run_logger.path("tensorboard"))
    if misc.is_main_process():
        os.makedirs(args.log_dir, exist_ok=True)
        log_writer = SummaryWriter(log_dir=args.log_dir)
    else:
        log_writer = None

    all_records = load_varylen_reward_records(
        args.input_csv,
        allowed_set=args.allowed_set,
        seq_column=args.seq_column,
        reward_column=args.reward_column,
        set_column=args.set_column,
        id_column=args.id_column,
        min_len=args.min_seq_len,
        max_len=args.max_seq_len,
    )
    train_records, val_records, test_records = split_records_train_val_test(
        all_records,
        train_fraction=args.train_fraction,
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
        seed=args.seed,
    )
    reward_mean, reward_std = compute_reward_normalization(train_records)

    train_dataset = MRLRewardDataset(train_records, reward_mean=reward_mean, reward_std=reward_std)
    val_dataset = MRLRewardDataset(val_records, reward_mean=reward_mean, reward_std=reward_std)
    test_dataset = MRLRewardDataset(test_records, reward_mean=reward_mean, reward_std=reward_std)

    if run_logger is not None:
        split_summary = {
            "all": summarize_sequence_lengths(all_records),
            "train": summarize_sequence_lengths(train_records),
            "val": summarize_sequence_lengths(val_records),
            "test": summarize_sequence_lengths(test_records),
        }
        split_summary["all"]["allowed_set"] = args.allowed_set
        split_summary["all"]["input_csv"] = args.input_csv
        log_console_and_file(
            run_logger,
            f"Loaded human varying-length reward data: total={len(all_records)} "
            f"train={len(train_dataset)} val={len(val_dataset)} test={len(test_dataset)} "
            f"len_range=[{args.min_seq_len}, {args.max_seq_len}]",
        )
        log_console_and_file(
            run_logger,
            "Reward v2 reuses the MAR backbone from checkpoint "
            f"(freeze_mar_backbone={args.freeze_mar_backbone}); "
            "--num_layers/--num_heads are ignored for compatibility.",
        )
        run_logger.save_json("dataset_split_summary.json", split_summary)
        run_logger.save_json(
            "reward_normalization.json",
            {"reward_mean": reward_mean, "reward_std": reward_std, "noise_std": args.noise_std},
        )

    sampler_train = (
        DistributedSampler(train_dataset, num_replicas=misc.get_world_size(), rank=misc.get_rank(), shuffle=True)
        if args.distributed
        else None
    )
    sampler_val = (
        DistributedSampler(val_dataset, num_replicas=misc.get_world_size(), rank=misc.get_rank(), shuffle=False)
        if args.distributed
        else None
    )
    sampler_test = (
        DistributedSampler(test_dataset, num_replicas=misc.get_world_size(), rank=misc.get_rank(), shuffle=False)
        if args.distributed
        else None
    )

    collate_fn = partial(collate_mrl_reward_batch, max_len=args.max_seq_len)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=sampler_train is None,
        sampler=sampler_train,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=len(train_dataset) >= args.batch_size,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        sampler=sampler_val,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=False,
        collate_fn=collate_fn,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        sampler=sampler_test,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=False,
        collate_fn=collate_fn,
    )

    mar_model = load_mar_embedding_from_checkpoint(args.mar_ckpt, map_location="cpu").to(device)
    reward_model = CleanMRLRewardModel(
        mar_model=mar_model,
        max_seq_len=args.max_seq_len,
        dropout=args.dropout,
        noise_std=args.noise_std,
        freeze_mar_backbone=args.freeze_mar_backbone,
    ).to(device)
    model_without_ddp = reward_model
    if args.distributed:
        reward_model = torch.nn.parallel.DistributedDataParallel(
            reward_model,
            device_ids=[args.gpu] if device.type == "cuda" else None,
            find_unused_parameters=False,
        )
        model_without_ddp = reward_model.module

    optimizer = torch.optim.AdamW(misc.add_weight_decay(model_without_ddp, args.weight_decay), lr=args.lr)
    scaler = NativeScaler() if device.type == "cuda" else None
    best_val_pearson = float("-inf")
    epochs_without_improvement = 0

    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        model_without_ddp.load_state_dict(checkpoint["model"], strict=False)
        optimizer.load_state_dict(checkpoint["optimizer"])
        if scaler is not None and checkpoint.get("amp_scaler") is not None:
            scaler.load_state_dict(checkpoint["amp_scaler"])
        args.start_epoch = int(checkpoint["epoch"]) + 1
        best_val_pearson = float(checkpoint.get("best_val_pearson", best_val_pearson))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(args.start_epoch, args.epochs):
        if sampler_train is not None:
            sampler_train.set_epoch(epoch)

        reward_model.train(True)
        running_loss = 0.0
        num_examples = 0
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            reward_norm = batch["reward_norm"].to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                pred = reward_model(input_ids=input_ids, attention_mask=attention_mask, add_noise=True)
                loss = F.huber_loss(pred, reward_norm, delta=args.huber_delta)

            if scaler is not None:
                scaler(loss, optimizer, clip_grad=args.grad_clip, parameters=model_without_ddp.parameters())
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model_without_ddp.parameters(), args.grad_clip)
                optimizer.step()

            batch_size = int(reward_norm.size(0))
            running_loss += float(loss.item()) * batch_size
            num_examples += batch_size

        train_loss = running_loss / max(num_examples, 1)
        val_eval = evaluate_dataset(
            model=reward_model,
            model_without_ddp=model_without_ddp,
            data_loader=val_loader,
            reward_mean=reward_mean,
            reward_std=reward_std,
            huber_delta=args.huber_delta,
        )

        if misc.is_main_process():
            assert val_eval is not None
            val_metrics = val_eval["metrics"]
            improved = val_metrics["pearson"] > best_val_pearson
            if improved:
                best_val_pearson = float(val_metrics["pearson"])
                epochs_without_improvement = 0
                save_reward_checkpoint(
                    output_dir / "checkpoint-best.pth",
                    epoch=epoch,
                    model_without_ddp=model_without_ddp,
                    optimizer=optimizer,
                    scaler=scaler,
                    best_val_pearson=best_val_pearson,
                    reward_mean=reward_mean,
                    reward_std=reward_std,
                    args=args,
                )
            else:
                epochs_without_improvement += 1

            save_reward_checkpoint(
                output_dir / "checkpoint-last.pth",
                epoch=epoch,
                model_without_ddp=model_without_ddp,
                optimizer=optimizer,
                scaler=scaler,
                best_val_pearson=best_val_pearson,
                reward_mean=reward_mean,
                reward_std=reward_std,
                args=args,
            )

            run_logger.append_metrics(  # type: ignore[union-attr]
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_loss": val_metrics["loss"],
                    "val_pearson": val_metrics["pearson"],
                    "val_spearman": val_metrics["spearman"],
                    "val_mae": val_metrics["mae"],
                }
            )
            log_console_and_file(
                run_logger,
                f"epoch={epoch} train_loss={train_loss:.6f} "
                f"val_loss={val_metrics['loss']:.6f} val_pearson={val_metrics['pearson']:.6f} "
                f"val_spearman={val_metrics['spearman']:.6f} val_mae={val_metrics['mae']:.6f}",
            )
            if log_writer is not None:
                log_writer.add_scalar("train/loss", train_loss, epoch)
                log_writer.add_scalar("val/loss", val_metrics["loss"], epoch)
                log_writer.add_scalar("val/pearson", val_metrics["pearson"], epoch)
                log_writer.add_scalar("val/spearman", val_metrics["spearman"], epoch)
                log_writer.add_scalar("val/mae", val_metrics["mae"], epoch)

        control = torch.tensor(
            [
                float(best_val_pearson),
                float(epochs_without_improvement if misc.is_main_process() else 0),
                float(1 if misc.is_main_process() and epochs_without_improvement >= args.patience else 0),
            ],
            device=device,
            dtype=torch.float32,
        )
        if args.distributed:
            dist.broadcast(control, src=0)
        best_val_pearson = float(control[0].item())
        epochs_without_improvement = int(control[1].item())
        if bool(int(control[2].item())):
            if misc.is_main_process():
                log_console_and_file(
                    run_logger,
                    f"Early stopping triggered at epoch={epoch} after {epochs_without_improvement} "
                    f"epochs without val_pearson improvement (best_val_pearson={best_val_pearson:.6f})",
                )
            break

    test_eval = evaluate_dataset(
        model=reward_model,
        model_without_ddp=model_without_ddp,
        data_loader=test_loader,
        reward_mean=reward_mean,
        reward_std=reward_std,
        huber_delta=args.huber_delta,
    )

    if misc.is_main_process():
        assert test_eval is not None
        test_metrics = test_eval["metrics"]
        payload = test_eval["payload"]
        if run_logger is not None:
            run_logger.save_json("test_overall_metrics.json", test_metrics)
            append_rows_to_csv(run_logger.path("test_per_length_bucket_metrics.csv"), compute_grouped_metrics(payload, "length_bucket"))
            append_rows_to_csv(run_logger.path("test_per_exact_length_metrics.csv"), compute_grouped_metrics(payload, "seq_len"))
            run_logger.save_json(
                "test_prediction_payload_preview.json",
                {
                    "num_examples": len(payload["pred_raw"]),
                    "first_sample_ids": list(payload["sample_id"][:10]),
                },
            )
            log_console_and_file(
                run_logger,
                f"test_loss={test_metrics['loss']:.6f} test_pearson={test_metrics['pearson']:.6f} "
                f"test_spearman={test_metrics['spearman']:.6f} test_mae={test_metrics['mae']:.6f}",
            )
        if log_writer is not None:
            log_writer.add_scalar("test/loss", test_metrics["loss"], 0)
            log_writer.add_scalar("test/pearson", test_metrics["pearson"], 0)
            log_writer.add_scalar("test/spearman", test_metrics["spearman"], 0)
            log_writer.add_scalar("test/mae", test_metrics["mae"], 0)

    if log_writer is not None:
        log_writer.flush()



def cli():
    from utrmar.common import parse_with_config
    parser = get_args_parser()
    main(parse_with_config(parser))

if __name__ == "__main__":
    cli()
