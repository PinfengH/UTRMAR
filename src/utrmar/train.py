from __future__ import annotations

import argparse
import datetime
import json
import os
import random
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader, DistributedSampler, random_split
from torch.utils.tensorboard import SummaryWriter

from utrmar.model import RNAMARModel
from utrmar.training import (
    DEFAULT_FASTA_PATH,
    _optional_positive_int,
    resolve_checkpoint_path,
    run_epoch,
    save_checkpoint,
)
from utrmar.data import RNADataset, collate_rna_batch
import utrmar.training_utils as misc
from utrmar.training_utils import NativeScalerWithGradNormCount as NativeScaler
from utrmar.run_logging import RunLogger


def get_args_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser("UTRMAR training", add_help=False)
    parser.add_argument("--batch_size", default=16, type=int)
    parser.add_argument("--epochs", default=100, type=int)
    parser.add_argument("--fasta_path", default=DEFAULT_FASTA_PATH, type=str)
    parser.add_argument("--max_len", default=100, type=int)
    parser.add_argument("--data_min_len", default=25, type=_optional_positive_int)
    parser.add_argument("--data_max_len", default=100, type=_optional_positive_int)
    parser.add_argument("--val_ratio", default=0.1, type=float)
    parser.add_argument("--split_seed", default=1, type=int)

    parser.add_argument("--hidden_dim", default=256, type=int)
    parser.add_argument("--stage2_layers", default=6, type=int)
    parser.add_argument("--num_heads", default=8, type=int)
    parser.add_argument("--mlp_ratio", default=4.0, type=float)
    parser.add_argument("--dropout", default=0.1, type=float)
    parser.add_argument("--mask_ratio_min", default=0.1, type=float)
    parser.add_argument("--mask_ratio_max", default=1.0, type=float)
    parser.add_argument("--diffusion_steps", default=50, type=int)
    parser.add_argument("--head_depth", default=3, type=int)
    parser.add_argument("--head_hidden_dim", default=512, type=int)
    parser.add_argument("--top_candidate_fraction", default=0.1, type=float)
    parser.add_argument("--norm_eps", default=1e-8, type=float)
    parser.add_argument("--schedule_type", choices=("legacy_linear", "cosine"), default="legacy_linear")
    parser.add_argument("--self_condition", action="store_true")
    parser.add_argument("--no_self_condition", action="store_false", dest="self_condition")
    parser.set_defaults(self_condition=False)
    parser.add_argument("--self_condition_prob", default=0.5, type=float)

    parser.add_argument("--lr", default=1e-4, type=float)
    parser.add_argument("--weight_decay", default=0.02, type=float)
    parser.add_argument("--grad_clip", default=1.0, type=float)
    parser.add_argument("--lambda_x0", default=0.1, type=float)
    parser.add_argument("--lambda_mask_sep", default=0.0, type=float)
    parser.add_argument("--lambda_simplex", default=0.0, type=float)
    parser.add_argument("--mask_sep_margin", default=1.0, type=float)
    parser.add_argument("--normalize_input_embeddings", action="store_true")
    parser.add_argument("--no_normalize_input_embeddings", action="store_false", dest="normalize_input_embeddings")
    parser.set_defaults(normalize_input_embeddings=False)
    parser.add_argument("--mask_input_mode", choices=("learned", "fixed_zero"), default="learned")
    parser.add_argument(
        "--mask_sampling_mode",
        choices=("independent", "mixed_span", "base_balanced"),
        default="independent",
    )
    parser.add_argument("--span_fraction", default=0.7, type=float)
    parser.add_argument("--span_len_min", default=3, type=int)
    parser.add_argument("--span_len_max", default=5, type=int)
    parser.add_argument("--structure_mask_strategy", choices=("none", "pair_top_partner"), default="none")
    parser.add_argument("--structure_mask_fraction", default=0.0, type=float)
    parser.add_argument("--structure_pairs_path", default="", type=str)
    parser.add_argument("--token_grouping_mode", choices=("single", "fixed_blocks"), default="single")
    parser.add_argument("--token_group_size", default=1, type=int)
    parser.add_argument(
        "--prediction_mode",
        choices=("diffusion", "direct_categorical"),
        default="diffusion",
    )

    parser.add_argument("--output_dir", default="./runs/train", type=str)
    parser.add_argument("--log_dir", default="", type=str)
    parser.add_argument("--logs_root", default="./runs/logs", type=str)
    parser.add_argument("--run_name", default="", type=str)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", default=1, type=int)
    parser.add_argument("--resume", default="", type=str)
    parser.add_argument("--start_epoch", default=0, type=int)
    parser.add_argument("--save_every_epochs", default=0, type=int)
    parser.add_argument("--num_workers", default=0, type=int)
    parser.add_argument("--pin_mem", action="store_true")
    parser.add_argument("--no_pin_mem", action="store_false", dest="pin_mem")
    parser.set_defaults(pin_mem=False)

    parser.add_argument("--world_size", default=1, type=int)
    parser.add_argument("--local_rank", default=-1, type=int)
    parser.add_argument("--dist_on_itp", action="store_true")
    parser.add_argument("--dist_url", default="env://")
    return parser


def build_old_epoch_metrics_row(
    epoch: int,
    global_step: int,
    train_stats: dict[str, float],
    val_stats: dict[str, float] | None,
) -> dict[str, float | int | str]:
    return {
        "epoch": epoch,
        "global_step": global_step,
        "train_loss": train_stats["loss"],
        "train_acc": train_stats["token_accuracy"],
        "train_masked_fraction": train_stats["masked_fraction"],
        "val_loss": "" if val_stats is None else val_stats["loss"],
    }


def format_old_epoch_log_line(
    epoch: int,
    train_stats: dict[str, float],
    val_stats: dict[str, float] | None,
) -> str:
    val_loss_text = "NA" if val_stats is None else f"{val_stats['loss']:.6f}"
    return (
        f"epoch={epoch} "
        f"train_loss={train_stats['loss']:.6f} "
        f"train_acc={train_stats['token_accuracy']:.6f} "
        f"train_masked_fraction={train_stats['masked_fraction']:.6f} "
        f"val_loss={val_loss_text}"
    )


def write_training_complete_marker(
    output_dir: str,
    total_time: str,
    epochs_requested: int,
    final_epoch_completed: int,
    global_step: int,
    best_val_loss: float,
) -> None:
    marker_path = Path(output_dir) / "training_complete.json"
    payload = {
        "status": "completed",
        "completed_at": datetime.datetime.now().isoformat(),
        "training_time": total_time,
        "epochs_requested": epochs_requested,
        "final_epoch_completed": final_epoch_completed,
        "global_step": global_step,
        "best_val_loss": best_val_loss,
    }
    marker_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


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
        run_logger = RunLogger.create(args.logs_root, run_name=args.run_name, prefix="train_mar_old")
        run_logger.log("Starting RNA diffusion training run")
        run_logger.log(f"device={device} seed={seed}")
        run_logger.save_json("run_args.json", vars(args))
        args.log_dir = str(run_logger.path("tensorboard"))
    if misc.is_main_process():
        os.makedirs(args.log_dir, exist_ok=True)
        log_writer = SummaryWriter(log_dir=args.log_dir)
    else:
        log_writer = None

    dataset = RNADataset(
        args.fasta_path,
        max_seq_len=args.data_max_len,
        min_seq_len=args.data_min_len,
        structure_pairs_path=args.structure_pairs_path or None,
    )
    if args.max_len < dataset.max_sequence_length:
        raise ValueError(
            f"Configured max_len={args.max_len} is smaller than the filtered dataset max length "
            f"{dataset.max_sequence_length}; this would reintroduce truncation."
        )
    args.max_len = min(args.max_len, dataset.max_sequence_length)
    if run_logger is not None:
        min_len_label = args.data_min_len if args.data_min_len is not None else "none"
        max_len_label = args.data_max_len if args.data_max_len is not None else "none"
        run_logger.log(
            f"Loaded {len(dataset)} sequences with length in [{min_len_label}, {max_len_label}] "
            f"(filtered_out={dataset.filtered_num_records}, original_total={dataset.original_num_records})"
        )

    val_size = int(len(dataset) * args.val_ratio) if args.val_ratio > 0 else 0
    if val_size >= len(dataset):
        val_size = max(1, len(dataset) - 1)
    train_size = len(dataset) - val_size
    split_generator = torch.Generator().manual_seed(args.split_seed)
    if val_size > 0:
        train_subset, val_subset = random_split(dataset, [train_size, val_size], generator=split_generator)
    else:
        train_subset, val_subset = dataset, dataset

    sampler_train = (
        DistributedSampler(train_subset, num_replicas=misc.get_world_size(), rank=misc.get_rank(), shuffle=True)
        if args.distributed
        else None
    )
    sampler_val = (
        DistributedSampler(val_subset, num_replicas=misc.get_world_size(), rank=misc.get_rank(), shuffle=False)
        if val_subset is not None and args.distributed
        else None
    )
    collate_fn = partial(collate_rna_batch, max_len=args.max_len)
    train_loader = DataLoader(
        train_subset,
        batch_size=args.batch_size,
        shuffle=sampler_train is None,
        sampler=sampler_train,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=len(train_subset) >= args.batch_size,
        collate_fn=collate_fn,
    )
    val_loader = (
        DataLoader(
            val_subset,
            batch_size=args.batch_size,
            shuffle=False,
            sampler=sampler_val,
            num_workers=args.num_workers,
            pin_memory=args.pin_mem,
            drop_last=False,
            collate_fn=collate_fn,
        )
        if val_subset is not None
        else None
    )

    model = RNAMARModel(
        max_seq_len=args.max_len,
        hidden_dim=args.hidden_dim,
        stage2_layers=args.stage2_layers,
        num_heads=args.num_heads,
        mlp_ratio=args.mlp_ratio,
        dropout=args.dropout,
        mask_ratio_min=args.mask_ratio_min,
        mask_ratio_max=args.mask_ratio_max,
        diffusion_steps=args.diffusion_steps,
        head_depth=args.head_depth,
        head_hidden_dim=args.head_hidden_dim,
        top_candidate_fraction=args.top_candidate_fraction,
        norm_eps=args.norm_eps,
        schedule_type=args.schedule_type,
        self_condition=args.self_condition,
        self_condition_prob=args.self_condition_prob,
        normalize_input_embeddings=args.normalize_input_embeddings,
        mask_sep_margin=args.mask_sep_margin,
        mask_input_mode=args.mask_input_mode,
        mask_sampling_mode=args.mask_sampling_mode,
        span_fraction=args.span_fraction,
        span_len_min=args.span_len_min,
        span_len_max=args.span_len_max,
        structure_mask_strategy=args.structure_mask_strategy,
        structure_mask_fraction=args.structure_mask_fraction,
        token_grouping_mode=args.token_grouping_mode,
        token_group_size=args.token_group_size,
        prediction_mode=args.prediction_mode,
    ).to(device)
    model_without_ddp = model
    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[args.gpu] if device.type == "cuda" else None,
            find_unused_parameters=True,
        )
        model_without_ddp = model.module

    param_groups = misc.add_weight_decay(model_without_ddp, args.weight_decay)
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.95))
    scaler = NativeScaler() if device.type == "cuda" else None
    best_val_loss = float("inf")
    global_step = 0

    checkpoint_path = resolve_checkpoint_path(args.resume)
    if checkpoint_path is not None:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        model_without_ddp.load_state_dict(checkpoint["model"], strict=False)
        model_without_ddp.enforce_special_token_constraints()
        optimizer.load_state_dict(checkpoint["optimizer"])
        args.start_epoch = int(checkpoint["epoch"]) + 1
        global_step = int(checkpoint.get("global_step", global_step))
        best_val_loss = float(checkpoint.get("best_val_loss", best_val_loss))
        if checkpoint.get("scaler") is not None and scaler is not None:
            scaler.load_state_dict(checkpoint["scaler"])

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    start_time = time.time()

    for epoch in range(args.start_epoch, args.epochs):
        if args.distributed and sampler_train is not None:
            sampler_train.set_epoch(epoch)
            if sampler_val is not None:
                sampler_val.set_epoch(epoch)

        train_stats, global_step = run_epoch(
            model=model,
            data_loader=train_loader,
            device=device,
            optimizer=optimizer,
            scaler=scaler,
            grad_clip=args.grad_clip,
            header=f"train[{epoch}]",
            lambda_x0=args.lambda_x0,
            lambda_mask_sep=args.lambda_mask_sep,
            lambda_simplex=args.lambda_simplex,
            global_step=global_step,
            train_step_callback=None,
        )
        if val_loader is not None:
            val_stats, global_step = run_epoch(
                model=model,
                data_loader=val_loader,
                device=device,
                optimizer=None,
                scaler=None,
                grad_clip=None,
                header=f"val[{epoch}]",
                lambda_x0=args.lambda_x0,
                lambda_mask_sep=args.lambda_mask_sep,
                lambda_simplex=args.lambda_simplex,
                global_step=global_step,
            )
        else:
            val_stats = None

        if val_stats is not None and float(val_stats["loss"]) < best_val_loss:
            best_val_loss = float(val_stats["loss"])
            save_checkpoint(
                Path(args.output_dir) / "checkpoint-best.pth",
                model_without_ddp,
                optimizer,
                scaler,
                epoch,
                global_step,
                best_val_loss,
                args,
                best_generation=None,
            )
            if run_logger is not None:
                run_logger.log(
                    f"Updated checkpoint-best.pth at epoch={epoch} step={global_step} "
                    f"val_loss={best_val_loss:.6f}"
                )

        if run_logger is not None:
            run_logger.append_metrics(build_old_epoch_metrics_row(epoch, global_step, train_stats, val_stats))
            run_logger.log(format_old_epoch_log_line(epoch, train_stats, val_stats))

        if misc.is_main_process() and log_writer is not None:
            log_writer.add_scalar("train/loss", train_stats["loss"], epoch)
            log_writer.add_scalar("train/acc", train_stats["token_accuracy"], epoch)
            log_writer.add_scalar("train/masked_fraction", train_stats["masked_fraction"], epoch)
            if val_stats is not None:
                log_writer.add_scalar("val/loss", val_stats["loss"], epoch)
            log_writer.flush()

        if args.save_every_epochs > 0 and (epoch + 1) % args.save_every_epochs == 0:
            periodic_checkpoint_path = Path(args.output_dir) / f"checkpoint-epoch-{epoch + 1:04d}.pth"
            save_checkpoint(
                periodic_checkpoint_path,
                model_without_ddp,
                optimizer,
                scaler,
                epoch,
                global_step,
                best_val_loss,
                args,
                best_generation=None,
            )
            if run_logger is not None:
                run_logger.log(
                    f"Saved periodic checkpoint at epoch={epoch + 1} to {periodic_checkpoint_path.name}"
                )

        save_checkpoint(
            Path(args.output_dir) / "checkpoint-last.pth",
            model_without_ddp,
            optimizer,
            scaler,
            epoch,
            global_step,
            best_val_loss,
            args,
            best_generation=None,
        )

    total_time = str(datetime.timedelta(seconds=int(time.time() - start_time)))
    print(f"Training time {total_time}")
    if run_logger is not None:
        run_logger.log(f"Training finished in {total_time}")
        write_training_complete_marker(
            output_dir=args.output_dir,
            total_time=total_time,
            epochs_requested=args.epochs,
            final_epoch_completed=max(args.start_epoch, args.epochs) - 1,
            global_step=global_step,
            best_val_loss=best_val_loss,
        )



def cli():
    from utrmar.common import parse_with_config
    parser = argparse.ArgumentParser(description="Train UTRMAR", parents=[get_args_parser()])
    main(parse_with_config(parser))

if __name__ == "__main__":
    cli()
