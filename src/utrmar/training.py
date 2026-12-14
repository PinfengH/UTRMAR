from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
from typing import Callable
import torch
from utrmar.model import RNAMARModel
from utrmar.engine import autocast_context, move_batch_to_device
import utrmar.training_utils as misc

DEFAULT_FASTA_PATH = "data/human25_100.fasta"


def _optional_positive_int(value: str) -> int | None:
    normalized = value.strip().lower()
    if normalized in {"none", "null"}:
        return None
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("value must be a positive integer or 'none'")
    return parsed


def resolve_checkpoint_path(resume: str) -> str | None:
    if not resume:
        return None
    if os.path.isdir(resume):
        candidate = os.path.join(resume, "checkpoint-last.pth")
        return candidate if os.path.exists(candidate) else None
    if os.path.isfile(resume):
        return resume
    return None


def compute_total_loss(
    outputs: dict[str, torch.Tensor],
    lambda_x0: float,
    lambda_mask_sep: float = 0.0,
    lambda_simplex: float = 0.0,
) -> torch.Tensor:
    x0_term = outputs.get("x0_mse_loss", outputs["x0_mse"])
    mask_sep_term = outputs.get("mask_sep_loss", torch.zeros_like(outputs["loss"]))
    simplex_term = outputs.get("canonical_simplex_loss", torch.zeros_like(outputs["loss"]))
    return outputs["loss"] + lambda_x0 * x0_term + lambda_mask_sep * mask_sep_term + lambda_simplex * simplex_term


def save_checkpoint(
    path: Path,
    model_without_ddp: RNAMARModel,
    optimizer: torch.optim.Optimizer,
    scaler,
    epoch: int,
    global_step: int,
    best_val_loss: float,
    args: argparse.Namespace,
    *,
    best_generation: dict[str, object] | None = None,
) -> None:
    if not misc.is_main_process():
        return
    torch.save(
        {
            "model": model_without_ddp.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": None if scaler is None else scaler.state_dict(),
            "epoch": epoch,
            "global_step": global_step,
            "best_val_loss": best_val_loss,
            "best_generation": best_generation,
            "model_config": model_without_ddp.get_config(),
            "data_config": {
                "fasta_path": args.fasta_path,
                "max_len": args.max_len,
                "val_ratio": args.val_ratio,
                "split_seed": args.split_seed,
                "data_min_len": args.data_min_len,
                "data_max_len": args.data_max_len,
            },
            "args": vars(args),
        },
        path,
    )


def run_epoch(
    model: torch.nn.Module,
    data_loader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    scaler,
    grad_clip: float | None,
    header: str,
    *,
    lambda_x0: float,
    lambda_mask_sep: float,
    lambda_simplex: float,
    global_step: int,
    train_step_callback: Callable[[int], None] | None = None,
) -> tuple[dict[str, float], int]:
    is_train = optimizer is not None
    model.train(is_train)
    metric_logger = misc.MetricLogger(delimiter="  ")
    amp_enabled = device.type == "cuda"

    for batch in metric_logger.log_every(data_loader, 20, header):
        batch = move_batch_to_device(batch, device)
        input_ids: torch.Tensor = batch["input_ids"]  # type: ignore[assignment]
        attention_mask: torch.Tensor = batch["attention_mask"]  # type: ignore[assignment]
        model_kwargs = {}
        if "structure_top_partner" in batch and "structure_top_partner_prob" in batch:
            model_kwargs["structure_top_partner"] = batch["structure_top_partner"]
            model_kwargs["structure_top_partner_prob"] = batch["structure_top_partner_prob"]

        with torch.set_grad_enabled(is_train):
            with autocast_context(device=device, enabled=amp_enabled):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, **model_kwargs)
                loss = compute_total_loss(
                    outputs,
                    lambda_x0=lambda_x0,
                    lambda_mask_sep=lambda_mask_sep,
                    lambda_simplex=lambda_simplex,
                )

        if not math.isfinite(float(loss.detach().item())):
            raise RuntimeError(f"{header} encountered non-finite loss")

        if is_train:
            assert optimizer is not None
            optimizer.zero_grad(set_to_none=True)
            if scaler is not None and amp_enabled:
                scaler(
                    loss,
                    optimizer,
                    clip_grad=grad_clip,
                    parameters=model.parameters(),
                    update_grad=True,
                )
            else:
                loss.backward()
                if grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
            if isinstance(model, torch.nn.parallel.DistributedDataParallel):
                model.module.enforce_special_token_constraints()
            else:
                model.enforce_special_token_constraints()
            global_step += 1
            if train_step_callback is not None:
                train_step_callback(global_step)

        metric_logger.update(
            loss=float(loss.item()),
            ce_loss=float(outputs["ce_loss"].item()),
            token_accuracy=float(outputs["token_accuracy"].item()),
            masked_fraction=float(outputs["masked_fraction"].item()),
            mean_t=float(outputs["mean_t"].item()),
            mean_confidence=float(outputs["mean_confidence"].item()),
            x0_mse=float(outputs["x0_mse"].item()),
            mask_sep_loss=float(outputs["mask_sep_loss"].item()),
            mask_min_dist=float(outputs["mask_min_dist"].item()),
            mask_mean_dist=float(outputs["mask_mean_dist"].item()),
            canonical_simplex_loss=float(outputs["canonical_simplex_loss"].item()),
            canonical_pair_cos_mean=float(outputs["canonical_pair_cos_mean"].item()),
            canonical_pair_cos_std=float(outputs["canonical_pair_cos_std"].item()),
            canonical_pair_cos_min=float(outputs["canonical_pair_cos_min"].item()),
            canonical_pair_cos_max=float(outputs["canonical_pair_cos_max"].item()),
        )
        if optimizer is not None:
            metric_logger.update(lr=float(optimizer.param_groups[0]["lr"]))

    metric_logger.synchronize_between_processes()
    return {name: meter.global_avg for name, meter in metric_logger.meters.items()}, global_step
