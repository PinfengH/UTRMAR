from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict

import omegaconf
import torch


ROOT_DIR = Path(__file__).resolve().parents[1]


def register_resolvers() -> None:
    for name, resolver in (
        ("cwd", os.getcwd),
        ("device_count", torch.cuda.device_count),
        ("eval", eval),
        ("div_up", lambda x, y: (x + y - 1) // y),
        ("if_then_else", lambda condition, x, y: x if condition else y),
    ):
        try:
            omegaconf.OmegaConf.register_new_resolver(name, resolver)
        except ValueError:
            pass


def load_rna_experiment_config(
    *,
    data_config_name: str = "human_utr_25to100_mrl",
    model_config_name: str = "tiny",
    classifier_model_config_name: str | None = None,
    guidance_config_name: str | None = None,
    overrides: Dict[str, Any] | None = None,
) -> omegaconf.DictConfig:
    register_resolvers()
    base_config = omegaconf.OmegaConf.load(ROOT_DIR / "configs" / "config.yaml")
    callback_configs = omegaconf.OmegaConf.merge(
        omegaconf.OmegaConf.load(ROOT_DIR / "configs" / "callbacks" / "checkpoint_every_n_steps.yaml"),
        omegaconf.OmegaConf.load(ROOT_DIR / "configs" / "callbacks" / "checkpoint_monitor.yaml"),
        omegaconf.OmegaConf.load(ROOT_DIR / "configs" / "callbacks" / "learning_rate_monitor.yaml"),
    )
    merged = omegaconf.OmegaConf.merge(
        base_config,
        {
            "callbacks": callback_configs,
            "data": omegaconf.OmegaConf.load(ROOT_DIR / "configs" / "data" / f"{data_config_name}.yaml"),
            "model": omegaconf.OmegaConf.load(ROOT_DIR / "configs" / "model" / f"{model_config_name}.yaml"),
            "strategy": omegaconf.OmegaConf.load(ROOT_DIR / "configs" / "strategy" / "ddp.yaml"),
            "noise": omegaconf.OmegaConf.load(ROOT_DIR / "configs" / "noise" / "loglinear.yaml"),
            "lr_scheduler": omegaconf.OmegaConf.load(ROOT_DIR / "configs" / "lr_scheduler" / "constant_warmup.yaml"),
            "guidance": (
                omegaconf.OmegaConf.load(ROOT_DIR / "configs" / "guidance" / f"{guidance_config_name}.yaml")
                if guidance_config_name
                else None
            ),
            "classifier_model": (
                omegaconf.OmegaConf.load(
                    ROOT_DIR / "configs" / "classifier_model" / f"{classifier_model_config_name}.yaml"
                )
                if classifier_model_config_name
                else None
            ),
        },
    )
    if "defaults" in merged:
        del merged["defaults"]
    if overrides:
        for key, value in overrides.items():
            omegaconf.OmegaConf.update(merged, key, value, force_add=True)
    return omegaconf.OmegaConf.create(merged)


def save_json(path: str | Path, payload: Dict[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
