from __future__ import annotations

import argparse
from pathlib import Path

import lightning as L

import dataloader
import main as ddg_main
import utils
from RNA.config_utils import load_rna_experiment_config, save_json


def get_args_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser("Train AR FUDGE classifier on human 25-100 RNA MRL data")
    parser.add_argument("--output_dir", required=True, type=str)
    parser.add_argument("--input_csv", default="", type=str)
    parser.add_argument("--seed", default=1, type=int)
    parser.add_argument("--max_steps", default=30000, type=int)
    parser.add_argument("--global_batch_size", default=512, type=int)
    parser.add_argument("--eval_global_batch_size", default=512, type=int)
    parser.add_argument("--learning_rate", default=3e-4, type=float)
    parser.add_argument("--label_pctile", default=50, type=int)
    parser.add_argument("--trainer_devices", default=1, type=int)
    return parser


def main(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    overrides = {
        "mode": "train_classifier",
        "is_fudge_classifier": True,
        "seed": int(args.seed),
        "diffusion": "absorbing_state",
        "parameterization": "ar",
        "classifier_backbone": "dit",
        "model.length": 102,
        "loader.global_batch_size": int(args.global_batch_size),
        "loader.eval_global_batch_size": int(args.eval_global_batch_size),
        "loader.num_workers": 0,
        "loader.persistent_workers": False,
        "optim.lr": float(args.learning_rate),
        "trainer.devices": int(args.trainer_devices),
        "trainer.max_steps": int(args.max_steps),
        "trainer.val_check_interval": 1.0,
        "training.guidance": None,
        "data.label_col": "rl",
        "data.label_col_pctile": int(args.label_pctile),
        "data.num_classes": 2,
        "classifier_model.pooling": "no_pooling",
        "callbacks.checkpoint_monitor.monitor": "val/cross_entropy",
        "checkpointing.save_dir": str(output_dir),
        "hydra.run.dir": str(output_dir),
        "wandb.group": "train_classifier",
        "wandb.name": output_dir.name,
    }
    if args.input_csv:
        overrides["data.input_csv"] = str(Path(args.input_csv).resolve())

    config = load_rna_experiment_config(
        data_config_name="human_utr_25to100_mrl",
        model_config_name="tiny",
        classifier_model_config_name="tiny-classifier",
        overrides=overrides,
    )
    ddg_main._print_config(config, resolve=True, save_cfg=True)
    L.seed_everything(config.seed)

    tokenizer = dataloader.get_tokenizer(config)
    train_loader, valid_loader = dataloader.get_dataloaders(config, tokenizer)
    dataset_summary = {
        "train": train_loader.dataset.summary_dict(),
        "valid": valid_loader.dataset.summary_dict(),
    }
    save_json(output_dir / "dataset_summary.json", dataset_summary)

    logger = utils.get_logger(__name__)
    ddg_main._train(config, logger, tokenizer, train_classifier=True)


if __name__ == "__main__":
    main(get_args_parser().parse_args())
