from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from tqdm import tqdm

DNA_VOCAB = {"A": 0, "C": 1, "G": 2, "T": 3, "*": 4}
RNA_REV_VOCAB = {0: "A", 1: "C", 2: "G", 3: "U", 4: "*"}
DNA_REV_VOCAB = {0: "A", 1: "C", 2: "G", 3: "T", 4: "*"}

DEFAULT_INPUT_CSV = "./analysis/utrgan_human25to100_preprocessed/train_human25to100_for_utrgan.csv"
DEFAULT_OUTPUT_DIR = "./output/utrgan_human25to100/manual_run"

WARNING_THRESHOLDS = {
    "all_A_fraction": 0.25,
    "unique_ratio": 0.10,
    "dominant_base_fraction": 0.85,
    "most_common_sequence_fraction": 0.20,
}


def get_args_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        "Train UTRGAN on human 25-100 UTRs with lightweight collapse monitoring",
        add_help=False,
    )
    parser.add_argument("--data_csv", default=DEFAULT_INPUT_CSV, type=str)
    parser.add_argument("--output_dir", default=DEFAULT_OUTPUT_DIR, type=str)
    parser.add_argument("--gpu", default="0", type=str)
    parser.add_argument("--batch_size", default=64, type=int)
    parser.add_argument("--lr_exponent", default=5.0, type=float)
    parser.add_argument("--mxl", default=100, type=int)
    parser.add_argument("--dim", default=40, type=int)
    parser.add_argument("--min_len", default=25, type=int)
    parser.add_argument("--max_len", default=100, type=int)
    parser.add_argument("--iters", default=1000, type=int)
    parser.add_argument("--critic_iters", default=5, type=int)
    parser.add_argument("--lambda_gp", default=10.0, type=float)
    parser.add_argument("--sample_every", default=50, type=int)
    parser.add_argument("--checkpoint_every", default=50, type=int)
    parser.add_argument("--monitor_every", default=50, type=int)
    parser.add_argument("--monitor_sample_size", default=128, type=int)
    parser.add_argument("--seed", default=35, type=int)
    return parser


def normalize_training_sequence(sequence: str) -> str:
    return sequence.strip().upper().replace("U", "T")


def is_canonical_dna_sequence(sequence: str) -> bool:
    return bool(sequence) and all(base in {"A", "C", "G", "T"} for base in sequence)


def load_utrgan_training_sequences(
    data_csv: str | Path,
    *,
    min_len: int,
    max_len: int,
    mxl: int,
) -> tuple[list[str], dict[str, object], Counter[int]]:
    if min_len < 1:
        raise ValueError("min_len must be positive.")
    if max_len < min_len:
        raise ValueError("max_len must be greater than or equal to min_len.")
    if max_len > mxl:
        raise ValueError("max_len cannot exceed mxl because UTRGAN pads to mxl.")

    input_path = Path(data_csv)
    dataframe = pd.read_csv(input_path)
    if "seq" not in dataframe.columns:
        raise ValueError(f"Training CSV {input_path} must contain a 'seq' column.")

    total_rows = int(len(dataframe))
    sequences = [normalize_training_sequence(sequence) for sequence in dataframe["seq"].astype(str).tolist()]
    length_filtered = [sequence for sequence in sequences if min_len <= len(sequence) <= max_len and len(sequence) <= mxl]
    after_length_rows = len(length_filtered)
    if after_length_rows == 0:
        raise ValueError(
            f"No sequences in {input_path} satisfied training length range [{min_len}, {max_len}] with mxl={mxl}."
        )

    canonical_sequences = [sequence for sequence in length_filtered if is_canonical_dna_sequence(sequence)]
    non_canonical_rows = after_length_rows - len(canonical_sequences)
    if not canonical_sequences:
        raise ValueError(f"No canonical A/C/G/T sequences remained in {input_path}.")

    deduped_sequences = list(dict.fromkeys(canonical_sequences))
    duplicate_rows_removed = len(canonical_sequences) - len(deduped_sequences)
    if not deduped_sequences:
        raise ValueError(f"No deduplicated training sequences remained in {input_path}.")

    length_histogram = Counter(len(sequence) for sequence in deduped_sequences)
    base_counts = Counter("".join(deduped_sequences))
    total_bases = int(sum(base_counts.values()))
    summary = {
        "input_csv": str(input_path),
        "total_rows": int(total_rows),
        "after_length_rows": int(after_length_rows),
        "canonical_rows": int(len(canonical_sequences)),
        "non_canonical_rows": int(non_canonical_rows),
        "duplicate_rows_removed": int(duplicate_rows_removed),
        "written_rows": int(len(deduped_sequences)),
        "min_len": int(min_len),
        "max_len": int(max_len),
        "mxl": int(mxl),
        "min_observed_len": int(min(len(sequence) for sequence in deduped_sequences)),
        "max_observed_len": int(max(len(sequence) for sequence in deduped_sequences)),
        "average_length": float(np.mean([len(sequence) for sequence in deduped_sequences])),
        "output_alphabet": "DNA_ACGT",
        "total_bases_before_padding": total_bases,
        "base_counts": {base: int(base_counts.get(base, 0)) for base in ["A", "C", "G", "T"]},
    }
    return deduped_sequences, summary, length_histogram


def write_training_data_summary(output_dir: Path, summary: dict[str, object], length_histogram: Counter[int]) -> None:
    summary_path = output_dir / "training_data_summary.json"
    histogram_path = output_dir / "training_length_histogram.csv"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    with histogram_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["seq_len", "count"])
        writer.writeheader()
        for seq_len in sorted(length_histogram):
            writer.writerow({"seq_len": seq_len, "count": length_histogram[seq_len]})


def write_config_txt(output_dir: Path, args: argparse.Namespace, dataset_summary: dict[str, object]) -> None:
    config_path = output_dir / "config.txt"
    with config_path.open("w", encoding="utf-8") as handle:
        handle.write("UTRGAN human25to100 training configuration\n")
        handle.write("========================================\n")
        for key, value in sorted(vars(args).items()):
            handle.write(f"{key}: {value}\n")
        handle.write("\nDataset summary\n")
        handle.write("---------------\n")
        for key, value in sorted(dataset_summary.items()):
            handle.write(f"{key}: {value}\n")


def one_hot_encode_sequence(sequence: str, seq_len: int) -> np.ndarray:
    sequence_ids = [DNA_VOCAB[base] for base in sequence]
    encoded = np.eye(len(DNA_VOCAB), dtype=np.float32)[sequence_ids]
    if len(sequence_ids) < seq_len:
        pad = np.repeat(np.eye(len(DNA_VOCAB), dtype=np.float32)[DNA_VOCAB["*"]][None, :], seq_len - len(sequence_ids), axis=0)
        encoded = np.vstack([encoded, pad])
    return encoded


def sequences_to_one_hot_array(sequences: Iterable[str], seq_len: int) -> np.ndarray:
    return np.asarray([one_hot_encode_sequence(sequence, seq_len) for sequence in sequences], dtype=np.float32)


def argmax_indices_to_sequences(argmax_indices: np.ndarray, rev_vocab: dict[int, str], *, strip_pad: bool) -> list[str]:
    sequences: list[str] = []
    for row in argmax_indices:
        sequence = "".join(rev_vocab[int(token)] for token in row)
        if strip_pad:
            sequence = sequence.replace("*", "")
        sequences.append(sequence)
    return sequences


def compute_monitor_metrics_from_argmax(argmax_indices: np.ndarray) -> dict[str, object]:
    token_counts = Counter(int(token) for token in argmax_indices.reshape(-1).tolist())
    total_tokens = int(argmax_indices.size)
    trimmed_dna_sequences = argmax_indices_to_sequences(argmax_indices, DNA_REV_VOCAB, strip_pad=True)
    lengths = [len(sequence) for sequence in trimmed_dna_sequences]
    total_sequences = len(trimmed_dna_sequences)
    unique_count = len(set(trimmed_dna_sequences))
    sequence_counter = Counter(trimmed_dna_sequences)
    most_common_sequence, most_common_count = sequence_counter.most_common(1)[0]
    base_fractions = {
        base: (float(token_counts.get(idx, 0)) / total_tokens if total_tokens else 0.0)
        for idx, base in DNA_REV_VOCAB.items()
    }
    all_a_fraction = (
        sum(1 for sequence in trimmed_dna_sequences if sequence and set(sequence) == {"A"}) / total_sequences
        if total_sequences
        else 0.0
    )
    return {
        "sample_count": int(total_sequences),
        "average_length": float(np.mean(lengths) if lengths else 0.0),
        "min_length": int(min(lengths) if lengths else 0),
        "max_length": int(max(lengths) if lengths else 0),
        "unique_ratio": float(unique_count / total_sequences if total_sequences else 0.0),
        "unique_count": int(unique_count),
        "all_A_fraction": float(all_a_fraction),
        "most_common_sequence": most_common_sequence,
        "most_common_sequence_fraction": float(most_common_count / total_sequences if total_sequences else 0.0),
        "base_counts": {base: int(token_counts.get(idx, 0)) for idx, base in DNA_REV_VOCAB.items()},
        "base_fractions": base_fractions,
        "trimmed_preview": trimmed_dna_sequences[:5],
    }


def build_warning_messages(metrics: dict[str, object]) -> list[str]:
    warnings: list[str] = []
    base_fractions = metrics["base_fractions"]
    dominant_base = max(base_fractions, key=base_fractions.get)
    dominant_fraction = float(base_fractions[dominant_base])
    if float(metrics["all_A_fraction"]) >= WARNING_THRESHOLDS["all_A_fraction"]:
        warnings.append(
            f"all_A_fraction={metrics['all_A_fraction']:.3f} exceeded {WARNING_THRESHOLDS['all_A_fraction']:.2f}"
        )
    if float(metrics["unique_ratio"]) <= WARNING_THRESHOLDS["unique_ratio"]:
        warnings.append(
            f"unique_ratio={metrics['unique_ratio']:.3f} fell below {WARNING_THRESHOLDS['unique_ratio']:.2f}"
        )
    if dominant_fraction >= WARNING_THRESHOLDS["dominant_base_fraction"]:
        warnings.append(
            f"dominant_base_fraction={dominant_fraction:.3f} for base={dominant_base} exceeded "
            f"{WARNING_THRESHOLDS['dominant_base_fraction']:.2f}"
        )
    if float(metrics["most_common_sequence_fraction"]) >= WARNING_THRESHOLDS["most_common_sequence_fraction"]:
        warnings.append(
            f"most_common_sequence_fraction={metrics['most_common_sequence_fraction']:.3f} exceeded "
            f"{WARNING_THRESHOLDS['most_common_sequence_fraction']:.2f}"
        )
    return warnings


def append_monitor_metrics(
    monitor_csv_path: Path,
    *,
    epoch: int,
    metrics: dict[str, object],
    d_loss: float | None,
    g_loss: float | None,
    gradient_penalty: float | None,
) -> None:
    fieldnames = [
        "epoch",
        "sample_count",
        "average_length",
        "min_length",
        "max_length",
        "unique_ratio",
        "unique_count",
        "all_A_fraction",
        "most_common_sequence_fraction",
        "base_fraction_A",
        "base_fraction_C",
        "base_fraction_G",
        "base_fraction_T",
        "base_fraction_pad",
        "d_loss",
        "g_loss",
        "gradient_penalty",
    ]
    row = {
        "epoch": int(epoch),
        "sample_count": int(metrics["sample_count"]),
        "average_length": float(metrics["average_length"]),
        "min_length": int(metrics["min_length"]),
        "max_length": int(metrics["max_length"]),
        "unique_ratio": float(metrics["unique_ratio"]),
        "unique_count": int(metrics["unique_count"]),
        "all_A_fraction": float(metrics["all_A_fraction"]),
        "most_common_sequence_fraction": float(metrics["most_common_sequence_fraction"]),
        "base_fraction_A": float(metrics["base_fractions"]["A"]),
        "base_fraction_C": float(metrics["base_fractions"]["C"]),
        "base_fraction_G": float(metrics["base_fractions"]["G"]),
        "base_fraction_T": float(metrics["base_fractions"]["T"]),
        "base_fraction_pad": float(metrics["base_fractions"]["*"]),
        "d_loss": float(d_loss) if d_loss is not None else "",
        "g_loss": float(g_loss) if g_loss is not None else "",
        "gradient_penalty": float(gradient_penalty) if gradient_penalty is not None else "",
    }
    write_header = not monitor_csv_path.exists()
    with monitor_csv_path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def write_monitor_latest(
    latest_json_path: Path,
    *,
    epoch: int,
    metrics: dict[str, object],
    warnings: list[str],
    d_loss: float | None,
    g_loss: float | None,
    gradient_penalty: float | None,
) -> None:
    payload = {
        "epoch": int(epoch),
        "metrics": metrics,
        "warnings": warnings,
        "d_loss": float(d_loss) if d_loss is not None else None,
        "g_loss": float(g_loss) if g_loss is not None else None,
        "gradient_penalty": float(gradient_penalty) if gradient_penalty is not None else None,
    }
    latest_json_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def append_warnings_log(warnings_log_path: Path, *, epoch: int, warnings: list[str]) -> None:
    with warnings_log_path.open("a", encoding="utf-8") as handle:
        for warning in warnings:
            handle.write(f"epoch={epoch}: {warning}\n")


def save_sample_sequences(samples_dir: Path, *, epoch: int, probabilities: np.ndarray) -> np.ndarray:
    argmax_indices = np.argmax(probabilities, axis=2)
    rna_sequences_with_pad = argmax_indices_to_sequences(argmax_indices, RNA_REV_VOCAB, strip_pad=False)
    output_path = samples_dir / f"samples_{epoch}"
    with output_path.open("w", encoding="utf-8") as handle:
        for sequence in rna_sequences_with_pad:
            handle.write(sequence + "\n")
    return argmax_indices


def add_utrgan_baseline_to_syspath(project_root: Path) -> Path:
    baseline_root = project_root / "third_party" / "UTRGAN"
    if not baseline_root.exists():
        raise FileNotFoundError(f"Expected baseline UTRGAN directory at {baseline_root}")
    sys.path.insert(0, str(baseline_root))
    return baseline_root


def main(args: argparse.Namespace) -> None:
    from utrmar.paths import project_root as release_root
    project_root = release_root()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    samples_dir = output_dir / "samples"
    checkpoint_h5_dir = output_dir / "checkpoint_h5"
    monitor_dir = output_dir / "monitor"
    tf_checkpoint_dir = output_dir / "checkpoints" / "tf"
    for path in [samples_dir, checkpoint_h5_dir, monitor_dir, tf_checkpoint_dir]:
        path.mkdir(parents=True, exist_ok=True)

    data_sequences, dataset_summary, length_histogram = load_utrgan_training_sequences(
        args.data_csv,
        min_len=args.min_len,
        max_len=args.max_len,
        mxl=args.mxl,
    )
    write_training_data_summary(output_dir, dataset_summary, length_histogram)
    write_config_txt(output_dir, args, dataset_summary)

    os.environ["PYTHONUNBUFFERED"] = "1"
    if args.gpu == "-1":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    import tensorflow as tf

    baseline_root = add_utrgan_baseline_to_syspath(project_root)
    from src.gan.lib import models

    learning_rate = float(np.exp(-args.lr_exponent))
    print(f"[UTRGAN-H25] Using baseline modules from {baseline_root}")
    print(f"[UTRGAN-H25] Effective learning rate exp(-{args.lr_exponent}) = {learning_rate:.8f}")

    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)

    available_gpus = tf.config.list_physical_devices("GPU")
    if available_gpus:
        print(f"[UTRGAN-H25] GPU is available. Visible GPUs: {available_gpus}")
    else:
        print("[UTRGAN-H25] GPU is not available. Using CPU instead.")

    train_data = sequences_to_one_hot_array(data_sequences, args.mxl)
    dataset = tf.data.Dataset.from_tensor_slices(train_data)

    generator = models.resnet_g2(args.dim, args.dim, args.mxl, len(DNA_VOCAB), res_layers=3)
    discriminator = models.resnet_d2(args.dim, args.mxl, len(DNA_VOCAB), res_layers=3)

    d_optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate, beta_1=0.5, beta_2=0.99)
    g_optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate, beta_1=0.5, beta_2=0.99)

    @tf.function
    def train_d_step(real_sample: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        batch_size = tf.shape(real_sample)[0]
        noise = tf.random.normal([batch_size, args.dim])
        epsilon = tf.random.uniform(shape=[batch_size, 1, 1], minval=0.0, maxval=1.0)
        with tf.GradientTape() as d_tape:
            fake_sample = generator(noise, training=True)
            fake_sample_mixed = epsilon * tf.cast(real_sample, tf.float32) + ((1.0 - epsilon) * fake_sample)
            with tf.GradientTape() as gp_tape:
                gp_tape.watch(fake_sample_mixed)
                fake_mixed_pred = discriminator(fake_sample_mixed, training=True)
            grads = gp_tape.gradient(fake_mixed_pred, fake_sample_mixed)
            grad_norms = tf.sqrt(tf.reduce_sum(tf.square(grads), axis=[1, 2]) + 1e-12)
            gradient_penalty = tf.reduce_mean(tf.square(grad_norms - 1.0))
            fake_pred = discriminator(fake_sample, training=True)
            real_pred = discriminator(real_sample, training=True)
            d_loss = tf.reduce_mean(fake_pred) - tf.reduce_mean(real_pred) + args.lambda_gp * gradient_penalty
        d_gradients = d_tape.gradient(d_loss, discriminator.trainable_variables)
        d_optimizer.apply_gradients(zip(d_gradients, discriminator.trainable_variables))
        return d_loss, gradient_penalty

    @tf.function
    def train_g_step(batch_size: tf.Tensor) -> tf.Tensor:
        noise = tf.random.normal([batch_size, args.dim])
        with tf.GradientTape() as g_tape:
            fake_sample = generator(noise, training=True)
            fake_pred = discriminator(fake_sample, training=True)
            g_loss = -tf.reduce_mean(fake_pred)
        g_gradients = g_tape.gradient(g_loss, generator.trainable_variables)
        g_optimizer.apply_gradients(zip(g_gradients, generator.trainable_variables))
        return g_loss

    checkpoint = tf.train.Checkpoint(
        generator=generator,
        discriminator=discriminator,
        generator_optimizer=g_optimizer,
        discriminator_optimizer=d_optimizer,
    )
    checkpoint_manager = tf.train.CheckpointManager(checkpoint, str(tf_checkpoint_dir), max_to_keep=40)

    monitor_csv_path = monitor_dir / "monitor_metrics.csv"
    monitor_latest_path = monitor_dir / "monitor_latest.json"
    warnings_log_path = monitor_dir / "collapse_warnings.log"
    sample_noise = tf.random.normal([args.monitor_sample_size, args.dim])

    def maybe_sample_and_monitor(epoch: int, d_loss_value: float | None, g_loss_value: float | None, gradient_penalty_value: float | None) -> None:
        should_sample = args.sample_every > 0 and epoch % args.sample_every == 0
        should_monitor = args.monitor_every > 0 and epoch % args.monitor_every == 0
        if not should_sample and not should_monitor:
            return
        probabilities = generator.predict(sample_noise, verbose=0)
        argmax_indices = np.argmax(probabilities, axis=2)
        if should_sample:
            save_sample_sequences(samples_dir, epoch=epoch, probabilities=probabilities)
        if should_monitor:
            metrics = compute_monitor_metrics_from_argmax(argmax_indices)
            warnings = build_warning_messages(metrics)
            append_monitor_metrics(
                monitor_csv_path,
                epoch=epoch,
                metrics=metrics,
                d_loss=d_loss_value,
                g_loss=g_loss_value,
                gradient_penalty=gradient_penalty_value,
            )
            write_monitor_latest(
                monitor_latest_path,
                epoch=epoch,
                metrics=metrics,
                warnings=warnings,
                d_loss=d_loss_value,
                g_loss=g_loss_value,
                gradient_penalty=gradient_penalty_value,
            )
            if warnings:
                append_warnings_log(warnings_log_path, epoch=epoch, warnings=warnings)
                for warning in warnings:
                    print(f"[UTRGAN-H25][warning] epoch={epoch}: {warning}")

    print(f"[UTRGAN-H25] Loaded {len(data_sequences)} deduplicated training sequences.")
    maybe_sample_and_monitor(epoch=0, d_loss_value=None, g_loss_value=None, gradient_penalty_value=None)

    n_critic_count = 0
    latest_d_loss: float | None = None
    latest_g_loss: float | None = None
    latest_gp: float | None = None

    progress = tqdm(range(1, args.iters + 1), desc="UTRGAN-H25")
    for epoch in progress:
        train_batches = dataset.shuffle(len(train_data), reshuffle_each_iteration=True).batch(args.batch_size)
        for batch in train_batches:
            d_loss_tensor, gp_tensor = train_d_step(batch)
            latest_d_loss = float(d_loss_tensor.numpy())
            latest_gp = float(gp_tensor.numpy())
            n_critic_count += 1
            if n_critic_count >= args.critic_iters:
                g_loss_tensor = train_g_step(tf.shape(batch)[0])
                latest_g_loss = float(g_loss_tensor.numpy())
                n_critic_count = 0

        progress.set_postfix(
            d_loss=f"{latest_d_loss:.4f}" if latest_d_loss is not None else "nan",
            g_loss=f"{latest_g_loss:.4f}" if latest_g_loss is not None else "nan",
            gp=f"{latest_gp:.4f}" if latest_gp is not None else "nan",
        )

        if args.checkpoint_every > 0 and epoch % args.checkpoint_every == 0:
            ckpt_path = checkpoint_manager.save(checkpoint_number=epoch)
            print(f"[UTRGAN-H25] Saved TensorFlow checkpoint at epoch {epoch}: {ckpt_path}")
            generator.save(checkpoint_h5_dir / f"checkpoint_{epoch}")

        maybe_sample_and_monitor(
            epoch=epoch,
            d_loss_value=latest_d_loss,
            g_loss_value=latest_g_loss,
            gradient_penalty_value=latest_gp,
        )

    final_ckpt_path = checkpoint_manager.save(checkpoint_number=args.iters)
    generator.save(checkpoint_h5_dir / f"checkpoint_{args.iters}_final")
    print(f"[UTRGAN-H25] Final TensorFlow checkpoint: {final_ckpt_path}")
    print(f"[UTRGAN-H25] Finished training for {args.iters} epochs.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        "Train UTRGAN on human 25-100 UTRs",
        parents=[get_args_parser()],
    )
    main(parser.parse_args())
