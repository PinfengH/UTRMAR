from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Sequence


CANONICAL_BASES = {"A", "U", "G", "C"}
VALID_BASES = CANONICAL_BASES | {"N"}


def normalize_rna_sequence(sequence: str) -> str:
    normalized = sequence.strip().upper().replace("T", "U")
    return "".join(base if base in VALID_BASES else "N" for base in normalized)


def save_fasta(path: Path, sequences: Sequence[str], *, prefix: str) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for index, sequence in enumerate(sequences):
            handle.write(f">{prefix}_{index:06d}\n{sequence}\n")


def get_args_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser("Generate reverse-matched UTRGAN TE-optimized sequences")
    parser.add_argument("--mar_ckpt", default="", type=str)
    parser.add_argument("--reference_data_path", default="", type=str)
    parser.add_argument("--reference_format", choices=("auto", "fasta", "csv"), default="auto")
    parser.add_argument("--reference_seq_column", default="utr", type=str)
    parser.add_argument("--reference_min_len", default=25, type=int)
    parser.add_argument("--reference_max_len", default=100, type=int)
    parser.add_argument("--utrgan_root", default="./third_party/UTRGAN", type=str)
    parser.add_argument("--utrgan_generator_ckpt", default="", type=str)
    parser.add_argument("--python_executable", default=sys.executable, type=str)
    parser.add_argument("--num_sequences", default=1000, type=int)
    parser.add_argument("--utrgan_batch_size", default=1024, type=int)
    parser.add_argument("--utrgan_steps", default=10000, type=int)
    parser.add_argument("--utrgan_lr_exponent", default=1, type=int)
    parser.add_argument(
        "--utrgan_optimizer_lr",
        default=0.0,
        type=float,
        help=(
            "Explicit latent-optimizer learning rate. Values >0 replace the legacy "
            "double-exponential expression in optimize_te_mrl.py."
        ),
    )
    parser.add_argument("--utrgan_gpu", default="-1", type=str)
    parser.add_argument("--seed", default=1, type=int)
    parser.add_argument("--seed_stride", default=97, type=int)
    parser.add_argument("--max_attempts", default=32, type=int)
    parser.add_argument("--save_init_sequences", action="store_true")
    parser.add_argument("--output_dir", default="./analysis/utrgan_te_matched_sequences", type=str)
    return parser


def is_canonical_rna(sequence: str) -> bool:
    return bool(sequence) and set(sequence).issubset(CANONICAL_BASES)


def read_raw_sequences(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"UTRGAN output file does not exist: {path}")
    sequences: list[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            sequence = normalize_rna_sequence(raw_line.strip())
            if sequence:
                sequences.append(sequence)
    return sequences


def build_patched_optimize_script(
    *,
    original_script_path: Path,
    patched_script_path: Path,
    seed: int,
    output_dir: Path,
    gpu: str,
    generator_ckpt: str,
    optimizer_lr: float = 0.0,
) -> None:
    script_text = original_script_path.read_text(encoding="utf-8")
    patched_output_prefix = f"{output_dir.as_posix()}/"

    generator_seq_len_block = "GENERATOR_SEQ_LEN = 0\n\n"
    dynamic_one_hot_block = (
        "def one_hot_motif_dynamic(seq, length):\n"
        "    if length == -1:\n"
        "        length = len(seq)\n"
        "    seq = list(str(seq).replace('U', 'T'))\n"
        "    if len(seq) > length:\n"
        "        seq = seq[-length:]\n"
        "    keys = ['A', 'C', 'G', 'T']\n"
        "    oh_dict = {keys[i]: i for i in range(4)}\n"
        "    oh_array = np.zeros((length, 4), dtype=np.double)\n"
        "    start = max(0, length - len(seq))\n"
        "    for i, C in enumerate(seq):\n"
        "        try:\n"
        "            oh_array[start + i, oh_dict[C]] = 1\n"
        "        except Exception:\n"
        "            continue\n"
        "    return oh_array\n\n"
        "def one_hot_all_motif_dynamic(seqs, length):\n"
        "    return [one_hot_motif_dynamic(seqs[i], length=length) for i in range(len(seqs))]\n\n"
    )
    if generator_seq_len_block not in script_text:
        script_text = generator_seq_len_block + dynamic_one_hot_block + script_text

    replacements = [
        ("np.random.seed(1337)", f"np.random.seed({seed})"),
        ("np.random.seed(33)", f"np.random.seed({seed})"),
        ("tf.random.set_seed(33)", f"tf.random.set_seed({seed})"),
        ("random.seed(1337)", f"random.seed({seed})"),
        ("out_folder = './outputs/'", f"out_folder = r'{patched_output_prefix}'"),
    ]
    for old, new in replacements:
        if old not in script_text:
            raise ValueError(f"Could not patch UTRGAN optimize script; missing marker: {old}")
        script_text = script_text.replace(old, new)

    if generator_ckpt:
        generator_path = Path(generator_ckpt).as_posix()
        generator_marker = "gpath = './../../models/checkpoint_3000.h5'"
        if generator_marker not in script_text:
            raise ValueError(f"Could not patch UTRGAN optimize script; missing marker: {generator_marker}")
        script_text = script_text.replace(generator_marker, f"gpath = r'{generator_path}'")

    if optimizer_lr > 0:
        optimizer_marker = "    optimizer = tf.keras.optimizers.Adam(learning_rate=np.power(np.e,LR))\n"
        if optimizer_marker not in script_text:
            raise ValueError("Could not patch UTRGAN optimizer learning-rate marker.")
        script_text = script_text.replace(
            optimizer_marker,
            f"    optimizer = tf.keras.optimizers.Adam(learning_rate={optimizer_lr!r})\n",
            1,
        )

    tf_import_marker = "import tensorflow as tf"
    if tf_import_marker not in script_text:
        raise ValueError(f"Could not patch UTRGAN optimize script; missing marker: {tf_import_marker}")
    script_text = script_text.replace(
        tf_import_marker,
        "import os\n"
        f"os.environ['CUDA_VISIBLE_DEVICES'] = '{gpu}'\n"
        "import json\n"
        "import tensorflow as tf",
        1,
    )

    gpu_check_block = (
        "# Check for GPU availability\n"
        "gpus = tf.config.list_physical_devices('GPU')\n"
        "\n"
        "if gpus:\n"
        "  print(f\"GPU is available. Using GPU:{args.gpu} for computation.\")\n"
        "  print(\"List of GPUs:\", gpus)\n"
        "else:\n"
        "  print(\"GPU is not available. Using CPU instead.\")\n"
    )
    runtime_gpu_block = (
        "# Check for GPU availability\n"
        "gpus = tf.config.list_physical_devices('GPU')\n"
        "memory_growth_enabled = False\n"
        "if gpus:\n"
        "  try:\n"
        "    for gpu_device in gpus:\n"
        "      tf.config.experimental.set_memory_growth(gpu_device, True)\n"
        "    memory_growth_enabled = True\n"
        "    print('Enabled TensorFlow GPU memory growth for all visible GPUs.')\n"
        "  except Exception as exc:\n"
        "    print(f'Warning: could not enable TensorFlow GPU memory growth: {exc}')\n"
        "runtime_info = {\n"
        "    'requested_gpu': args.gpu,\n"
        "    'visible_gpus': [str(device) for device in gpus],\n"
        "    'using_gpu': bool(gpus),\n"
        "    'memory_growth_enabled': memory_growth_enabled,\n"
        "    'mttrans_model_mode': 'eval',\n"
        "    'mttrans_cudnn_disabled_for_backward': True,\n"
        "    'mttrans_padding_mode': 'left',\n"
        "    'generator_ckpt': gpath,\n"
        "    'steps': int(STEPS),\n"
        "}\n"
        "print(f'UTRGAN generator ckpt path: {gpath}')\n"
        "print(f'UTRGAN optimization steps: {STEPS}')\n"
        "print('TensorFlow visible GPUs:', runtime_info['visible_gpus'])\n"
        "if args.gpu != '-1' and not gpus:\n"
        "  raise RuntimeError('UTRGAN requested GPU but TensorFlow did not detect any visible GPU.')\n"
        "if gpus:\n"
        "  print(f\"GPU is available. Using GPU:{args.gpu} for computation.\")\n"
        "  print(\"List of GPUs:\", gpus)\n"
        "else:\n"
        "  print(\"GPU is not available. Using CPU instead.\")\n"
    )
    if gpu_check_block not in script_text:
        raise ValueError("Could not patch UTRGAN optimize script; missing GPU availability block.")
    script_text = script_text.replace(gpu_check_block, runtime_gpu_block, 1)

    dynamic_length_replacements = [
        (
            "seqs_init = torch.tensor(np.array(one_hot_all_motif(seqs),dtype=np.float32))",
            "seqs_init = torch.tensor(np.array(one_hot_all_motif_dynamic(seqs, GENERATOR_SEQ_LEN),dtype=np.float32))",
        ),
        (
            "one_hots = one_hot_all_motif(np.array(seqs_gen_init))",
            "one_hots = one_hot_all_motif_dynamic(np.array(seqs_gen_init), GENERATOR_SEQ_LEN)",
        ),
        (
            "seqs = torch.tensor(np.array(one_hot_all_motif(seqs_gen),dtype=np.float32))",
            "seqs = torch.tensor(np.array(one_hot_all_motif_dynamic(seqs_gen, GENERATOR_SEQ_LEN),dtype=np.float32))",
        ),
        (
            "one_hots = np.array(one_hot_all_motif(seqs_gen_opt))",
            "one_hots = np.array(one_hot_all_motif_dynamic(seqs_gen_opt, GENERATOR_SEQ_LEN))",
        ),
    ]
    for old, new in dynamic_length_replacements:
        if old not in script_text:
            raise ValueError(f"Could not patch UTRGAN optimize script; missing marker: {old}")
        script_text = script_text.replace(old, new)

    train_mode_marker = "        model.train()   \n"
    if train_mode_marker in script_text:
        script_text = script_text.replace(
            train_mode_marker,
            "        model.eval()   \n",
            1,
        )
    else:
        raise ValueError(f"Could not patch UTRGAN optimize script; missing marker: {train_mode_marker.strip()}")

    # The bundled checkpoint is a trusted, author-provided full-object PyTorch
    # checkpoint. PyTorch >=2.6 defaults to weights_only=True, whereas the
    # original UTRGAN code predates that change and requires full loading.
    torch_load_marker = "        model = torch.load(path,map_location=torch.device(device))['state_dict']  \n"
    if torch_load_marker not in script_text:
        raise ValueError("Could not patch UTRGAN optimize script; missing torch.load marker.")
    script_text = script_text.replace(
        torch_load_marker,
        "        model = torch.load(path,map_location=torch.device(device),weights_only=False)['state_dict']  \n",
        1,
    )

    wgan_load_marker = "    wgan = tf.keras.models.load_model(gpath)\n"
    if wgan_load_marker not in script_text:
        raise ValueError(f"Could not patch UTRGAN optimize script; missing marker: {wgan_load_marker.strip()}")
    script_text = script_text.replace(
        wgan_load_marker,
        "    wgan = tf.keras.models.load_model(gpath)\n"
        "    GENERATOR_SEQ_LEN = int(wgan.output_shape[1])\n"
        "    runtime_info['generator_seq_len'] = int(GENERATOR_SEQ_LEN)\n"
        "    print(f'Inferred generator sequence length: {GENERATOR_SEQ_LEN}')\n",
        1,
    )

    extra_stage_replacements = [
        (
            "    sequences_init = wgan(noise)\n",
            "    print('Generating initial sequences from the generator...')\n"
            "    sequences_init = wgan(noise)\n",
        ),
        (
            "    gen_seqs_init = sequences_init.numpy().astype('float')\n",
            "    print('Materializing initial generator outputs on host...')\n"
            "    gen_seqs_init = sequences_init.numpy().astype('float')\n",
        ),
        (
            "        one_hots = one_hot_all_motif_dynamic(np.array(seqs_gen_init), GENERATOR_SEQ_LEN)\n"
            "        seqs = torch.tensor(one_hots,dtype=torch.double)\n",
            "        print('Encoding initial sequences for MTtrans3R scoring...')\n"
            "        one_hots = one_hot_all_motif_dynamic(np.array(seqs_gen_init), GENERATOR_SEQ_LEN)\n"
            "        seqs = torch.tensor(one_hots,dtype=torch.double)\n",
        ),
        (
            "        pred_init = model.forward(seqs)\n",
            "        print('Scoring initial batch with MTtrans3R...')\n"
            "        with torch.backends.cudnn.flags(enabled=False):\n"
            "            pred_init = model.forward(seqs)\n",
        ),
        (
            "        for opt_iter in tqdm(range(int(STEPS))):\n",
            "        print(f'Starting optimization loop for {STEPS} steps...')\n"
            "        for opt_iter in tqdm(range(int(STEPS))):\n",
        ),
    ]
    for old, new in extra_stage_replacements:
        if old in script_text:
            script_text = script_text.replace(old, new, 1)

    cudnn_safe_replacements = [
        (
            "                    pred = model(seqs)\n",
            "                    with torch.backends.cudnn.flags(enabled=False):\n"
            "                        pred = model(seqs)\n",
        ),
        (
            "        pred_opt = model(seqs)\n",
            "        with torch.backends.cudnn.flags(enabled=False):\n"
            "            pred_opt = model(seqs)\n",
        ),
    ]
    for old, new in cudnn_safe_replacements:
        if old not in script_text:
            raise ValueError(f"Could not patch UTRGAN optimize script; missing marker: {old.strip()}")
        script_text = script_text.replace(old, new, 1)

    script_text = script_text.replace(
        "os.makedirs(out_folder, exist_ok=True)\n",
        "os.makedirs(out_folder, exist_ok=True)\n"
        "with open(os.path.join(out_folder, 'runtime_info.json'), 'w') as f:\n"
        "    json.dump(runtime_info, f, indent=2, sort_keys=True)\n",
        1,
    )
    script_text = script_text.replace("./outputs/", patched_output_prefix)
    patched_script_path.write_text(script_text, encoding="utf-8")


def run_utrgan_attempt(
    *,
    utrgan_root: Path,
    python_executable: str,
    batch_size: int,
    steps: int,
    lr_exponent: int,
    gpu: str,
    seed: int,
    output_dir: Path,
    generator_ckpt: str,
    optimizer_lr: float = 0.0,
) -> tuple[list[str], list[str], dict[str, object]]:
    script_dir = utrgan_root / "src" / "mrl_te_optimization"
    original_script_path = script_dir / "optimize_te_mrl.py"
    patched_script_path = script_dir / f"_codex_optimize_te_mrl_seed_{seed}_pid_{os.getpid()}.py"

    output_dir.mkdir(parents=True, exist_ok=True)
    build_patched_optimize_script(
        original_script_path=original_script_path,
        patched_script_path=patched_script_path,
        seed=seed,
        output_dir=output_dir,
        gpu=gpu,
        generator_ckpt=generator_ckpt,
        optimizer_lr=optimizer_lr,
    )
    print(
        f"[UTRGAN-TE] Running attempt seed={seed} steps={steps} "
        f"generator_ckpt={generator_ckpt or 'default'} patched_script={patched_script_path}"
    )
    print(f"[UTRGAN-TE] Attempt output dir: {output_dir}")

    command = [
        python_executable,
        str(patched_script_path.name),
        "-bs",
        str(batch_size),
        "-s",
        str(steps),
        "-lr",
        str(lr_exponent),
        "-task",
        "te",
        "-gpu",
        str(gpu),
    ]
    try:
        subprocess.run(
            command,
            cwd=script_dir,
            check=True,
        )
    finally:
        if patched_script_path.exists():
            patched_script_path.unlink()

    optimized_sequences = read_raw_sequences(output_dir / "opt_seqs_TE.txt")
    init_sequences = read_raw_sequences(output_dir / "init_seqs_TE.txt")
    runtime_info_path = output_dir / "runtime_info.json"
    runtime_info = {}
    if runtime_info_path.exists():
        runtime_info = json.loads(runtime_info_path.read_text(encoding="utf-8"))
    return optimized_sequences, init_sequences, runtime_info


def filter_optimized_sequences(
    sequences: Sequence[str],
    *,
    min_len: int,
    max_len: int,
) -> list[str]:
    return [
        sequence
        for sequence in sequences
        if is_canonical_rna(sequence) and min_len <= len(sequence) <= max_len
    ]


def filter_sequence_pairs_by_optimized_length(
    optimized_sequences: Sequence[str],
    init_sequences: Sequence[str],
    *,
    min_len: int,
    max_len: int,
) -> tuple[list[str], list[str]]:
    if len(optimized_sequences) != len(init_sequences):
        raise ValueError(
            "UTRGAN optimize outputs have mismatched sequence counts between optimized and init sequences."
        )

    filtered_optimized: list[str] = []
    filtered_init: list[str] = []
    for optimized_sequence, init_sequence in zip(optimized_sequences, init_sequences):
        if not is_canonical_rna(optimized_sequence):
            continue
        if not (min_len <= len(optimized_sequence) <= max_len):
            continue
        filtered_optimized.append(optimized_sequence)
        filtered_init.append(init_sequence)
    return filtered_optimized, filtered_init


def extend_until_limit(
    collected_sequences: list[str],
    *,
    new_sequences: Sequence[str],
    limit: int,
) -> int:
    remaining = max(0, limit - len(collected_sequences))
    if remaining == 0 or not new_sequences:
        return 0
    to_add = list(new_sequences[:remaining])
    collected_sequences.extend(to_add)
    return len(to_add)


def collect_optimized_utrgan_te_sequences(
    *,
    utrgan_root: Path,
    utrgan_generator_ckpt: str,
    python_executable: str,
    num_sequences: int,
    min_len: int,
    max_len: int,
    batch_size: int,
    steps: int,
    lr_exponent: int,
    optimizer_lr: float,
    gpu: str,
    seed: int,
    seed_stride: int,
    max_attempts: int,
    save_init_sequences: bool,
    attempts_root: Path,
    mar_ckpt: str = "",
) -> tuple[list[str], list[str], dict[str, object]]:
    if num_sequences <= 0:
        raise ValueError("num_sequences must be positive.")
    if batch_size <= 0:
        raise ValueError("utrgan_batch_size must be positive.")
    if max_attempts <= 0:
        raise ValueError("max_attempts must be positive.")

    attempts_root.mkdir(parents=True, exist_ok=True)

    optimized_sequences: list[str] = []
    init_sequences: list[str] = []
    attempt_stats: list[dict[str, object]] = []

    for attempt_index in range(max_attempts):
        if len(optimized_sequences) >= num_sequences:
            break

        attempt_seed = seed + attempt_index * seed_stride
        attempt_output_dir = attempts_root / f"attempt_{attempt_index:02d}"
        optimized_candidates_raw, init_candidates_raw, runtime_info = run_utrgan_attempt(
            utrgan_root=utrgan_root,
            python_executable=python_executable,
            batch_size=batch_size,
            steps=steps,
            lr_exponent=lr_exponent,
            gpu=gpu,
            seed=attempt_seed,
            output_dir=attempt_output_dir,
            generator_ckpt=utrgan_generator_ckpt,
            optimizer_lr=optimizer_lr,
        )

        filtered_optimized = filter_optimized_sequences(
            optimized_candidates_raw,
            min_len=min_len,
            max_len=max_len,
        )
        added_optimized = extend_until_limit(
            optimized_sequences,
            new_sequences=filtered_optimized,
            limit=num_sequences,
        )

        added_init = 0
        filtered_init: list[str] = []
        if save_init_sequences:
            filtered_optimized_pairs, filtered_init = filter_sequence_pairs_by_optimized_length(
                optimized_candidates_raw,
                init_candidates_raw,
                min_len=min_len,
                max_len=max_len,
            )
            if len(filtered_optimized_pairs) < len(filtered_optimized):
                filtered_init = filtered_init[: len(filtered_optimized_pairs)]
            added_init = extend_until_limit(
                init_sequences,
                new_sequences=filtered_init,
                limit=num_sequences,
            )

        attempt_stats.append(
            {
                "attempt_index": attempt_index,
                "seed": attempt_seed,
                "optimized_candidates_total": len(optimized_candidates_raw),
                "optimized_candidates_in_range": len(filtered_optimized),
                "init_candidates_total": len(init_candidates_raw),
                "init_candidates_in_range": len(filtered_init),
                "added_optimized": added_optimized,
                "added_init": added_init,
                "collected_optimized_total": len(optimized_sequences),
                "collected_init_total": len(init_sequences),
                "runtime_info": runtime_info,
            }
        )

    if len(optimized_sequences) < num_sequences:
        raise RuntimeError(
            "UTRGAN wrapper could not collect enough valid optimized sequences within max_attempts. "
            f"Collected {len(optimized_sequences)} / {num_sequences} valid sequences "
            f"in the requested length range [{min_len}, {max_len}]."
        )

    if save_init_sequences and len(init_sequences) < num_sequences:
        raise RuntimeError(
            "save_init_sequences was enabled but the aligned init sequence collection did not reach the requested "
            f"count. Collected {len(init_sequences)} / {num_sequences} sequences."
        )

    summary_payload = {
        "mar_ckpt": mar_ckpt,
        "utrgan_root": str(utrgan_root),
        "utrgan_generator_ckpt": str(utrgan_generator_ckpt),
        "num_sequences": int(num_sequences),
        "reference_min_len": int(min_len),
        "reference_max_len": int(max_len),
        "utrgan_batch_size": int(batch_size),
        "utrgan_steps": int(steps),
        "utrgan_lr_exponent": int(lr_exponent),
        "utrgan_optimizer_lr": float(optimizer_lr),
        "utrgan_gpu": str(gpu),
        "seed": int(seed),
        "seed_stride": int(seed_stride),
        "max_attempts": int(max_attempts),
        "save_init_sequences": bool(save_init_sequences),
        "optimized_length_histogram": {
            str(length): int(count)
            for length, count in sorted(Counter(len(sequence) for sequence in optimized_sequences).items())
        },
        "init_length_histogram": {
            str(length): int(count)
            for length, count in sorted(Counter(len(sequence) for sequence in init_sequences).items())
        },
        "attempt_stats": list(attempt_stats),
    }
    return optimized_sequences, init_sequences, summary_payload


def main(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    attempts_root = output_dir / "utrgan_attempts"
    optimized_sequences, init_sequences, summary_payload = collect_optimized_utrgan_te_sequences(
        utrgan_root=Path(args.utrgan_root),
        utrgan_generator_ckpt=args.utrgan_generator_ckpt,
        python_executable=args.python_executable,
        num_sequences=args.num_sequences,
        min_len=args.reference_min_len,
        max_len=args.reference_max_len,
        batch_size=args.utrgan_batch_size,
        steps=args.utrgan_steps,
        lr_exponent=args.utrgan_lr_exponent,
        optimizer_lr=args.utrgan_optimizer_lr,
        gpu=args.utrgan_gpu,
        seed=args.seed,
        seed_stride=args.seed_stride,
        max_attempts=args.max_attempts,
        save_init_sequences=args.save_init_sequences,
        attempts_root=attempts_root,
        mar_ckpt=args.mar_ckpt,
    )

    save_fasta(output_dir / "utrgan_sequences.fasta", optimized_sequences, prefix="utrgan")

    if args.save_init_sequences:
        save_fasta(output_dir / "utrgan_init_sequences.fasta", init_sequences, prefix="utrgan_init")

    exact_lengths = [len(sequence) for sequence in optimized_sequences]
    lengths_payload = {
        "target_lengths": [int(length) for length in exact_lengths],
        "length_histogram": {
            str(length): int(count)
            for length, count in sorted(Counter(exact_lengths).items())
        },
    }
    with (output_dir / "utrgan_lengths.json").open("w", encoding="utf-8") as handle:
        json.dump(lengths_payload, handle, indent=2, sort_keys=True)
    with (output_dir / "target_lengths.json").open("w", encoding="utf-8") as handle:
        json.dump(lengths_payload, handle, indent=2, sort_keys=True)

    with (output_dir / "utrgan_generation_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary_payload, handle, indent=2, sort_keys=True)

    print(
        f"Saved reverse-matched UTRGAN TE-optimized sequences to {output_dir / 'utrgan_sequences.fasta'} "
        f"(num_sequences={len(optimized_sequences)})"
    )


if __name__ == "__main__":
    main(get_args_parser().parse_args())
