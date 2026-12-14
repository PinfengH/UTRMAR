from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, Optional


def timestamped_run_name(prefix: str = "run") -> str:
    return f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


@dataclass
class RunLogger:
    run_dir: Path
    log_path: Path
    csv_path: Path

    @classmethod
    def create(
        cls,
        root_dir: str | Path,
        run_name: Optional[str] = None,
        prefix: str = "run",
        csv_filename: str = "epoch_metrics.csv",
        log_filename: str = "train.log",
    ) -> "RunLogger":
        root = Path(root_dir)
        root.mkdir(parents=True, exist_ok=True)
        resolved_name = run_name or timestamped_run_name(prefix)
        run_dir = root / resolved_name
        run_dir.mkdir(parents=True, exist_ok=True)
        return cls(
            run_dir=run_dir,
            log_path=run_dir / log_filename,
            csv_path=run_dir / csv_filename,
        )

    def log(self, message: str) -> None:
        line = f"{datetime.now().isoformat(timespec='seconds')} {message}"
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    def save_json(self, filename: str, payload) -> Path:
        path = self.run_dir / filename
        with path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        return path

    def append_metrics(self, row: Dict[str, object]) -> None:
        write_header = not self.csv_path.exists()
        with self.csv_path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
            if write_header:
                writer.writeheader()
            writer.writerow(row)

    def path(self, filename: str) -> Path:
        return self.run_dir / filename
