"""Portable locations for optional upstream repositories and weights."""
import os
from pathlib import Path


def project_root() -> Path:
    return Path(os.environ.get("UTRMAR_ROOT", Path(__file__).resolve().parents[2])).expanduser().resolve()


def external_root(name: str) -> Path:
    folders = {"utr_insight": "UTR_Insight", "utrlm": "UTR-LM", "utrgan": "UTRGAN", "ddg": "discrete-diffusion-guidance"}
    variable = {"utr_insight": "UTRMAR_UTR_INSIGHT_ROOT", "utrlm": "UTRMAR_UTRLM_ROOT", "utrgan": "UTRMAR_UTRGAN_ROOT", "ddg": "UTRMAR_DDG_ROOT"}[name]
    return Path(os.environ.get(variable, project_root() / "third_party" / folders[name])).expanduser().resolve()
