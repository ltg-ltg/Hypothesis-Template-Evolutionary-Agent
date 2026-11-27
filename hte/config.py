"""설정 파일 읽기."""
from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "config"


def load_yaml(name: str) -> dict:
    return yaml.safe_load((CONFIG_DIR / name).read_text(encoding="utf-8"))


def data_config() -> dict:
    return load_yaml("data.yaml")


def field_catalog() -> dict:
    return load_yaml("fields.yaml")
