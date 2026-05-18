from __future__ import annotations

import importlib.util
from pathlib import Path


def import_train_module():
    path = Path(__file__).resolve().parent / "02_train_full_models.py"
    spec = importlib.util.spec_from_file_location("train_full_models", path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module
