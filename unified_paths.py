"""Path and module-loading helpers for integrating both workspace apps cleanly."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from types import ModuleType

ROOT_DIR = Path(__file__).resolve().parent
COMPARATOR_DIR = ROOT_DIR / "annual_report_comparator"
QA_DIR = ROOT_DIR / "question_answering"


def configure_sys_path() -> None:
    """Ensure both subproject roots are importable without modifying their internal imports."""
    for path in (COMPARATOR_DIR, QA_DIR):
        path_str = str(path)
        if path_str not in sys.path:
            sys.path.insert(0, path_str)


def load_subapp(alias: str, file_path: Path) -> ModuleType:
    """Load a subproject's app.py under a unique module alias to avoid name collisions."""
    configure_sys_path()
    if alias in sys.modules:
        return sys.modules[alias]
    spec = importlib.util.spec_from_file_location(alias, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module spec from {file_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[alias] = module
    spec.loader.exec_module(module)
    return module
