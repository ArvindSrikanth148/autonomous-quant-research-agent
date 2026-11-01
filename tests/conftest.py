"""Shared pytest setup for importing the vendored Project 1 source tree."""

import sys
from pathlib import Path


PROJECT1_ROOT = Path(__file__).resolve().parents[1] / "vendor" / "project1_engine"
PROJECT1_SRC = PROJECT1_ROOT / "src"
for project1_path in (PROJECT1_ROOT, PROJECT1_SRC):
    if str(project1_path) not in sys.path:
        sys.path.insert(0, str(project1_path))
