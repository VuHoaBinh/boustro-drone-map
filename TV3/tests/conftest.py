"""Cho phép chạy `python -m pytest TV3/tests` từ thư mục gốc của repo."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
