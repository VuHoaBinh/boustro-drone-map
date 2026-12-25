"""Chép mã trong TV3/ordering/ vào các ô tương ứng của notebook TV3.

    python TV3/dong_bo_notebook.py

Mã gốc nằm ở ordering/ (có unit test). Notebook phải tự chạy được một mình nên giữ
một bản chép; mỗi ô chép bắt đầu bằng dòng "# ===== TV3 · ordering/<tên file> =====".
"""

import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
NOTEBOOK = HERE / "TV3_thu_tu_o.ipynb"
HEADER = re.compile(r"# ===== TV3 · ordering/(\w+\.py) =====")


def inline(name: str) -> str:
    """Nội dung một module, bỏ các dòng import nội bộ vì mọi lớp đã có sẵn trong notebook."""
    source = (HERE / "ordering" / name).read_text(encoding="utf-8")
    source = re.sub(r"^from \.\w+ import (\([^)]*\)|[^\n]*)\n", "", source, flags=re.MULTILINE)
    return f"# ===== TV3 · ordering/{name} =====\n{source.rstrip()}"


def main() -> None:
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    updated = 0
    for cell in notebook["cells"]:
        found = HEADER.match("".join(cell["source"]))
        if found:
            cell["source"] = inline(found[1]).splitlines(keepends=True)
            updated += 1
    NOTEBOOK.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"đã cập nhật {updated} ô mã")


if __name__ == "__main__":
    main()
