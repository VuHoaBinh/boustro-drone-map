"""Tải bản đồ và đường bay mà bài MRCPP (Raxit và cộng sự, RA-L 2026) công bố, vào data/mrcpp/.

    python TV3/tai_mrcpp.py      (cần mạng; tệp đã có thì bỏ qua)

Nguồn: github.com/AiRLab-UNO/mrcpp, cố định ở một phiên bản. Kho đó không ghi giấy phép, nên nhóm chỉ tải
về để đo và so sánh, không chép vào repo của nhóm. Không tải và không chạy mã của họ.
"""

import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

VERSION = "9ecded956ed62e504f76a5db1db0d3ac719a9aec"
LIST = f"https://api.github.com/repos/AiRLab-UNO/mrcpp/git/trees/{VERSION}?recursive=1"
SOURCE = f"https://raw.githubusercontent.com/AiRLab-UNO/mrcpp/{VERSION}/"
FOLDER = Path(__file__).resolve().parent / "data" / "mrcpp"
WANTED = ("Experiments/experiments_benchmark/", "planner_data/planner_paths_with")
MAP_FILES = ("fly_zone.csv", "no_fly_zone_0.csv", "start_point.csv", "request.json")


def wanted(path: str) -> bool:
    folder, _, name = path.rpartition("/")
    if path.startswith(WANTED[0]):
        return name in MAP_FILES
    return path.startswith(WANTED[1]) and name.endswith((".csv", ".txt")) and ".." not in folder


def fetch(path: str) -> None:
    target = FOLDER / path
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(SOURCE + path, timeout=60) as answer:
            target.write_bytes(answer.read())


def main() -> None:
    with urllib.request.urlopen(LIST, timeout=60) as answer:
        paths = [item["path"] for item in json.load(answer)["tree"] if item["type"] == "blob"]
    with ThreadPoolExecutor(8) as pool:
        found = list(pool.map(fetch, filter(wanted, paths)))
    print(f"{len(found)} tệp trong {FOLDER}")


if __name__ == "__main__":
    main()
