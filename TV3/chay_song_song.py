"""Chạy một thí nghiệm trên nhiều tiến trình; ghi kết quả sau mỗi việc nên dừng giữa chừng vẫn chạy tiếp được."""

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, Iterable

from ordering import environment

WORKERS = int(os.environ.get("TV3_WORKERS", 4))


def nothing(*_) -> str:
    return ""


def run_all(
    result: Path,
    study: Callable,
    tasks: Iterable,
    task_of: Callable,
    settings: dict,
    prepare: Callable = nothing,
    show: Callable = nothing,
) -> None:
    """Chạy study cho mọi việc trong tasks chưa có trong tệp result.

    task_of(report) là việc đã sinh ra report; prepare chạy trước ở mỗi tiến trình (biên dịch Numba);
    show(report) là phần in thêm. Một việc lỗi không chặn các việc khác nhưng được báo rõ.
    """
    reports = json.loads(result.read_text(encoding="utf-8"))["reports"] if result.exists() else []
    done = set(map(task_of, reports))
    waiting = [task for task in tasks if task not in done]
    started, failed, total = time.time(), 0, len(waiting) + len(done)
    result.parent.mkdir(exist_ok=True)
    prepare()
    with ProcessPoolExecutor(WORKERS, initializer=prepare) as pool:
        running = {pool.submit(study, task): task for task in waiting}
        for future in as_completed(running):
            if future.exception():
                failed += 1
                print("LỖI", running[future], repr(future.exception()), flush=True)
                continue
            reports.append(future.result())
            content = {**settings, "environment": environment(), "reports": reports}
            result.write_text(json.dumps(content), encoding="utf-8")
            print(
                f"{len(reports)}/{total} sau {time.time() - started:.0f}s",
                running[future],
                show(reports[-1]),
                flush=True,
            )
    print(f"XONG, {failed} việc lỗi")
