# -*- coding: utf-8 -*-
"""
fetch_wheel.py — 可断点续传的并行分块下载器（专治大文件慢速源）

背景：uv/pip 被杀后大 wheel 会整个重下（uv 缓存只见完整文件），
本脚本把文件切成 20MB 分块，8 线程并行，每块独立续传，
杀掉重跑只会从未完成的分块继续。

用法：
    .financial_assistant/Scripts/python.exe tools/fetch_wheel.py <url> <输出路径> [期望字节数]
分块状态存在 <输出路径>.parts/ 目录，全部完成后自动合并并删除分块。
"""

import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import urllib.request

PART_SIZE = 20_000_000
WORKERS = 8


def fetch_range(url: str, start: int, end: int, dest: Path) -> bool:
    """下载 [start, end] 到 dest，已存在的部分自动续传。"""
    have = dest.stat().st_size if dest.exists() else 0
    want = end - start + 1
    if have >= want:
        return True
    req = urllib.request.Request(
        url, headers={"Range": f"bytes={start + have}-{end}"})
    with urllib.request.urlopen(req, timeout=60) as resp, \
            open(dest, "ab") as f:
        while True:
            buf = resp.read(1 << 20)
            if not buf:
                break
            f.write(buf)
    return dest.stat().st_size >= want


def main() -> None:
    url, out = sys.argv[1], Path(sys.argv[2])
    total = int(sys.argv[3]) if len(sys.argv) > 3 else None

    if total is None:
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=30) as resp:
            total = int(resp.headers["Content-Length"])
    print(f"目标: {total / 1e9:.2f} GB → {out}")

    if out.exists() and out.stat().st_size == total:
        print("✅ 文件已完整存在，无需下载")
        return

    parts_dir = out.parent / f"{out.name}.parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    ranges = []
    for i, start in enumerate(range(0, total, PART_SIZE)):
        end = min(start + PART_SIZE - 1, total - 1)
        ranges.append((start, end, parts_dir / f"part_{i:04d}"))

    t0 = time.time()
    while True:
        todo = [(s, e, p) for s, e, p in ranges
                if not p.exists() or p.stat().st_size < e - s + 1]
        if not todo:
            break
        done_bytes = sum(min(p.stat().st_size if p.exists() else 0, e - s + 1)
                         for s, e, p in ranges)
        print(f"进度: {done_bytes / 1e9:.2f}/{total / 1e9:.2f} GB "
              f"({done_bytes * 100 // total}%) 剩余分块 {len(todo)}",
              flush=True)
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            list(pool.map(lambda a: fetch_range(url, *a), todo))

    # 合并
    print("分块完成，合并中...")
    with open(out, "wb") as f:
        for _, _, p in ranges:
            f.write(p.read_bytes())
    assert out.stat().st_size == total, "合并后大小不符！"
    for _, _, p in ranges:
        p.unlink()
    parts_dir.rmdir()
    dt = time.time() - t0
    print(f"✅ 完成: {out}  {total / 1e9:.2f} GB  用时 {dt / 60:.1f} 分钟")


if __name__ == "__main__":
    main()
