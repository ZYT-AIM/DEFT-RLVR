#!/usr/bin/env python3
"""Localize relative media/ paths and existing file URIs. Leave annotations without media intact."""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from pathlib import Path

# Only rewrite the media prefix of local paths.
_MEDIA_PREFIX_RE = re.compile(r"^(?:file://.*/)?media/")


def localize_record(record: dict, new_prefix: str) -> int:
    """原地把 record.videos[*].video 的 media 前缀替换为 new_prefix; 返回替换数。"""
    changed = 0
    videos = record.get("videos")
    if not isinstance(videos, list):
        return 0
    for v in videos:
        if not isinstance(v, dict):
            continue
        url = v.get("video")
        if isinstance(url, str) and _MEDIA_PREFIX_RE.search(url):
            v["video"] = _MEDIA_PREFIX_RE.sub(lambda _: new_prefix, url)
            changed += 1
    return changed


def localize_file(jsonl: Path, data_root: str, output: Path | None) -> tuple[int, int]:
    new_prefix = f"file://{data_root.rstrip('/')}/media/"
    out = output or jsonl
    n = changed = 0
    tmp = out.with_suffix(out.suffix + ".tmp") if output is None else out.with_suffix(".tmp")
    with jsonl.open("r", encoding="utf-8") as fin, tmp.open("w", encoding="utf-8") as fout:
        for ln in fin:
            if not ln.strip():
                fout.write(ln)
                continue
            record = json.loads(ln)
            changed += localize_record(record, new_prefix)
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
            n += 1
    tmp.replace(out)
    return n, changed


def main() -> None:
    ap = argparse.ArgumentParser(description="Localize video.mp4 paths in RL jsonl to a data root.")
    ap.add_argument("--jsonl", required=True, action="append", help="jsonl 文件或 glob(可多个 --jsonl)")
    ap.add_argument("--data-root", required=True, help="数据根绝对路径(media/ 在其下); 例 /path/to/DEFT-RLVR-data")
    ap.add_argument("--output", default=None, help="可选: 输出到新文件而非原地改写(每个 --jsonl 一个 --output, 同序)")
    args = ap.parse_args()

    files: list[str] = []
    for pat in args.jsonl:
        matched = glob.glob(pat)
        files.extend(matched if matched else [pat])
    outputs = args.output.split(",") if args.output else [None] * len(files)
    if len(outputs) != len(files):
        raise SystemExit(f"--output 数({len(outputs)}) != jsonl 数({len(files)})")

    tot_n = tot_c = 0
    for f, o in zip(files, outputs):
        p = Path(f)
        if not p.exists():
            print(f"[skip] {f} not found", file=sys.stderr)
            continue
        n, c = localize_file(p, args.data_root, Path(o) if o else None)
        tot_n += n
        tot_c += c
        print(f"[done] {f}: {n} records, {c} video urls localized -> {o or f}", flush=True)
    print(f"== total: {tot_n} records, {tot_c} urls localized (data_root={args.data_root}) ==", flush=True)


if __name__ == "__main__":
    main()
