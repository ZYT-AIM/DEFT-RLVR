#!/usr/bin/env python3
"""Keep records with a local file URI for every camera."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _mp4_url(item: object) -> str | None:
    url = item.get("video") if isinstance(item, dict) else item
    if isinstance(url, dict):
        url = url.get("path") or url.get("video")
    return url if isinstance(url, str) else None


def is_mp4_only(record: dict) -> bool:
    videos = record.get("videos") or []
    if not videos:
        return False
    for v in videos:
        url = _mp4_url(v)
        if not (url and url.startswith("file://")):
            return False
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description="filter verl-RL jsonl to mp4-only records")
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    kept = skipped = 0
    with args.input.open("r", encoding="utf-8") as f, args.output.open("w", encoding="utf-8") as o:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            if is_mp4_only(record):
                o.write(line)
                kept += 1
            else:
                skipped += 1
    print(json.dumps({"input": str(args.input), "output": str(args.output),
                      "kept": kept, "skipped": skipped}, ensure_ascii=False))
    if kept == 0:
        print("WARNING: 0 mp4-only records kept", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
