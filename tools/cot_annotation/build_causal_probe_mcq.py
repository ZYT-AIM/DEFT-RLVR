#!/usr/bin/env python3
"""Build counterfactual MCQ probes for strong-causal scenes (GT decel/stop + verified agent).

For each selected record:
  - oracle      = GT trajectory waypoints (the real decel/stop maneuver)
  - counterfactual hard negative = "ignore the agent, keep current speed straight" (constant
    velocity extrapolation from the ego state; SAME initial direction/speed as GT, only the
    later braking is removed)
  - filler_mild = partial slow-down (blend GT and counterfactual)
  - filler_overstop = over-aggressive brake (stop within ~1 step)
All four share the same start/heading and a comparable speed scale, so neither the
"match-current-speed" shortcut nor the direction/instruction shortcut can pick the oracle —
the teacher must read whether the scene actually requires braking.

Camera frames (3 streams x 4 frames) are decoded HERE to jpg and written into the record as
front/front_left/front_right_camera_paths, so annotate_vllm_mcq's collect_camera_frames uses
the materialized JPEGs. Input videos must have a local media path.
"""
from __future__ import annotations
import argparse, json, re, sys
from pathlib import Path
import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "third_party" / "verl"))
from tools.cot_annotation.annotate_vllm_unified import action_instruction  # noqa: E402

OPTION_LETTERS = ["A", "B", "C", "D", "E", "F"]


def gt_xy(rec) -> np.ndarray:
    arr = np.asarray(rec.get("gt_trajectory") or [], dtype=np.float32)
    return arr[:, :2] if arr.ndim == 2 and arr.shape[1] >= 2 else np.zeros((10, 2), np.float32)


def synth_candidates(rec, seed: int):
    """Return (candidates_xy: list[np.ndarray(10,2)], labels, oracle_local_index) BEFORE shuffle."""
    gt = gt_xy(rec)                          # oracle (decel/stop)
    n = len(gt)
    vel = np.asarray(rec.get("velocity") or [0.0, 0.0], dtype=np.float32)[:2]
    step = vel * 0.5                          # per-0.5s displacement at current speed
    if np.linalg.norm(step) < 1e-3:           # fallback: use GT first step
        step = gt[0].copy()
    # counterfactual: constant-velocity straight (ignore agent, no braking)
    cf = np.stack([step * (i + 1) for i in range(n)]).astype(np.float32)
    # mild slow-down: blend (keeps moving but slower than cf, faster than oracle)
    mild = (0.55 * cf + 0.45 * gt).astype(np.float32)
    # over-stop: stop almost immediately (freeze near first GT point)
    over = np.stack([gt[0] * min(1.0, 0.5 * (i + 1)) if i < 2 else gt[min(1, n - 1)] for i in range(n)]).astype(np.float32)
    cands = [gt, cf, mild, over]
    labels = ["oracle_gt", "counterfactual_constspeed", "filler_mild_slow", "filler_overstop"]
    # deterministic shuffle per record
    rng = np.random.RandomState(seed + (abs(hash(str(rec.get("token")))) % 100000))
    order = rng.permutation(len(cands))
    cands = [cands[i] for i in order]
    labels = [labels[i] for i in order]
    oracle_idx = int(list(order).index(0))
    return cands, labels, oracle_idx


def decode_three_cams(rec, out_frames: Path, token_safe: str, max_frames=4):
    vids = rec.get("video") or rec.get("videos") or []
    cameras = ("front", "front_left", "front_right")
    by_name = {v.get("cam_id"): v for v in vids if isinstance(v, dict) and v.get("cam_id") in cameras}
    selected = [by_name.get(cam) for cam in cameras] if by_name else vids[:3]
    if len(selected) != 3 or not all(selected):
        raise ValueError("Expected three camera streams")
    order = [(f"{cam}_camera_paths", item) for cam, item in zip(cameras, selected)]

    def frames_of(item):
        from verl.utils.dataset.vision_utils import process_video

        path = (item.get("path") or item.get("video")) if isinstance(item, dict) else item
        if not isinstance(path, str) or not path:
            raise ValueError("A video file is required for each camera")
        vt, _ = process_video({"video": path, "fps": 2.0}, image_patch_size=16, return_video_metadata=True)
        arr = vt.numpy() if hasattr(vt, "numpy") else np.asarray(vt)
        return [Image.fromarray(np.clip(frame.transpose(1, 2, 0), 0, 255).astype(np.uint8))
                for frame in arr[-max_frames:]]

    cam_paths = {}
    for key, item in order:
        frames = frames_of(item)
        paths = []
        for j, fr in enumerate(frames):
            fp = out_frames / f"{token_safe}_{key.removesuffix('_camera_paths')}_{j:02d}.jpg"
            fr.save(fp)
            paths.append(str(fp))
        cam_paths[key] = paths
    return cam_paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--pick", required=True, help="comma idx list into raw jsonl")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--decimals", type=int, default=2)
    args = ap.parse_args()

    pick = [int(x) for x in args.pick.split(",") if x.strip() != ""]
    raw = [json.loads(l) for l in open(args.raw) if l.strip()]
    out = Path(args.out_dir); (out / "cam_frames").mkdir(parents=True, exist_ok=True)
    fout = open(out / "causal_probe_mcq.jsonl", "w")
    key = open(out / "oracle_key.jsonl", "w")
    n_ok = 0
    for i in pick:
        rec = dict(raw[i])
        tok = str(rec.get("token") or i)
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", tok)[:50]
        try:
            cam_paths = decode_three_cams(rec, out / "cam_frames", safe)
        except Exception as e:
            print(f"[{i}] decode failed ({type(e).__name__})")
            continue
        cands_xy, labels, oracle_idx = synth_candidates(rec, args.seed)
        candidates = []
        for k, (xy, lab) in enumerate(zip(cands_xy, labels)):
            candidates.append({
                "letter": OPTION_LETTERS[k],
                "kind": lab,
                "action_label": action_instruction(xy),
                "waypoints_xy": [[round(float(x), args.decimals), round(float(y), args.decimals)] for x, y in xy],
            })
        rec.update(cam_paths)
        rec["mcq"] = {
            "num_candidates": len(candidates),
            "option_letters": OPTION_LETTERS[: len(candidates)],
            "option_token_ids": list(range(len(candidates))),  # placeholder; verify uses option_index
            "oracle_option_index": oracle_idx,
            "oracle_option_letter": OPTION_LETTERS[oracle_idx],
            "candidates": candidates,
            "probe": "counterfactual_causal",
        }
        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
        key.write(json.dumps({"token": tok, "idx": i, "gt_action": action_instruction(gt_xy(rec)),
                              "oracle_option_index": oracle_idx, "oracle_letter": OPTION_LETTERS[oracle_idx],
                              "kinds": labels}, ensure_ascii=False) + "\n")
        n_ok += 1
        print(f"[{i}] {tok}: oracle={OPTION_LETTERS[oracle_idx]}({labels[oracle_idx]}) cams={[len(v) for v in cam_paths.values()]}")
    fout.close(); key.close()
    print(f"\nBuilt {n_ok}/{len(pick)} probes -> {out}/causal_probe_mcq.jsonl")


if __name__ == "__main__":
    main()
