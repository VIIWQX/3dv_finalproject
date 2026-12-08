"""Check RGB-D and camera alignment using only the TUM ground-truth observations."""

import argparse
import json
from pathlib import Path

import numpy as np

from evaluate_tum import CAMERA, ROS_CAMERA, SIZE, read_depth, read_rgb, read_track, select_pairs
from render import cropped


def inspect_sequence(folder, sample_count):
    frames = read_track(folder)
    camera = CAMERA if "freiburg3" in folder.name else ROS_CAMERA
    y, x = np.indices((SIZE[1], SIZE[0]), dtype=np.float32)
    x = (x - camera.cx) / camera.fx
    y = (y - camera.cy) / camera.fy
    cases = []
    for index, matches in select_pairs(frames, sample_count):
        _, target_index = min(matches, key=lambda match: abs(match[0] - 0.07))
        src, tgt = frames[index], frames[target_index]
        rotation = src.camera_to_world.T @ tgt.camera_to_world
        translation = src.camera_to_world.T @ (tgt.position - src.position)
        depth = read_depth(tgt.depth)
        xyz = np.stack((x * depth, y * depth, depth), axis=-1)
        sx, sy, sz = (xyz @ rotation.T + translation).transpose(2, 0, 1)
        u = np.rint(camera.fx * sx / np.maximum(sz, 0.01) + camera.cx).astype(int)
        v = np.rint(camera.fy * sy / np.maximum(sz, 0.01) + camera.cy).astype(int)
        valid = (depth >= .35) & (depth <= 6.0) & (sz >= .35) & (sz <= 6.0)
        valid &= (u >= 0) & (u < SIZE[0]) & (v >= 0) & (v < SIZE[1])
        u, v = np.clip(u, 0, SIZE[0] - 1), np.clip(v, 0, SIZE[1] - 1)
        source_depth = read_depth(src.depth)[v, u]
        valid &= (source_depth >= .35) & (source_depth <= 6.0)
        matched = valid & (np.abs(source_depth - sz) < np.maximum(.05, .04 * sz))
        valid_crop, match_crop = cropped(valid), cropped(matched)
        src_pixels = cropped(read_rgb(src.rgb)[v, u])[match_crop].astype(np.float32)
        tgt_pixels = cropped(read_rgb(tgt.rgb))[match_crop].astype(np.float32)
        if not valid_crop.any() or not match_crop.any():
            continue
        cases.append({"source": src.rgb.name, "target": tgt.rgb.name, "matched_pixels": int(match_crop.sum()),
                      "depth_consistent_fraction": float(match_crop.sum() / valid_crop.sum()),
                      "rgb_mae_0_to_1": float(np.mean(np.abs(src_pixels - tgt_pixels)) / 255)})

    return {"sequence": folder.name, "candidate_frames": len(frames), "camera": vars(camera),
            "sampled_pairs": len(cases), "median_consistent_fraction": float(np.median([c["depth_consistent_fraction"] for c in cases])),
            "median_rgb_mae_0_to_1": float(np.median([c["rgb_mae_0_to_1"] for c in cases])), "pairs": cases}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence", nargs="+", type=Path)
    parser.add_argument("--pairs-per-sequence", type=int, default=24)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.pairs_per_sequence <= 0:
        parser.error("--pairs-per-sequence must be positive")
    sequences = [inspect_sequence(folder, args.pairs_per_sequence) for folder in args.sequence]
    if not all(sequence["sampled_pairs"] for sequence in sequences):
        raise ValueError("No depth-consistent target rays for at least one sequence")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(sequences, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for sequence in sequences:
        print(sequence["sequence"], sequence["sampled_pairs"], f"RGB MAE {sequence['median_rgb_mae_0_to_1']:.4f}", flush=True)


if __name__ == "__main__":
    main()
