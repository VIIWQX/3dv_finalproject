"""Fit one metric scale on the official NYU Depth V2 training split."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as parquet
from scipy.io import loadmat

from assets import sha256
from evaluate_nyu import CROP, read_image
from reconstruct import DEFAULT_MODEL, DEFAULT_SHORT_EDGE, DepthAnything


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training", nargs="+", type=Path)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--short-edge", type=int, default=DEFAULT_SHORT_EDGE)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args(argv)

    files = [parquet.ParquetFile(path) for path in args.training]
    frame_ids = [value for file in files for value in file.read(columns=["index"])["index"].to_pylist()]
    official = set(loadmat(args.splits)["trainNdxs"].ravel().tolist())
    observed = set(frame_ids)
    if len(frame_ids) != len(official) or len(observed) != len(official):
        parser.error("Expected every official training index exactly once")
    if observed != official and {value + 1 for value in observed} != official:
        parser.error("Parquet IDs do not match the official train split")

    model = DepthAnything(args.model, threads=args.threads, short_edge=args.short_edge)
    by_scene = defaultdict(list)
    count = 0
    for file in files:
        for batch in file.iter_batches(batch_size=8, columns=["image", "depth", "scene"]):
            for row in batch.to_pylist():
                rgb = read_image(row["image"], "RGB")
                gt = read_image(row["depth"]).astype(np.float32)[CROP] / 1000
                pred = model(rgb)[CROP]
                valid = (gt >= 0.10) & (gt <= 10.0)
                if valid.any():
                    log_scale = float(np.median(np.log(gt[valid]) - np.log(pred[valid])))
                    by_scene[row["scene"]].append(log_scale)
                count += 1
                if count % 40 == 0:
                    print(f"{count}/{len(frame_ids)} training frames", flush=True)

    per_scene = [np.median(log_scales) for log_scales in by_scene.values()]
    if not per_scene:
        raise ValueError("Training split did not contain valid depth measurements")
    record = {"metric_scale": float(np.exp(np.median(per_scene))), "training_frames": count,
              "training_scenes": len(per_scene), "model": args.model.name,
              "model_input_short_edge": args.short_edge,
              "model_sha256": sha256(args.model),
              "aggregation": "median log ground-truth-to-prediction ratio, balanced by scene"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2), flush=True)


if __name__ == "__main__":
    main()
