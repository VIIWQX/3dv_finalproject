"""Measure source-depth accuracy on the NYU Depth V2 official labeled test split."""

import argparse
import csv
import hashlib
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
import pyarrow.parquet as parquet
from scipy.io import loadmat

from assets import sha256
from geometry import Camera
from reconstruct import (BASELINE, DEFAULT_MODEL, DEFAULT_SHORT_EDGE, GEOMETRY_METHODS, DepthAnything, build_scene,
                         load_metric_scale, write_scene)


CAMERA = Camera(518.8579, 519.4696, 325.5824, 253.7362)
CROP = np.s_[45:471, 41:601]
DEMO_TYPES = {"bedroom", "classroom", "kitchen", "living_room"}


def read_image(column, mode=None):
    with Image.open(BytesIO(column["bytes"])) as image:
        if mode is not None:
            image = image.convert(mode)
        return np.asarray(image)


def metrics(truth, prediction):
    truth, prediction = truth[CROP], prediction[CROP]
    valid = (truth >= 0.10) & (truth <= 10.0)
    truth, prediction = truth[valid], prediction[valid]
    error = np.abs(truth - prediction)
    ratios = np.maximum(truth / prediction, prediction / truth)
    return {"pixels": int(len(truth)), "abs_rel_sum": float((error / truth).sum(dtype=np.float64)),
            "squared_m_sum": float(np.square(error).sum(dtype=np.float64)), "delta1_count": int((ratios < 1.25).sum())}


def summarize(rows):
    pixels = sum(row["pixels"] for row in rows)
    return {"frames": len(rows), "pixels": pixels,
            "abs_rel": sum(row["abs_rel_sum"] for row in rows) / pixels if pixels else None,
            "rmse_m": (sum(row["squared_m_sum"] for row in rows) / pixels) ** 0.5 if pixels else None,
            "delta1": sum(row["delta1_count"] for row in rows) / pixels if pixels else None}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--splits", type=Path, help="Optional official splits.mat for checking all frame IDs")
    parser.add_argument("--calibration", type=Path, help="Scale calibration fitted using the official training split")
    parser.add_argument("--short-edge", type=int, default=DEFAULT_SHORT_EDGE)
    parser.add_argument("--geometry", choices=GEOMETRY_METHODS, default="planar")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args(argv)

    data = parquet.ParquetFile(args.dataset)
    if data.metadata.num_rows != 654:
        parser.error("Expected the 654-frame test split")
    args.output.mkdir(parents=True, exist_ok=True)
    scale = load_metric_scale(args.calibration, args.model, args.short_edge)
    fingerprint = hashlib.sha256()
    for filename in ("evaluate_nyu.py", "reconstruct.py", "geometry.py", "geometry_v2.py", "render.py"):
        fingerprint.update(Path(__file__).with_name(filename).read_bytes())
    settings = {"dataset": str(args.dataset.resolve()), "dataset_sha256": sha256(args.dataset),
                "model_sha256": sha256(args.model), "metric_scale": scale,
                "geometry": args.geometry, "short_edge": args.short_edge, "threads": args.threads,
                "code_sha256": fingerprint.hexdigest()}
    config = args.output / "settings.json"
    if config.exists() and json.loads(config.read_text()) != settings:
        parser.error("The output belongs to a different run. Choose a new output directory.")
    config.write_text(json.dumps(settings, indent=2) + "\n")
    checkpoints = args.output / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    model = DepthAnything(args.model, threads=args.threads, short_edge=args.short_edge, metric_scale=scale)
    demos, records, measures = {}, [], []
    for batch in data.iter_batches(batch_size=8, columns=["image", "depth", "index", "scene", "scene_type"]):
        for row in batch.to_pylist():
            category = row["scene_type"]
            checkpoint = checkpoints / f"{row['index']:04d}.json"
            if checkpoint.exists():
                done = json.loads(checkpoint.read_text())
                if done["record"]["index"] != row["index"] or done["record"]["scene"] != row["scene"]:
                    raise ValueError(f"Checkpoint does not match frame {row['index']}")
                measures.append(done["seconds"])
                records.append(done["record"])
                if done["demo"]:
                    demos[category] = done["demo"]
                continue
            rgb = read_image(row["image"], "RGB")
            truth = read_image(row["depth"]).astype(np.float32) / 1000
            if truth.shape != (480, 640) or rgb.shape != (480, 640, 3):
                raise ValueError(f"Unexpected NYU Depth V2 frame dimensions at {row['index']}")
            start = perf_counter()
            depth = model(rgb)
            duration = perf_counter() - start
            measures.append(duration)
            record = {"index": row["index"], "scene": row["scene"], "scene_type": category,
                      **metrics(truth, depth)}
            records.append(record)
            demo = None
            if category in DEMO_TYPES and category not in demos:
                mesh = build_scene(rgb[CROP], depth[CROP], CAMERA.cropped(41, 45), geometry=args.geometry)
                path = args.output / "demos" / category
                write_scene(path, rgb[CROP], depth[CROP], CAMERA.cropped(41, 45), mesh, BASELINE, video=True)
                demo = {"index": row["index"], "scene": row["scene"], "faces": [len(layer.faces) for layer in mesh]}
                demos[category] = demo
            temp = checkpoint.with_suffix(".tmp")
            temp.write_text(json.dumps({"record": record, "seconds": duration, "demo": demo}) + "\n")
            temp.replace(checkpoint)
            if len(records) % 25 == 0:
                print(f"{len(records)}/654 NYUv2 source frames", flush=True)
    observed_ids = {row["index"] for row in records}
    if len(observed_ids) != 654:
        raise ValueError("NYU Depth V2 test IDs are not unique")
    if args.splits:
        official_ids = set(loadmat(args.splits)["testNdxs"].ravel().tolist())
        if observed_ids != official_ids and {index + 1 for index in observed_ids} != official_ids:
            raise ValueError("Downloaded frame IDs do not match the official test split")
    with (args.output / "cases.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    summary = summarize(records)
    summary["official_split_ids_verified"] = args.splits is not None
    summary["metric_scale"] = scale
    summary["geometry"] = args.geometry
    summary["cpu_inference_threads"] = args.threads
    summary["model_input_short_edge"] = args.short_edge
    summary["median_cpu_inference_seconds"] = float(np.median(measures))
    summary["by_scene_type"] = {category: summarize([r for r in records if r["scene_type"] == category])
                                for category in sorted({record["scene_type"] for record in records})}
    summary["demo_scenes"] = demos
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
