"""Measure mesh size, geometry time, and held-out quality across grid resolutions."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from evaluate_tum import (CAMERA, ROS_CAMERA, SIZE, aggregate, read_depth, read_rgb, read_track, select_pairs,
                          source_metrics, tally, target_occluded_in_source)
from reconstruct import DEFAULT_MODEL, DepthAnything, build_scene, load_metric_scale
from render import render, write_glb


def study(dataset, calibration, sources, widths):
    camera = CAMERA if "freiburg3" in dataset.name else ROS_CAMERA
    frames = read_track(dataset)
    model = DepthAnything(DEFAULT_MODEL, threads=1, metric_scale=load_metric_scale(calibration, DEFAULT_MODEL))
    matches = [(i, j) for i, pairs in select_pairs(frames, sources) for goal, j in pairs if goal == .07]
    if not matches:
        raise ValueError("Expected at least one camera pair with around 7 cm of movement")
    records = {width: [] for width in widths}
    glb_samples = set(np.linspace(0, len(matches) - 1, min(12, len(matches))).astype(int))
    with TemporaryDirectory(prefix="mesh-budget-") as directory:
        path = Path(directory) / "sample.glb"
        for step, (i, j) in enumerate(matches):
            src, tgt = frames[i], frames[j]
            rgb = read_rgb(src.rgb)
            guess = model(rgb)
            true_source, true_target = read_depth(src.depth), read_depth(tgt.depth)
            target_rgb = read_rgb(tgt.rgb)
            translation = src.camera_to_world.T @ (tgt.position - src.position)
            rotation = src.camera_to_world.T @ tgt.camera_to_world
            valid = (true_target >= .35) & (true_target <= 6.0)
            hidden = valid & target_occluded_in_source(true_target, true_source, translation, rotation, camera)
            original = source_metrics(true_source, guess)
            for width in widths:
                start = perf_counter()
                layers = build_scene(rgb, guess, camera, grid_long_edge=width)
                mesh_seconds = perf_counter() - start
                predicted_rgb, predicted_depth, layer = render(layers, camera, SIZE, translation, rotation)
                bytes_on_disk = None
                if step in glb_samples:
                    write_glb(path, layers, camera)
                    bytes_on_disk = path.stat().st_size
                records[width].append({
                    "source_depth": original, "maximum_grid_side": width, "triangles": sum(len(m.faces) for m in layers),
                    "mesh_seconds": mesh_seconds, "glb_bytes": bytes_on_disk,
                    "views": [{"goal_m": .07, "all": tally(true_target, target_rgb, predicted_depth, predicted_rgb, layer, valid),
                               "disoccluded": tally(true_target, target_rgb, predicted_depth, predicted_rgb, layer, hidden)}],
                })
            if (step + 1) % 20 == 0:
                print(f"{step + 1}/{len(matches)} source–target pairs", flush=True)

    results = {}
    for width, rows in records.items():
        performance_rows = rows[1:] or rows
        results[width] = {"metrics": aggregate(rows)["by_displacement"]["0.070"],
                          "median_triangles": int(np.median([r["triangles"] for r in rows])),
                          "median_meshing_seconds": float(np.median([r["mesh_seconds"] for r in performance_rows])),
                          "median_glb_bytes": int(np.median([r["glb_bytes"] for r in rows if r["glb_bytes"] is not None]))}
    return {"sequence": dataset.name, "pairs": len(matches), "glb_sample_pairs": len(glb_samples),
            "frozen_model": DEFAULT_MODEL.name, "grid_sizes": results}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence", type=Path)
    parser.add_argument("--calibration", type=Path, default=Path("profiles/nyu_scale.json"))
    parser.add_argument("--sources", type=int, default=100)
    parser.add_argument("--grid", type=int, nargs="+", default=[256, 384, 512])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.sources < 1 or len(set(args.grid)) != len(args.grid) or not all(32 <= value <= 1024 for value in args.grid):
        parser.error("Expected a positive source count and distinct grid widths within [32, 1024]")
    result = study(args.sequence, args.calibration, args.sources, args.grid)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for width, row in result["grid_sizes"].items():
        hidden = row["metrics"]["disoccluded"]
        print(width, row["median_triangles"], row["median_glb_bytes"], row["median_meshing_seconds"],
              hidden["coverage"], hidden["depth_inlier_fraction"], flush=True)


if __name__ == "__main__":
    main()
