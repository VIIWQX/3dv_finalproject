"""Measure how often the completed scene fills raster holes at real TUM camera poses."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from assets import LAMA, MOGE2, ROOT
from complete_background import LaMa, complete_scene
from evaluate_tum import (CAMERA, ROS_CAMERA, SIZE, read_depth, read_rgb, read_track, select_pairs,
                          tally, target_occluded_in_source)
from moge_depth import MoGeDepth
from reconstruct import build_scene
from render import cropped, render


def estimate_views(sequence, model, inpaint, count, output):
    frames = read_track(sequence)
    camera = CAMERA if "freiburg3" in sequence.name else ROS_CAMERA
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for number, (index, pairs) in enumerate(select_pairs(frames, count), 1):
        checkpoint = output / f"{index:05d}.json"
        if checkpoint.exists():
            records.append(json.loads(checkpoint.read_text(encoding="utf-8")))
            continue
        frame = frames[index]
        rgb, input_truth = read_rgb(frame.rgb), read_depth(frame.depth)
        prediction = model.predict(rgb, camera)
        original = build_scene(rgb, prediction.depth, camera, geometry="normal-planar",
                               normals=prediction.normals, valid=prediction.valid)
        start = perf_counter()
        repaired = complete_scene(original, camera, SIZE, .10, inpaint)
        record = {"source": frame.rgb.name, "completion_seconds": perf_counter() - start, "views": []}
        for goal, target in pairs:
            expected = frames[target]
            translation = frame.camera_to_world.T @ (expected.position - frame.position)
            rotation = frame.camera_to_world.T @ expected.camera_to_world
            true_depth, true_rgb = read_depth(expected.depth), read_rgb(expected.rgb)
            valid = (true_depth >= .35) & (true_depth <= 6)
            hidden = valid & target_occluded_in_source(true_depth, input_truth, translation, rotation, camera)
            base, base_depth, base_labels = render(original, camera, SIZE, translation, rotation)
            new, new_depth, new_labels = render(repaired, camera, SIZE, translation, rotation)
            base_area, new_area = cropped(base_labels), cropped(new_labels)
            record["views"].append({"goal_m": goal, "target": expected.rgb.name,
                                    "scored_image_pixels": base_area.size,
                                    "holes_before": int((base_area == 0).sum()),
                                    "holes_after": int((new_area == 0).sum()),
                                    "covered_pixels_overdrawn": int(((base_area > 0) & (new_area > 2)).sum()),
                                    "before": tally(true_depth, true_rgb, base_depth, base, base_labels, hidden),
                                    "after": tally(true_depth, true_rgb, new_depth, new, new_labels, hidden)})
        partial = checkpoint.with_suffix(".tmp")
        partial.write_text(json.dumps(record) + "\n", encoding="utf-8")
        partial.replace(checkpoint)
        records.append(record)
        print(f"{sequence.name} {number}/{count}", flush=True)
    return records


def summarize(records):
    groups = {}
    for displacement in (.035, .07, .115):
        views = [view for row in records for view in row["views"] if view["goal_m"] == displacement]
        if not views:
            continue
        totals = {key: sum(view[key] for view in views) for key in
                  ("scored_image_pixels", "holes_before", "holes_after", "covered_pixels_overdrawn")}
        for version in ("before", "after"):
            pixels = sum(view[version]["pixels"] for view in views)
            covered = sum(view[version]["covered"] for view in views)
            hits = sum(view[version]["depth_inliers"] for view in views)
            totals[version] = {"newly_visible_pixels": pixels, "covered": covered, "depth_hits": hits}
        groups[f"{displacement:.3f}"] = {"views": len(views), **totals}
    return {"sources": len(records), "view_count": sum(len(row["views"]) for row in records),
            "median_completion_seconds": float(np.median([row["completion_seconds"] for row in records])),
            "by_displacement": groups}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence", type=Path)
    parser.add_argument("--sources", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.sources < 1:
        parser.error("--sources must be positive")
    config = {"sequence": str(args.sequence.resolve()), "sources": args.sources,
              "moge_sha256": MOGE2.sha256, "lama_sha256": LAMA.sha256}
    args.output.mkdir(parents=True, exist_ok=True)
    settings = args.output / "settings.json"
    if settings.is_file() and json.loads(settings.read_text()) != config:
        parser.error("Choose a different directory for a different benchmark input")
    settings.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    model, inpaint = MoGeDepth(ROOT / MOGE2.path), LaMa(ROOT / LAMA.path)
    records = estimate_views(args.sequence, model, inpaint, args.sources, args.output / "cases")
    summary = {"sequence": args.sequence.name, **summarize(records)}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
