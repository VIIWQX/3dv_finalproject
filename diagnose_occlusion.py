"""Isolate errors caused by source depth on a fixed set of TUM camera pairs."""

import argparse
import json
from pathlib import Path

import numpy as np

from evaluate_tum import (CAMERA, ROS_CAMERA, SIZE, aggregate, read_depth, read_rgb, read_track, select_pairs,
                          source_metrics, tally, target_occluded_in_source)
from reconstruct import DEFAULT_MODEL, DepthAnything, build_scene, load_metric_scale
from render import render


def diagnose(folder, model, count):
    camera = CAMERA if "freiburg3" in folder.name else ROS_CAMERA
    frames = read_track(folder)
    cases = {"single_image": [], "source_depth_replacement": []}
    for index, matched in select_pairs(frames, count):
        source = frames[index]
        rgb = read_rgb(source.rgb)
        source_truth = read_depth(source.depth)
        estimate = model(rgb)
        measured = (source_truth >= .35) & (source_truth <= 6.0)
        replacement = np.where(measured, source_truth, estimate)
        depths = {"single_image": estimate, "source_depth_replacement": replacement}
        layers = {name: build_scene(rgb, depth, camera) for name, depth in depths.items()}
        frame_cases = {name: {"source_depth": source_metrics(source_truth, depth), "views": []}
                       for name, depth in depths.items()}
        for goal, j in matched:
            target = frames[j]
            true_rgb, true_depth = read_rgb(target.rgb), read_depth(target.depth)
            translation = source.camera_to_world.T @ (target.position - source.position)
            rotation = source.camera_to_world.T @ target.camera_to_world
            valid = (true_depth >= .35) & (true_depth <= 6.0)
            hidden = valid & target_occluded_in_source(true_depth, source_truth, translation, rotation, camera)
            for name, mesh in layers.items():
                predicted_rgb, predicted_depth, labels = render(mesh, camera, SIZE, translation, rotation)
                frame_cases[name]["views"].append({
                    "goal_m": goal,
                    "all": tally(true_depth, true_rgb, predicted_depth, predicted_rgb, labels, valid),
                    "disoccluded": tally(true_depth, true_rgb, predicted_depth, predicted_rgb, labels, hidden),
                })
        for name, case in frame_cases.items():
            cases[name].append(case)
    return {name: aggregate(records) for name, records in cases.items()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence", nargs="+", type=Path)
    parser.add_argument("--calibration", type=Path, default=Path("profiles/nyu_scale.json"))
    parser.add_argument("--sources", type=int, default=60)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.sources < 1:
        parser.error("--sources must be positive")
    model = DepthAnything(DEFAULT_MODEL, threads=1, metric_scale=load_metric_scale(args.calibration, DEFAULT_MODEL))
    results = {"protocol": "Replace valid source depth pixels with sensor readings only for the diagnostic run",
               "sequences": {folder.name: diagnose(folder, model, args.sources) for folder in args.sequence}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    for sequence, conditions in results["sequences"].items():
        for condition, value in conditions.items():
            stats = value["by_displacement"]["0.070"]["disoccluded"]
            print(sequence, condition, value["views"], stats["coverage"], stats["depth_inlier_fraction"], flush=True)


if __name__ == "__main__":
    main()
