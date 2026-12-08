"""Stress-test one-photo reconstruction with smaller inputs and focal-length error."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from evaluate_tum import (CAMERA, ROS_CAMERA, SIZE, aggregate, read_depth, read_rgb, read_track, select_pairs, source_metrics,
                          tally, target_occluded_in_source)
from geometry import Camera
from reconstruct import DEFAULT_MODEL, DepthAnything, build_scene, load_metric_scale, resize_depth
from render import render


def study(dataset, calibration, count):
    frames = read_track(dataset)
    reference_camera = CAMERA if "freiburg3" in dataset.name else ROS_CAMERA
    scale = load_metric_scale(calibration, DEFAULT_MODEL)
    model = DepthAnything(DEFAULT_MODEL, threads=1, metric_scale=scale)
    scenarios = {"calibrated_640": [], "downsampled_320": [], "focal_x0.85": [], "focal_x1.15": []}
    for index, matches in select_pairs(frames, count):
        source = frames[index]
        near_seven = [(goal, j) for goal, j in matches if goal == .07]
        if not near_seven:
            continue
        goal, target_index = near_seven[0]
        target = frames[target_index]
        rgb = read_rgb(source.rgb)
        depth = model(rgb)
        depth_small = model(np.asarray(Image.fromarray(rgb).resize((320, 240), Image.Resampling.LANCZOS)))
        depth_up = resize_depth(depth_small, SIZE)
        true_src = read_depth(source.depth)
        true_tgt = read_depth(target.depth)
        rgb_tgt = read_rgb(target.rgb)
        rotation = source.camera_to_world.T @ target.camera_to_world
        translation = source.camera_to_world.T @ (target.position - source.position)
        valid = (true_tgt >= .35) & (true_tgt <= 6.0)
        hidden = valid & target_occluded_in_source(true_tgt, true_src, translation, rotation, reference_camera)
        for name, depth_input, focal_ratio in (("calibrated_640", depth, 1.0), ("downsampled_320", depth_up, 1.0),
                                               ("focal_x0.85", depth, 0.85), ("focal_x1.15", depth, 1.15)):
            camera = Camera(reference_camera.fx * focal_ratio, reference_camera.fy * focal_ratio,
                            reference_camera.cx, reference_camera.cy)
            mesh = build_scene(rgb, depth_input, camera)
            image, rendered_depth, layer = render(mesh, camera, SIZE, translation, rotation)
            metrics = {"goal_m": goal, "all": tally(true_tgt, rgb_tgt, rendered_depth, image, layer, valid),
                       "disoccluded": tally(true_tgt, rgb_tgt, rendered_depth, image, layer, hidden)}
            scenarios[name].append({"source_depth": source_metrics(true_src, depth_input), "views": [metrics]})
    if not scenarios["calibrated_640"]:
        raise ValueError("Expected camera pairs with about 7 cm displacement")
    return {"sequence": dataset.name, "requested_sources": count,
            "protocol": "Keep the source texture and camera motion; perturb only the depth input or focal assumption",
            "scenarios": {key: aggregate(records) for key, records in scenarios.items()}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence", type=Path)
    parser.add_argument("--calibration", type=Path, default=Path("profiles/nyu_scale.json"))
    parser.add_argument("--sources", type=int, default=64)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.sources < 1:
        parser.error("--sources must be positive")
    result = study(args.sequence, args.calibration, args.sources)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for name, values in result["scenarios"].items():
        print(name, values["views"], values["source_depth"]["abs_rel"],
              values["by_displacement"]["0.070"]["disoccluded"]["depth_inlier_fraction"], flush=True)


if __name__ == "__main__":
    main()
