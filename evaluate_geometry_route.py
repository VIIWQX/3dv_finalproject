"""Evaluate frozen monocular backends and a normal prior on matched TUM views."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from assets import sha256
from evaluate_tum import (CAMERA, ROS_CAMERA, SIZE, aggregate, read_depth, read_rgb, read_track,
                          select_pairs, source_metrics, tally, target_occluded_in_source)
from moge_depth import DEFAULT_TOKENS, MoGeDepth
from reconstruct import DEFAULT_MODEL, DepthAnything, build_scene, load_metric_scale
from render import render


GEOMETRIES = ("moge_planar", "moge_normal_planar")


def score(sequence, folder, model, baseline_depth, sources, reference):
    camera = CAMERA if "freiburg3" in sequence.name else ROS_CAMERA
    frames = read_track(sequence)
    results = {name: [] for name in ("da2_planar", *GEOMETRIES)}
    elapsed = []
    cached = folder / "cases"
    cached.mkdir(parents=True, exist_ok=True)
    pairs = select_pairs(frames, sources)
    for number, (index, matches) in enumerate(pairs, start=1):
        case_path = cached / f"{index:05d}.json"
        if case_path.is_file():
            item = json.loads(case_path.read_text(encoding="utf-8"))
        else:
            source = frames[index]
            rgb, truth = read_rgb(source.rgb), read_depth(source.depth)
            start = perf_counter()
            guess = model.predict(rgb, camera)
            seconds = perf_counter() - start
            methods = {name: build_scene(rgb, guess.depth, camera, geometry=geometry,
                                         normals=guess.normals, valid=guess.valid)
                       for name, geometry in zip(GEOMETRIES, ("planar", "normal-planar"))}
            item = {"source": source.rgb.name, "seconds": seconds, "valid_fraction": float(guess.valid.mean()),
                    "methods": {name: {"source_depth": source_metrics(truth, guess.depth), "views": []}
                                for name in GEOMETRIES}}
            baseline_case = reference / sequence.name.removeprefix("rgbd_dataset_") / "cases" / case_path.name
            if baseline_case.is_file():
                baseline = json.loads(baseline_case.read_text(encoding="utf-8"))
                expected = [(goal, frames[j].rgb.name) for goal, j in matches]
                observed = [(view["goal_m"], view["target"]) for view in baseline["views"]]
                if baseline["input"] != source.rgb.name or observed != expected:
                    raise ValueError(f"Reference pairs do not match {case_path.name} in {sequence.name}")
                view_fields = ("goal_m", "target", "all", "disoccluded")
                baseline_views = [{key: view[key] for key in view_fields} for view in baseline["views"]]
                item["methods"]["da2_planar"] = {"source_depth": baseline["source_depth"], "views": baseline_views}
            else:
                old_depth = baseline_depth(rgb)
                methods["da2_planar"] = build_scene(rgb, old_depth, camera)
                item["methods"]["da2_planar"] = {"source_depth": source_metrics(truth, old_depth), "views": []}
            for goal, j in matches:
                target = frames[j]
                target_rgb, target_depth = read_rgb(target.rgb), read_depth(target.depth)
                translation = source.camera_to_world.T @ (target.position - source.position)
                rotation = source.camera_to_world.T @ target.camera_to_world
                valid = (target_depth >= .35) & (target_depth <= 6.0)
                hidden = valid & target_occluded_in_source(target_depth, truth, translation, rotation, camera)
                for name, mesh in methods.items():
                    image, depth, layer = render(mesh, camera, SIZE, translation, rotation)
                    item["methods"][name]["views"].append({
                        "goal_m": goal, "target": target.rgb.name,
                        "all": tally(target_depth, target_rgb, depth, image, layer, valid),
                        "disoccluded": tally(target_depth, target_rgb, depth, image, layer, hidden)})
            temporary = case_path.with_suffix(".tmp")
            temporary.write_text(json.dumps(item) + "\n", encoding="utf-8")
            temporary.replace(case_path)
        elapsed.append(item["seconds"])
        for name, case in item["methods"].items():
            results[name].append(case)
        if number % 12 == 0 or number == len(pairs):
            print(f"{sequence.name} {number}/{len(pairs)}", flush=True)
    return {"inference_median_seconds": float(np.median(elapsed[1:] or elapsed)),
            "methods": {name: aggregate(cases) for name, cases in results.items()}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence", nargs="+", type=Path)
    parser.add_argument("--moge", type=Path, default=Path("weights/moge2_vits.onnx"))
    parser.add_argument("--tokens", type=int, default=DEFAULT_TOKENS)
    parser.add_argument("--metric-scale", type=float, default=1.0)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--sources", type=int, default=96)
    parser.add_argument("--reference", type=Path, default=Path("outputs/v2"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.sources < 1 or len({folder.name for folder in args.sequence}) != len(args.sequence):
        parser.error("Expected a positive source count and distinct sequence names")
    args.output.mkdir(parents=True, exist_ok=True)
    config = args.output / "settings.json"
    flow = hashlib.sha256()
    for name in ("evaluate_geometry_route.py", "evaluate_tum.py", "moge_depth.py", "reconstruct.py",
                 "geometry.py", "geometry_v2.py", "render.py"):
        flow.update(Path(__file__).with_name(name).read_bytes())
    settings = {"datasets": [str(folder.resolve()) for folder in args.sequence], "sources": args.sources,
                "moge_sha256": sha256(args.moge), "tokens": args.tokens, "threads": args.threads,
                "metric_scale": args.metric_scale, "reference": str(args.reference.resolve()), "code_sha256": flow.hexdigest()}
    if config.is_file() and json.loads(config.read_text()) != settings:
        parser.error("The output is already in use by a different run")
    config.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    model = MoGeDepth(args.moge, args.threads, args.tokens, args.metric_scale)
    old_model = None

    def baseline_depth(rgb):
        nonlocal old_model
        if old_model is None:
            profile = Path(__file__).with_name("profiles") / "nyu_scale.json"
            old_model = DepthAnything(DEFAULT_MODEL, threads=args.threads,
                                      metric_scale=load_metric_scale(profile, DEFAULT_MODEL))
        return old_model(rgb)

    sequences = {folder.name: score(folder, args.output / folder.name, model, baseline_depth, args.sources, args.reference)
                 for folder in args.sequence}
    payload = {"sources_requested_per_sequence": args.sources, "tokens": args.tokens,
               "moge_metric_scale": args.metric_scale, "sequences": sequences}
    (args.output / "summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    for name, scores in sequences.items():
        print(name, "MoGe inference median seconds", scores["inference_median_seconds"], flush=True)
        for method, row in scores["methods"].items():
            hidden = row["by_displacement"]["0.070"]["disoccluded"]
            print(name, method, row["source_depth"]["abs_rel"], hidden["coverage"],
                  hidden["depth_inlier_fraction"], flush=True)


if __name__ == "__main__":
    main()
