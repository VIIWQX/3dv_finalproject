"""Evaluate single-image meshes at real held-out camera poses in TUM freiburg3."""

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation, Slerp

from geometry import Camera
from reconstruct import (BASELINE, DEFAULT_MODEL, DEFAULT_SHORT_EDGE, GEOMETRY_METHODS, DepthAnything, build_scene,
                         depth_preview, load_metric_scale, write_scene)
from render import cropped, render


CAMERA = Camera(535.4, 539.2, 320.1, 247.6)
ROS_CAMERA = Camera(525.0, 525.0, 319.5, 239.5)
SIZE = (640, 480)
TARGET_BASELINES = (0.035, 0.07, 0.115)
VISIBILITY_BAND_M = 0.08


@dataclass(frozen=True)
class Frame:
    time: float
    rgb: Path
    depth: Path
    position: np.ndarray
    camera_to_world: np.ndarray


def nearest(timestamps, target):
    i = np.searchsorted(timestamps, target).clip(1, len(timestamps) - 1)
    return i - (target - timestamps[i - 1] <= timestamps[i] - target)


def read_track(folder):
    rgb = np.loadtxt(folder / "rgb.txt", dtype=str)
    depth = np.loadtxt(folder / "depth.txt", dtype=str)
    poses = np.loadtxt(folder / "groundtruth.txt")
    trgb, tdepth = rgb[:, 0].astype(float), depth[:, 0].astype(float)
    rgb_order, depth_order = np.argsort(trgb, kind="stable"), np.argsort(tdepth, kind="stable")
    rgb, depth = rgb[rgb_order], depth[depth_order]
    trgb, tdepth = trgb[rgb_order], tdepth[depth_order]
    pose_times, indices = np.unique(poses[:, 0], return_index=True)
    poses = poses[indices]
    id_depth = nearest(tdepth, trgb)
    right = np.searchsorted(pose_times, trgb).clip(1, len(pose_times) - 1)
    good = (np.abs(tdepth[id_depth] - trgb) <= 0.020) & (trgb > pose_times[0]) & (trgb < pose_times[-1])
    good &= (pose_times[right] - pose_times[right - 1]) <= 0.040
    times = trgb[good]
    motion = Slerp(pose_times - pose_times[0], Rotation.from_quat(poses[:, 4:8]))
    rotation = motion(times - pose_times[0]).as_matrix().astype(np.float32)
    positions = np.column_stack([np.interp(times, pose_times, poses[:, axis]) for axis in (1, 2, 3)])
    return [Frame(t, folder / a, folder / b, p.astype(np.float32), r)
            for t, a, b, p, r in zip(times, rgb[good, 1], depth[id_depth[good], 1], positions, rotation)]


def select_pairs(frames, source_count):
    seconds = np.asarray([frame.time for frame in frames])
    positions = np.stack([frame.position for frame in frames])
    rotations = np.stack([frame.camera_to_world for frame in frames])
    eligible = []
    for i, source in enumerate(frames):
        window = np.flatnonzero((np.abs(seconds - source.time) <= 3) & (np.abs(seconds - source.time) >= 0.09))
        offsets = (positions[window] - source.position) @ source.camera_to_world
        distance = np.linalg.norm(offsets, axis=1)
        lateral = np.linalg.norm(offsets[:, :2], axis=1)
        relative = source.camera_to_world.T @ rotations[window]
        trace = np.trace(relative, axis1=1, axis2=2)
        rotation = np.degrees(np.arccos(np.clip((trace - 1) / 2, -1, 1)))
        good = (rotation <= 8) & (lateral >= distance * 0.70)
        matches = []
        for goal in TARGET_BASELINES:
            fits = good & (np.abs(distance - goal) <= goal * 0.24)
            if fits.any():
                scores = np.abs(distance - goal) / goal + rotation * 0.012
                best = np.argmin(np.where(fits, scores, np.inf))
                matches.append((float(goal), int(window[best])))
        if matches:
            eligible.append((i, matches))
    if not eligible:
        raise ValueError("No camera pairs satisfied the distance and rotation limits")
    ids = np.unique(np.rint(np.linspace(0, len(eligible) - 1, min(source_count, len(eligible)))).astype(int))
    return [eligible[i] for i in ids]


def read_depth(path):
    with Image.open(path) as image:
        return np.asarray(image, dtype=np.float32) / 5000


def read_rgb(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def target_occluded_in_source(target_depth, source_depth, translation, rotation, camera=CAMERA):
    y, x = np.indices(target_depth.shape, dtype=np.float32)
    pts = np.stack(((x - camera.cx) * target_depth / camera.fx,
                    (y - camera.cy) * target_depth / camera.fy, target_depth), axis=-1)
    sx, sy, sz = (pts @ rotation.T + translation).transpose(2, 0, 1)
    divisor = np.maximum(sz, 1e-4)
    u = np.rint(camera.fx * sx / divisor + camera.cx).astype(int)
    v = np.rint(camera.fy * sy / divisor + camera.cy).astype(int)
    inside = ((u >= 2) & (u < SIZE[0] - 2) & (v >= 2) & (v < SIZE[1] - 2) & (sz > 0))
    u = np.clip(u, 2, SIZE[0] - 3)
    v = np.clip(v, 2, SIZE[1] - 3)
    taps = np.stack([source_depth[v + dy, u + dx] for dy, dx in ((0, 0), (0, 1), (0, -1), (1, 0), (-1, 0))])
    farthest, nearest_depth = taps.max(axis=0), taps.min(axis=0)
    # Require agreement over a cross to avoid labeling uncertain mixed-depth edge pixels.
    known = inside & (nearest_depth >= 0.35) & (farthest <= 6.0)
    confidence = farthest - nearest_depth < np.maximum(VISIBILITY_BAND_M, nearest_depth * 0.05)
    tolerance = np.maximum(VISIBILITY_BAND_M, farthest * 0.05)
    return known & confidence & (sz > farthest + tolerance)


def tally(gt_depth, gt_rgb, rendered_depth, rendered_rgb, layer, mask):
    mask = cropped(mask)
    gt_depth, gt_rgb, rendered_depth, rendered_rgb, layer = map(
        cropped, (gt_depth, gt_rgb, rendered_depth, rendered_rgb, layer)
    )
    found = mask & (layer > 0)
    gt, pred = gt_depth[found], rendered_depth[found]
    error = np.abs(gt - pred)
    inlier = error <= np.maximum(0.10, gt * 0.10)
    rgb_error = (gt_rgb[found].astype(np.float32) - rendered_rgb[found]) / 255
    rear = layer[found] == 2
    return {"pixels": int(mask.sum()), "covered": int(found.sum()),
            "rear": int(rear.sum()), "rear_depth_inliers": int((rear & inlier).sum()),
            "depth_inliers": int(inlier.sum()),
            "depth_abs_m": float(error.sum(dtype=np.float64)),
            "depth_abs_relative": float((error / gt).sum(dtype=np.float64)),
            "color_squared": float(np.square(rgb_error).sum(dtype=np.float64))}


def source_metrics(gt, prediction):
    gt, prediction = cropped(gt), cropped(prediction)
    valid = (gt >= 0.35) & (gt <= 6.0)
    if not valid.any():
        return {"pixels": 0, "abs_relative_sum": 0.0, "squared_error_sum": 0.0, "delta1_inliers": 0}
    gt, prediction = gt[valid], prediction[valid]
    error = prediction - gt
    ratio = np.maximum(prediction / gt, gt / prediction)
    return {"pixels": int(valid.sum()), "abs_relative_sum": float((np.abs(error) / gt).sum(dtype=np.float64)),
            "squared_error_sum": float(np.square(error).sum(dtype=np.float64)), "delta1_inliers": int((ratio < 1.25).sum())}


def write_heldout(output, true_rgb, true_depth, predicted_rgb, predicted_depth, layers, disoccluded):
    Image.fromarray(cropped(true_rgb)).save(output / "heldout_real.jpg", quality=95)
    Image.fromarray(cropped(predicted_rgb)).save(output / "heldout_render.jpg", quality=95)
    limits = np.percentile(true_depth[(true_depth > 0.35) & (true_depth < 6)], [2, 98])
    Image.fromarray(cropped(depth_preview(true_depth, limits))).save(output / "heldout_true_depth.png")
    Image.fromarray(cropped(depth_preview(predicted_depth, limits))).save(output / "heldout_render_depth.png")
    mask = np.zeros((*layers.shape, 3), dtype=np.uint8)
    mask[disoccluded] = (234, 175, 73)
    mask[disoccluded & (layers == 1)] = (101, 140, 191)
    mask[disoccluded & (layers == 2)] = (116, 197, 171)
    Image.fromarray(cropped(mask)).save(output / "heldout_disocclusion.png")


def aggregate(records):
    summary = {"sources": len(records), "views": sum(len(case["views"]) for case in records), "by_displacement": {}}
    depth_keys = ("pixels", "abs_relative_sum", "squared_error_sum", "delta1_inliers")
    source = {key: sum(record["source_depth"][key] for record in records) for key in depth_keys}
    if source["pixels"]:
        summary["source_depth"] = {"pixels": source["pixels"], "abs_rel": source["abs_relative_sum"] / source["pixels"],
                                   "rmse_m": (source["squared_error_sum"] / source["pixels"]) ** 0.5,
                                   "delta1": source["delta1_inliers"] / source["pixels"]}
    for goal in TARGET_BASELINES:
        views = [view for case in records for view in case["views"] if view["goal_m"] == goal]
        scores = {"views": len(views)}
        for kind in ("all", "disoccluded"):
            counts = {key: sum(v[kind][key] for v in views)
                      for key in ("pixels", "covered", "rear", "depth_inliers", "depth_abs_m", "depth_abs_relative", "color_squared")}
            rear_inliers = sum(v[kind].get("rear_depth_inliers", 0) for v in views)
            total, covered = counts["pixels"], counts["covered"]
            mse = counts["color_squared"] / (covered * 3) if covered else None
            scores[kind] = {"pixels": total, "coverage": covered / total if total else None,
                            "rear_fraction": counts["rear"] / total if total else None,
                            "rear_depth_inlier_fraction": rear_inliers / counts["rear"] if counts["rear"] else None,
                            "depth_inlier_fraction": counts["depth_inliers"] / total if total else None,
                            "mae_m_on_covered": counts["depth_abs_m"] / covered if covered else None,
                            "abs_rel_on_covered": counts["depth_abs_relative"] / covered if covered else None,
                            "psnr_db_on_covered": float(-10 * np.log10(mse)) if mse else None}
        summary["by_displacement"][f"{goal:.3f}"] = scores
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Extracted TUM RGB-D sequence")
    parser.add_argument("--camera", type=Path, help="JSON override for TUM's default intrinsics")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--calibration", type=Path, help="Scale profile fitted outside the TUM evaluation sequence")
    parser.add_argument("--sources", type=int, default=96)
    parser.add_argument("--demos", type=int, default=6)
    parser.add_argument("--geometry", choices=GEOMETRY_METHODS, default="planar")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--short-edge", type=int, default=DEFAULT_SHORT_EDGE)
    args = parser.parse_args(argv)
    if args.sources < 1 or args.demos < 0:
        parser.error("Expected at least one source and zero or more demos")
    if not 1 <= args.threads <= 32:
        parser.error("--threads must be in [1, 32]")

    scale = load_metric_scale(args.calibration, args.model, args.short_edge)
    camera = CAMERA if "freiburg3" in args.dataset.name else ROS_CAMERA
    if args.camera:
        camera = Camera(**json.loads(args.camera.read_text()))
    args.output.mkdir(parents=True, exist_ok=True)
    config_path = args.output / "settings.json"
    code = hashlib.sha256()
    for filename in ("evaluate_tum.py", "reconstruct.py", "geometry.py", "geometry_v2.py", "render.py"):
        code.update(Path(__file__).with_name(filename).read_bytes())
    config = {"dataset": str(args.dataset.resolve()), "model": str(args.model.resolve()),
              "sources": args.sources, "demos": args.demos, "short_edge": args.short_edge,
              "metric_scale": scale, "camera": vars(camera), "geometry": args.geometry,
              "threads": args.threads, "code_sha256": code.hexdigest()}
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        parser.error("The output belongs to a run with different inputs or code. Choose a different output directory.")
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    records_dir = args.output / "cases"
    records_dir.mkdir(exist_ok=True)
    frames = read_track(args.dataset)
    pairs = select_pairs(frames, args.sources)
    demo_ids = set(np.rint(np.linspace(0, len(pairs) - 1, min(len(pairs), args.demos))).astype(int))
    model = DepthAnything(args.model, threads=args.threads, short_edge=args.short_edge, metric_scale=scale)
    records = []
    for number, (i, matches) in enumerate(pairs):
        checkpoint = records_dir / f"{i:05d}.json"
        if checkpoint.exists():
            previous = json.loads(checkpoint.read_text())
            if previous["input"] == frames[i].rgb.name and previous["demo"] == (number in demo_ids):
                records.append(previous)
                continue
        source = frames[i]
        start = perf_counter()
        rgb = read_rgb(source.rgb)
        depth = model(rgb)
        inference_seconds = perf_counter() - start
        mesh = build_scene(rgb, depth, camera, geometry=args.geometry)
        gt_source = read_depth(source.depth)
        demo = args.output / "demos" / f"{i:05d}" if number in demo_ids else None
        if demo:
            write_scene(demo, rgb, depth, camera, mesh, BASELINE, video=True)
        record = {"source_index": i, "input": source.rgb.name, "demo": demo is not None,
                  "inference_seconds": inference_seconds, "source_depth": source_metrics(gt_source, depth),
                  "faces": [len(layer.faces) for layer in mesh], "views": []}
        demo_target = min(matches, key=lambda match: abs(match[0] - 0.07))[1]
        for goal, j in matches:
            target = frames[j]
            translation = source.camera_to_world.T @ (target.position - source.position)
            rotation = source.camera_to_world.T @ target.camera_to_world
            reconstructed, rendered_depth, layer = render(mesh, camera, SIZE, translation, rotation)
            gt_depth = read_depth(target.depth)
            gt_rgb = read_rgb(target.rgb)
            valid = (gt_depth >= 0.35) & (gt_depth <= 6.0)
            disoccluded = valid & target_occluded_in_source(gt_depth, gt_source, translation, rotation, camera)
            record["views"].append({"target_index": j, "target": target.rgb.name, "goal_m": goal,
                                    "displacement_m": float(np.linalg.norm(translation)),
                                    "rotation_deg": float(np.degrees(Rotation.from_matrix(rotation).magnitude())),
                                    "all": tally(gt_depth, gt_rgb, rendered_depth, reconstructed, layer, valid),
                                    "disoccluded": tally(gt_depth, gt_rgb, rendered_depth, reconstructed, layer, disoccluded)})
            if demo and j == demo_target:
                write_heldout(demo, gt_rgb, gt_depth, reconstructed, rendered_depth, layer, disoccluded)
        temporary = checkpoint.with_suffix(".tmp")
        temporary.write_text(json.dumps(record, indent=2) + "\n")
        temporary.replace(checkpoint)
        records.append(record)
        print(f"{number + 1:4d}/{len(pairs)} source {source.rgb.name} | {len(matches)} views | "
              f"inference {inference_seconds:.2f} s | hidden triangles {len(mesh[1].faces):,}", flush=True)
    summary = aggregate(records)
    summary["dataset"] = args.dataset.name
    summary["aligned_frames"] = len(frames)
    summary["model"] = args.model.name
    summary["metric_scale"] = scale
    summary["geometry"] = args.geometry
    summary["cpu_inference_threads"] = args.threads
    summary["camera"] = vars(camera)
    summary["model_input_shape"] = model.input.shape
    summary["requested_model_short_edge"] = args.short_edge
    summary["median_cpu_inference_seconds"] = float(np.median([r["inference_seconds"] for r in records]))
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
