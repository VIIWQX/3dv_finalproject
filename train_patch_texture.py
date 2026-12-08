"""Train patch color residuals against captured TUM RGB, keeping geometry fixed."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

from assets import LAMA, MOGE2, ROOT
from complete_background import LaMa, supported_depth, texture_mask
from evaluate_tum import CAMERA, ROS_CAMERA, SIZE, read_rgb, read_track, select_pairs
from moge_depth import MoGeDepth
from reconstruct import build_scene
from render import cropped, render
from texture_prior import CHECKPOINT, color_metrics, texture_features, train


def collect(sequence, depth_model, inpaint, count, root, split):
    frames = read_track(sequence)
    camera = CAMERA if "freiburg3" in sequence.name else ROS_CAMERA
    size = (384, 288)
    small = camera.resized(size[0] / SIZE[0], size[1] / SIZE[1])
    cutoff = frames[0].time + .72 * (frames[-1].time - frames[0].time)
    choices = [(index, j) for index, matches in select_pairs(frames, len(frames)) for goal, j in matches
               if goal == .07 and (not split or (frames[index].time < cutoff) == (frames[j].time < cutoff))]
    if not choices:
        raise ValueError(f"No eligible near-7 cm camera pairs in {sequence.name}")
    selected = np.unique(np.rint(np.linspace(0, len(choices) - 1, min(count, len(choices)))).astype(int))
    root.mkdir(parents=True, exist_ok=True)
    partitions = [[], []] if split else [[]]
    for number, selected_index in enumerate(selected, 1):
        index, j = choices[selected_index]
        source, target = frames[index], frames[j]
        part = int(split and source.time >= cutoff)
        saved = root / f"{index:05d}.npz"
        if saved.is_file():
            with np.load(saved, allow_pickle=False) as item:
                partitions[part].append((item["features"], item["colors"]))
            continue
        rgb = read_rgb(source.rgb)
        estimate = depth_model.predict(rgb, camera)
        original = build_scene(rgb, estimate.depth, camera, geometry="normal-planar",
                               normals=estimate.normals, valid=estimate.valid)
        _, source_depth, labels = render(original, small, size)
        source_distance = distance_transform_edt(labels == 0)
        translation = source.camera_to_world.T @ (target.position - source.position)
        rotation = source.camera_to_world.T @ target.camera_to_world
        observed, depth, labels = render(original, small, size, translation, rotation)
        holes, candidate = supported_depth(depth, labels, source_depth, source_distance, small, translation, rotation)
        selected_region = np.zeros_like(holes)
        cropped(selected_region)[:] = True
        selected_region &= holes & np.isfinite(candidate)
        if not selected_region.any():
            continue
        missing = texture_mask(labels, depth, candidate)
        painted = inpaint(observed, missing)
        y, x, features = texture_features(observed, painted, missing, selected_region)
        if not len(x):
            continue
        truth = np.asarray(Image.fromarray(read_rgb(target.rgb)).resize(size, Image.Resampling.LANCZOS))
        indices = np.random.default_rng(1109 + index).choice(len(x), min(len(x), 1600), replace=False)
        features = features[indices]
        colors = truth[y[indices], x[indices]].astype(np.float32) / 255
        staged = saved.with_suffix(".part")
        with staged.open("wb") as stream:
            np.savez(stream, features=features, colors=colors)
        staged.replace(saved)
        partitions[part].append((features, colors))
        print(f"{sequence.name} {number}/{len(selected)} collected RGB hole labels", flush=True)
    if any(not data for data in partitions):
        raise ValueError(f"No color labels in one split of {sequence.name}")
    return [tuple(np.concatenate(column) for column in zip(*data)) for data in partitions], [len(p) for p in partitions]


def compare(dataset, model):
    x, y = dataset
    return {"lama": color_metrics(y, x[:, :3]), "trained_texture": color_metrics(y, model.predict(x))}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence", type=Path)
    parser.add_argument("--test", type=Path, nargs="*", default=[])
    parser.add_argument("--sources", type=int, default=28)
    parser.add_argument("--test-sources", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if min(args.sources, args.test_sources, args.epochs) < 1:
        parser.error("Source counts and epoch count must be positive")
    sequences = (args.sequence, *args.test)
    if len({sequence.name for sequence in sequences}) != len(sequences):
        parser.error("Use distinct training and independent test sequences")
    args.output.mkdir(parents=True, exist_ok=True)
    config = {"datasets": [str(p.resolve()) for p in sequences], "sources": args.sources, "test_sources": args.test_sources,
              "moge_sha256": MOGE2.sha256, "lama_sha256": LAMA.sha256}
    settings = args.output / "settings.json"
    if settings.is_file() and json.loads(settings.read_text()) != config:
        parser.error("Choose a new output directory for different data")
    settings.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    depth, inpaint = MoGeDepth(ROOT / MOGE2.path, threads=args.threads), LaMa(ROOT / LAMA.path, threads=args.threads)
    (training, validation), counts = collect(args.sequence, depth, inpaint, args.sources, args.output / "development", True)
    model, epoch, trace = train(*training, validation=validation, epochs=args.epochs)
    model.save(args.checkpoint)
    result = {"development_sequence": args.sequence.name, "training_source_count": counts[0],
              "validation_source_count": counts[1], "training_pixels": len(training[0]), "best_epoch": epoch,
              "parameter_count": int(sum(w.size for w in model.weights)), "validation": compare(validation, model),
              "training_curve": trace, "test": {}}
    for sequence in args.test:
        [data], [count] = collect(sequence, depth, inpaint, args.test_sources, args.output / sequence.name, False)
        result["test"][sequence.name] = {"sources": count, **compare(data, model)}
    (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "training_curve"}, indent=2))


if __name__ == "__main__":
    main()
