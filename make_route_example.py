"""Export a MoGe-2 single-image scene and its matched TUM target view."""

import argparse
import json
from pathlib import Path

import numpy as np

from assets import LAMA, MOGE2, ROOT, verified
from evaluate_tum import (CAMERA, ROS_CAMERA, SIZE, read_depth, read_rgb, read_track, select_pairs,
                          tally, target_occluded_in_source, write_heldout)
from make_viewer import write_viewer
from moge_depth import DEFAULT_TOKENS, MoGeDepth
from reconstruct import BASELINE, build_scene, write_scene
from render import render


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-index", type=int, help="Index in the aligned TUM frame list")
    parser.add_argument("--complete-background", action="store_true", help="Bake inpainted background patches")
    parser.add_argument("--texture-prior", nargs="?", const="")
    args = parser.parse_args(argv)
    if args.texture_prior is not None and not args.complete_background:
        parser.error("--texture-prior requires --complete-background")
    camera = CAMERA if "freiburg3" in args.sequence.name else ROS_CAMERA
    track = read_track(args.sequence)
    pairs = [(i, j) for i, items in select_pairs(track, len(track)) for goal, j in items if goal == .07
             and (args.source_index is None or i == args.source_index)]
    if not pairs:
        parser.error("No 7 cm target pair for the selected source")
    source, target = (track[index] for index in pairs[0])
    rgb = read_rgb(source.rgb)
    prediction = MoGeDepth(ROOT / MOGE2.path, tokens=DEFAULT_TOKENS).predict(rgb, camera)
    mesh = build_scene(rgb, prediction.depth, camera, geometry="normal-planar",
                       normals=prediction.normals, valid=prediction.valid)
    if args.complete_background:
        from complete_background import LaMa, complete_scene

        if not verified(ROOT / LAMA.path, LAMA):
            parser.error("Missing or unverified LaMa model. Run project.py assets lama.")
        prior = None
        if args.texture_prior is not None:
            from texture_prior import CHECKPOINT, TexturePrior

            prior = TexturePrior.load(Path(args.texture_prior) if args.texture_prior else CHECKPOINT)
        mesh = complete_scene(mesh, camera, SIZE, .10, LaMa(ROOT / LAMA.path), texture_prior=prior)
    write_scene(args.output, rgb, prediction.depth, camera, mesh, BASELINE, video=True)
    write_viewer(args.output / "scene.glb", args.output / "viewer.html")

    target_rgb, target_depth = read_rgb(target.rgb), read_depth(target.depth)
    translation = source.camera_to_world.T @ (target.position - source.position)
    rotation = source.camera_to_world.T @ target.camera_to_world
    output_rgb, output_depth, labels = render(mesh, camera, SIZE, translation, rotation)
    valid = (target_depth >= .35) & (target_depth <= 6.0)
    hidden = valid & target_occluded_in_source(target_depth, read_depth(source.depth), translation, rotation, camera)
    write_heldout(args.output, target_rgb, target_depth, output_rgb, output_depth, labels, hidden)
    record = {"dataset": args.sequence.name, "source": source.rgb.name, "target": target.rgb.name,
              "translation_m": float(np.linalg.norm(translation)), "moge_tokens": DEFAULT_TOKENS,
              "disoccluded_counts": tally(target_depth, target_rgb, output_depth, output_rgb, labels, hidden)}
    if args.complete_background:
        record["inpainted_patch_count"] = len(mesh) - 2
    (args.output / "heldout.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
