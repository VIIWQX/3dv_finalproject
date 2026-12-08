"""Check a produced GLB, its depth map, and optional local playback assets."""

import argparse
import json
from pathlib import Path
import subprocess

from imageio_ffmpeg import count_frames_and_secs, get_ffmpeg_exe
import numpy as np
from PIL import Image
import trimesh


def verify(folder, expect_video=False, expect_viewer=False):
    with Image.open(folder / "input.jpg") as photo:
        width, height = photo.size
        photo.verify()
    depth = np.load(folder / "depth_m.npy", mmap_mode="r", allow_pickle=False)
    if depth.shape != (height, width) or not np.isfinite(depth).all() or (depth <= 0).any():
        raise ValueError(f"Invalid source depth in {folder}")
    scene = trimesh.load_scene(folder / "scene.glb", process=False)
    if "Visible surfaces" not in scene.geometry or not scene.has_camera:
        raise ValueError(f"Missing visible mesh or camera in {folder}")
    meshes = {}
    for name, mesh in scene.geometry.items():
        if len(mesh.faces) == 0 or not np.isfinite(mesh.vertices).all():
            raise ValueError(f"Empty or non-finite mesh {name}")
        if np.any((mesh.faces < 0) | (mesh.faces >= len(mesh.vertices))) or np.any(mesh.area_faces <= 0):
            raise ValueError(f"Invalid triangle indices or degenerate faces in {name}")
        texture = mesh.visual.material.baseColorTexture
        if texture is None:
            raise ValueError(f"Missing embedded texture for {name}")
        meshes[name] = {"vertices": len(mesh.vertices), "faces": len(mesh.faces), "texture_size": list(texture.size)}
    video = folder / "walkthrough.mp4"
    frames = None
    if video.is_file():
        subprocess.run([get_ffmpeg_exe(), "-v", "error", "-i", str(video), "-f", "null", "-"], check=True)
        frames, _ = count_frames_and_secs(str(video))
        if frames != 96:
            raise ValueError(f"Expected the supplied 96-frame walkthrough, got {frames} in {folder}")
    elif expect_video:
        raise ValueError(f"Missing walkthrough in {folder}")
    viewer = folder / "viewer.html"
    if expect_viewer:
        if not viewer.is_file() or viewer.stat().st_size < (folder / "scene.glb").stat().st_size:
            raise ValueError(f"Missing self-contained viewer in {folder}")
    return {"folder": str(folder), "image_size": [width, height], "meshes": meshes, "decoded_video_frames": frames,
            "viewer_present": viewer.is_file()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene_directory", nargs="+", type=Path)
    parser.add_argument("--expect-video", action="store_true")
    parser.add_argument("--expect-viewer", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    results = [verify(folder, args.expect_video, args.expect_viewer) for folder in args.scene_directory]
    report = json.dumps({"status": "passed", "scenes": results}, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")
    print(report, end="", flush=True)


if __name__ == "__main__":
    main()
