"""Run the pinned official SceneGen pipeline in its CUDA environment."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

from PIL import Image


UPSTREAM_COMMIT = "605d1a0b51d2dab950c8131d584d875862c8a17f"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    repo, input_path, output = (path.resolve() for path in (args.repo, args.input, args.output))
    commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if commit != UPSTREAM_COMMIT:
        parser.error(f"SceneGen checkout must be {UPSTREAM_COMMIT}, found {commit}")

    import torch

    if not torch.cuda.is_available():
        parser.error("The official SceneGen pipeline requires a CUDA GPU")
    sys.path.insert(0, str(repo))
    os.chdir(repo)
    os.environ.setdefault("ATTN_BACKEND", "xformers")
    os.environ.setdefault("SPCONV_ALGO", "native")
    from scenegen.pipelines import SceneGenImageToScenePipeline

    payload = input_path.read_bytes()
    prepared = json.loads(payload)
    objects = prepared["objects"]
    source_dir = input_path.parent / prepared["inputs"]
    order = sorted(range(len(objects)), key=lambda i: -objects[i]["pixels"])
    restore = sorted(range(len(objects)), key=order.__getitem__)

    def load(name, mode, digest):
        path = source_dir / name
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Prepared image was modified: {path}")
        with Image.open(path) as image:
            return image.convert(mode)

    scene_image = load("scene.jpg", "RGB", prepared["scene_sha256"])
    images = [load(objects[i]["rgba"], "RGBA", objects[i]["rgba_sha256"]) for i in order]
    masks = [load(objects[i]["mask"], "RGB", objects[i]["mask_sha256"]) for i in order]
    print(f"SceneGen on {torch.cuda.get_device_name()}: {prepared['scene_id']}, {len(objects)} objects", flush=True)
    pipeline = SceneGenImageToScenePipeline.from_pretrained("checkpoints/scenegen")
    pipeline.cuda()
    sampler = {"steps": 25, "cfg_strength": 5.0, "cfg_interval": [0.5, 1.0], "rescale_t": 3.0}
    results = pipeline.run_scene(
        image=images,
        mask_image=masks,
        scene_image=scene_image,
        seed=args.seed,
        sparse_structure_sampler_params=sampler.copy(),
        slat_sampler_params=sampler.copy(),
        resorted_indices=restore,
    )
    scene = results["scene"]
    if len(results["assets"]) != len(objects) or len(scene.graph.nodes_geometry) != len(objects):
        raise ValueError("SceneGen returned an unexpected number of object instances")
    nodes = {id(scene.geometry[scene.graph[node][1]]): node for node in scene.graph.nodes_geometry}
    labels = {entry["label"]: nodes[id(asset)] for entry, asset in zip(objects, results["assets"])}
    output.mkdir(parents=True, exist_ok=True)
    scene.export(str(output / "foreground.glb"))
    import trimesh
    exported = trimesh.load(str(output / "foreground.glb"), force="scene", process=False)
    if set(labels.values()) != set(exported.graph.nodes_geometry):
        raise ValueError("Object node names changed during export")
    (output / "generation.json").write_text(json.dumps({
        "generator": "SceneGen", "upstream_commit": commit, "seed": args.seed,
        "input_sha256": sha256(payload).hexdigest(), "glb": "foreground.glb", "nodes": labels,
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(output / "generation.json", flush=True)


if __name__ == "__main__":
    main()
