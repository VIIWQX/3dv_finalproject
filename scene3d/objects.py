"""Combine SceneGen foreground objects with the metric single-image reconstruction."""

import argparse
from hashlib import sha256
from itertools import permutations, product
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys

import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import binary_erosion
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import trimesh

from .geometry import Camera
from .rendering import rasterize, write_viewer


UPSTREAM_COMMIT = "605d1a0b51d2dab950c8131d584d875862c8a17f"
CV_TO_GLTF = np.diag([1., -1., -1., 1.])


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_mask(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("L")) > 127


def file_digest(path):
    return sha256(path.read_bytes()).hexdigest()


def prepare(image_path, mask_dir, output, scene_id):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", scene_id):
        raise ValueError("Scene ID may contain letters, digits, underscores, and dashes")
    mask_paths = sorted(mask_dir.glob("*.png"))
    if not mask_paths:
        raise ValueError("Supply one full-resolution white-on-black PNG per object")
    labels = [path.stem for path in mask_paths]
    if len(labels) < 2:
        raise ValueError("Use at least two object masks to constrain the scene-wide alignment")
    with Image.open(image_path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
    photo = np.asarray(image)
    masks = []
    for path in mask_paths:
        mask = read_mask(path)
        if mask.shape != photo.shape[:2]:
            raise ValueError(f"Mask size differs from the photo: {path}")
        y, x = np.where(mask)
        if len(x) < 64 or min(np.ptp(x), np.ptp(y)) < 3 or mask.all():
            raise ValueError(f"Mask must select a visible, nontrivial object: {path}")
        masks.append(mask)
    if np.any(np.sum(masks, axis=0) > 1):
        raise ValueError("Masks should represent visible instances and must not overlap")

    output.mkdir(parents=True, exist_ok=True)
    scene_dir = output / "masked_images_test" / scene_id
    scene_dir.mkdir(parents=True, exist_ok=False)
    image.save(scene_dir / "scene.jpg", quality=97, subsampling=0)
    overlay = photo.copy()
    entries = []
    colors = [(79, 218, 240), (248, 169, 76), (202, 119, 255), (126, 231, 134)]
    for index, (label, mask) in enumerate(zip(labels, masks)):
        crop_file = f"{index:04d}.png"
        mask_file = f"{index:04d}_mask.png"
        alpha = mask.astype(np.uint8) * 255
        Image.fromarray(np.dstack((photo, alpha))).save(scene_dir / crop_file)
        Image.fromarray(alpha).save(scene_dir / mask_file)
        color = np.asarray(colors[index % len(colors)])
        overlay[mask] = np.round(0.5 * photo[mask] + 0.5 * color).astype(np.uint8)
        entries.append({"label": label, "rgba": crop_file, "mask": mask_file, "pixels": int(mask.sum()),
                        "rgba_sha256": file_digest(scene_dir / crop_file),
                        "mask_sha256": file_digest(scene_dir / mask_file)})
    preview = output / f"{scene_id}_masks.jpg"
    Image.fromarray(overlay).save(preview, quality=94)
    manifest = output / f"{scene_id}_input.json"
    write_json(manifest, {"scene_id": scene_id, "size": list(image.size), "inputs": str(scene_dir.relative_to(output)),
                          "scene_sha256": file_digest(scene_dir / "scene.jpg"),
                          "preview": preview.name, "objects": entries})
    return manifest


def project(points, camera):
    z = points[:, 2]
    positive_z = np.maximum(z, 0.031)
    return np.column_stack((camera.fx * points[:, 0] / positive_z + camera.cx,
                            camera.fy * points[:, 1] / positive_z + camera.cy, z))


def render_projection(vertices, faces, camera, shape, visual=None):
    # Reuse the production perspective-correct rasterizer. A dummy texture also
    # lets it return silhouettes and depth for assets that only have vertex colors.
    image = None
    if visual is not None and visual.kind == "texture":
        image = getattr(visual.material, "baseColorTexture", None)
    if image is None:
        uv = np.zeros((len(vertices), 2), np.float32)
        texture = np.zeros((1, 1, 3), np.uint8)
    else:
        uv = visual.uv.copy()
        uv[:, 1] = 1 - uv[:, 1]
        uv = (uv * image.size - 0.5).astype(np.float32)
        texture = np.asarray(image.convert("RGB"))
    depth = np.full(shape, np.inf, dtype=np.float32)
    rgb = np.zeros((*shape, 3), np.uint8)
    rasterize(project(vertices, camera).astype(np.float32), faces, uv, texture,
              rgb, depth, np.zeros(shape, np.uint8), 1)
    return rgb, depth


def match_texture(material, projected_rgb, source_rgb, agreement):
    texture = getattr(material, "baseColorTexture", None)
    if texture is None:
        return None
    core = binary_erosion(agreement, iterations=2)
    projected = projected_rgb[core].astype(np.float64)
    source = source_rgb[core].astype(np.float64)
    # Estimate a single bounded RGB gain from nonsaturated correspondences.
    usable = ((projected > 16) & (projected < 240) & (source > 8) & (source < 248)).all(axis=1)
    if usable.sum() < 64:
        return None
    gain = np.clip(np.median(source[usable] / projected[usable], axis=0), 0.60, 1.50)
    adjusted = np.array(texture.convert("RGBA"))
    adjusted[:, :, :3] = np.clip(np.rint(adjusted[:, :, :3] * gain), 0, 255).astype(np.uint8)
    material.baseColorTexture = Image.fromarray(adjusted)
    return gain.tolist()


def mask_anchor(mask, depth):
    y, x = np.where(mask)
    left, right = np.quantile(x, [0.01, 0.99])
    top, bottom = np.quantile(y, [0.01, 0.99])
    core = binary_erosion(mask, iterations=2)
    valid_depth = depth[core & np.isfinite(depth) & (depth > 0.03)]
    if len(valid_depth) < 32:
        raise ValueError("Each object needs at least 32 valid interior depth samples")
    return np.array([left, top, right, bottom, np.quantile(valid_depth, 0.35)])


def transform_matrix(parameters):
    transform = np.eye(4)
    transform[:3, :3] = np.exp(parameters[3]) * Rotation.from_rotvec(parameters[:3]).as_matrix()
    transform[:3, 3] = parameters[4:]
    return transform


def fit_scene(samples, anchors, camera):
    # One positive scale and rigid transform for the whole foreground. The network's
    # relative object positions and rotations are preserved.
    spans = np.maximum(anchors[:, 2:4] - anchors[:, :2], 8)
    depths = anchors[:, 4]
    centers = (anchors[:, :2] + anchors[:, 2:4]) / 2
    targets = np.column_stack(((centers[:, 0] - camera.cx) * depths / camera.fx,
                               (centers[:, 1] - camera.cy) * depths / camera.fy, depths))
    metric_spans = spans * depths[:, None] / [camera.fx, camera.fy]

    def residual(parameters):
        transform = transform_matrix(parameters)
        result = []
        for points, anchor, span in zip(samples, anchors, spans):
            projected = project(trimesh.transform_points(points, transform), camera)
            low, high = np.quantile(projected[:, :2], [0.035, 0.965], axis=0)
            silhouette = np.r_[low - anchor[:2], high - anchor[2:4]] / np.tile(span, 2)
            front_depth = np.quantile(projected[:, 2], 0.12)
            distance = (front_depth - anchor[4]) / max(0.08, anchor[4] * 0.12)
            behind_camera = max(0., 0.08 - projected[:, 2].min()) / 0.08
            result.extend([*silhouette, distance, behind_camera])
        return result

    starting_points = []
    for axes, signs in product(permutations(range(3)), product([-1, 1], repeat=3)):
        rotation = np.eye(3)[list(axes)] * np.array(signs)[:, None]
        if np.linalg.det(rotation) < 0:
            continue
        oriented = [points @ rotation.T for points in samples]
        # Scaling by an almost edge-on extent can destabilize the initial translation.
        local_spans = np.maximum([np.ptp(points[:, :2], axis=0) for points in oriented], 0.06)
        scale = np.clip(np.median(metric_spans / local_spans), 0.02, 25.)
        landmarks = np.array([[*np.median(points[:, :2], axis=0), np.quantile(points[:, 2], 0.12)]
                              for points in oriented])
        offset = np.median(targets - landmarks * scale, axis=0)
        seed = np.r_[Rotation.from_matrix(rotation).as_rotvec(), np.log(scale), offset]
        starting_points.append((np.linalg.norm(residual(seed)), seed))
    fits = [least_squares(residual, seed, loss="soft_l1", f_scale=0.3, max_nfev=65,
                         bounds=([-np.inf] * 3 + [np.log(0.003)] + [-np.inf] * 3,
                                 [np.inf] * 3 + [np.log(100.)] + [np.inf] * 3))
            for _, seed in sorted(starting_points, key=lambda entry: entry[0])[:6]]
    fit = min(fits, key=lambda value: value.cost)
    return transform_matrix(fit.x), fit.cost


def glb_camera(path):
    with path.open("rb") as stream:
        header = stream.read(20)
        if len(header) != 20:
            raise ValueError("Truncated GLB header")
        magic, version, _, size, kind = struct.unpack("<4sIII4s", header)
        if (magic, version, kind) != (b"glTF", 2, b"JSON"):
            raise ValueError("Expected a glTF 2.0 binary reconstruction")
        tree = json.loads(stream.read(size))
    cameras = tree.get("cameras", [])
    if len(cameras) != 1 or cameras[0].get("name") != "Input camera" or "extras" not in cameras[0]:
        raise ValueError("Rebuild the base GLB with the project's calibrated input camera")
    return cameras[0]


def cut_faces(mesh, world, camera, replace):
    points = trimesh.transform_points(mesh.vertices, CV_TO_GLTF @ world)
    triangles = points[mesh.faces]
    height, width = replace.shape
    # Keep triangles on the mask/depth boundary; cut only when the generated
    # surface covers every corner and the center with sufficiently close depth.
    points_to_test = np.concatenate((triangles, triangles.mean(axis=1, keepdims=True)), axis=1)
    pixels = project(points_to_test.reshape(-1, 3), camera).reshape(-1, 4, 3)
    x = np.rint(pixels[:, :, 0]).astype(int)
    y = np.rint(pixels[:, :, 1]).astype(int)
    inside = (pixels[:, :, 2] > 0.03) & (x >= 0) & (y >= 0) & (x < width) & (y < height)
    remove = (inside & replace[np.clip(y, 0, height - 1), np.clip(x, 0, width - 1)]).all(axis=1)
    mesh.update_faces(~remove)
    mesh.remove_unreferenced_vertices()
    return int(remove.sum())


def merge(input_path, generation_path, base_path, depth_path, output, viewer=False):
    prepared = read_json(input_path)
    generated = read_json(generation_path)
    if generated["input_sha256"] != file_digest(input_path):
        raise ValueError("Generated objects do not refer to this input manifest")
    nodes = generated["nodes"]
    if list(nodes) != [entry["label"] for entry in prepared["objects"]] or len(set(nodes.values())) != len(nodes):
        raise ValueError("Generated GLB must identify one distinct node per mask in the prepared order")
    foreground = trimesh.load_scene(generation_path.parent / generated["glb"], process=False)
    rgb_camera = glb_camera(base_path)
    lens = rgb_camera["extras"]
    camera = Camera(*(lens[key] for key in ("fx", "fy", "cx", "cy")))
    depth = np.load(depth_path, allow_pickle=False)
    if list(depth.shape[::-1]) != prepared["size"] or lens["resolution"] != prepared["size"]:
        raise ValueError("Photo, depth map and reconstruction camera must share the same resolution")
    mask_dir = input_path.parent / prepared["inputs"]
    photo_path = mask_dir / "scene.jpg"
    if file_digest(photo_path) != prepared["scene_sha256"]:
        raise ValueError(f"Prepared photo was modified: {photo_path}")
    with Image.open(photo_path) as image:
        source_rgb = np.asarray(image.convert("RGB"))
    if source_rgb.shape[:2] != depth.shape:
        raise ValueError("Prepared photo shape differs from the depth shape")
    masks = []
    for entry in prepared["objects"]:
        path = mask_dir / entry["mask"]
        if file_digest(path) != entry["mask_sha256"]:
            raise ValueError(f"Prepared mask was modified: {path}")
        masks.append(read_mask(path))
    if any(mask.shape != depth.shape for mask in masks):
        raise ValueError("Prepared mask shape differs from the depth shape")
    objects = []
    samples = []
    for node in nodes.values():
        transform, geometry = foreground.graph[node]
        mesh = foreground.geometry[geometry].copy()
        mesh.apply_transform(transform)
        if len(mesh.faces) < 4 or not np.isfinite(mesh.vertices).all():
            raise ValueError(f"Invalid generated mesh for node {node!r}")
        objects.append(mesh)
        # Interior samples make the fit less sensitive to isolated vertices and uneven tessellation.
        points, _ = trimesh.sample.sample_surface(mesh, 1800, seed=2463)
        samples.append(points)
    anchors = np.stack([mask_anchor(mask, depth) for mask in masks])
    transform, cost = fit_scene(samples, anchors, camera)

    base = trimesh.load_scene(base_path, process=False)
    unlit_materials = {geometry.visual.material.name for geometry in base.geometry.values()}
    visible, name = base.graph["Visible surfaces"]
    replace = np.zeros(depth.shape, dtype=bool)
    scores = {}
    for label, mesh, mask, anchor in zip(nodes, objects, masks, anchors):
        points = trimesh.transform_points(mesh.vertices, transform)
        projected_rgb, rendered_depth = render_projection(points, mesh.faces, camera, depth.shape, mesh.visual)
        silhouette = np.isfinite(rendered_depth)
        overlap = silhouette & mask
        iou = float(overlap.sum() / (silhouette | mask).sum())
        valid = overlap & np.isfinite(depth) & (depth > 0.03)
        tolerance = max(0.06, float(anchor[4]) * 0.08)
        agreement = np.zeros(depth.shape, dtype=bool)
        agreement[valid] = np.abs(rendered_depth[valid] - depth[valid]) <= tolerance
        depth_agreement = float(agreement.sum() / max(int(valid.sum()), 1))
        precision = float(overlap.sum() / max(int(silhouette.sum()), 1))
        accepted = iou >= 0.55 and precision >= 0.70 and depth_agreement >= 0.55 and points[:, 2].min() > 0.03
        scores[label] = {"silhouette_iou": iou, "silhouette_precision": precision, "depth_agreement": depth_agreement,
                         "depth_tolerance_m": tolerance, "accepted": bool(accepted)}
        if accepted:
            replace |= binary_erosion(agreement)
            name_for_object = f"SceneGen {label}"
            if mesh.visual.kind == "texture":
                material = mesh.visual.material
                material.name = name_for_object
                scores[label]["texture_gain"] = match_texture(material, projected_rgb, source_rgb, agreement)
                if getattr(material, "baseColorTexture", None) is not None:
                    unlit_materials.add(name_for_object)
            base.add_geometry(mesh, node_name=name_for_object, geom_name=name_for_object,
                              transform=CV_TO_GLTF @ transform)

    base_mesh = base.geometry[name]
    removed = cut_faces(base_mesh, visible, camera, replace) if replace.any() else 0
    output.mkdir(parents=True, exist_ok=True)
    accepted_count = sum(obj["accepted"] for obj in scores.values())
    output_glb = output / "scene.glb"
    report = {"scene_id": prepared["scene_id"], "generator": generated.get("generator"),
              "scene": output_glb.name, "accepted_objects": accepted_count, "objects": scores,
              "shared_transform_to_opencv": transform.tolist(), "fit_cost": float(cost),
              "removed_visible_faces": removed}

    def restore_camera_and_materials(tree):
        tree["cameras"][0] = rgb_camera
        used = tree.setdefault("extensionsUsed", [])
        if "KHR_materials_unlit" not in used:
            used.append("KHR_materials_unlit")
        for material in tree["materials"]:
            if material.get("name") in unlit_materials:
                material.setdefault("extensions", {})["KHR_materials_unlit"] = {}

    if accepted_count:
        output_glb.write_bytes(trimesh.exchange.gltf.export_glb(base, tree_postprocessor=restore_camera_and_materials))
    else:
        output_glb.write_bytes(base_path.read_bytes())
    write_json(output / "fusion.json", report)
    if viewer:
        write_viewer(output_glb, output / "viewer.html")
    return report


def _generate(args):
    repo, input_path, output = (path.resolve() for path in (args.repo, args.input, args.output))
    commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if commit != UPSTREAM_COMMIT:
        raise ValueError(f"SceneGen checkout must be {UPSTREAM_COMMIT}, found {commit}")

    import torch

    if not torch.cuda.is_available():
        raise ValueError("The SceneGen pipeline requires a CUDA GPU")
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
    exported = trimesh.load(str(output / "foreground.glb"), force="scene", process=False)
    if set(labels.values()) != set(exported.graph.nodes_geometry):
        raise ValueError("Object node names changed during export")
    manifest = output / "generation.json"
    write_json(manifest, {
        "generator": "SceneGen", "upstream_commit": commit, "seed": args.seed,
        "input_sha256": sha256(payload).hexdigest(), "glb": "foreground.glb", "nodes": labels,
    })
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m scene3d scenegen", description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    prepare_cmd = commands.add_parser("prepare")
    prepare_cmd.add_argument("image", type=Path)
    prepare_cmd.add_argument("--masks", type=Path, required=True)
    prepare_cmd.add_argument("--scene-id", required=True)
    prepare_cmd.add_argument("--output", type=Path, required=True)
    generate_cmd = commands.add_parser("generate", help="Run the optional CUDA object generator")
    generate_cmd.add_argument("--repo", type=Path, required=True)
    generate_cmd.add_argument("--input", type=Path, required=True)
    generate_cmd.add_argument("--output", type=Path, required=True)
    generate_cmd.add_argument("--seed", type=int, default=42)
    merge_cmd = commands.add_parser("merge")
    merge_cmd.add_argument("--input", type=Path, required=True)
    merge_cmd.add_argument("--generated", type=Path, required=True)
    merge_cmd.add_argument("--base", type=Path, required=True)
    merge_cmd.add_argument("--depth", type=Path, required=True)
    merge_cmd.add_argument("--output", type=Path, required=True)
    merge_cmd.add_argument("--viewer", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.stage == "prepare":
            print(prepare(args.image, args.masks, args.output, args.scene_id))
        elif args.stage == "generate":
            print(_generate(args), flush=True)
        else:
            report = merge(args.input, args.generated, args.base, args.depth, args.output, args.viewer)
            print(f"Accepted {report['accepted_objects']}/{len(report['objects'])} objects; "
                  f"removed {report['removed_visible_faces']} redundant triangles")
    except (ImportError, OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
