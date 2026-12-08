"""Convert a single RGB image into a phototextured, two-layer 3D scene."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

from assets import LAMA, MODEL, MOGE2, sha256, verified
from geometry import Camera, background_layer, triangulate
from geometry_v2 import planar_background, snap_depth_edges
from make_viewer import write_viewer
from moge_depth import DEFAULT_TOKENS, MoGeDepth
from render import cropped, render, write_glb, write_video


ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT / MODEL.path
DEFAULT_SHORT_EDGE = 336
EDGE_LOG = 0.055
BASELINE = 0.07
MAX_BAND = 18
GRID_LONG_EDGE = 384
GEOMETRY_METHODS = ("planar", "strip")


def load_metric_scale(calibration_path, model_path, short_edge=DEFAULT_SHORT_EDGE, *, tokens=None):
    if calibration_path is None:
        return 1.0
    calibration = json.loads(calibration_path.read_text())
    if not isinstance(calibration, dict):
        raise ValueError("Calibration must contain a JSON object")
    actual_hash = sha256(model_path)
    if calibration.get("model_sha256") != actual_hash:
        raise ValueError("Calibration was fitted for a different model checkpoint")
    if tokens is not None and calibration.get("moge_tokens") != tokens:
        raise ValueError("Calibration was fitted at a different MoGe token count")
    if tokens is None and calibration.get("model_input_short_edge", short_edge) != short_edge:
        raise ValueError("Calibration was fitted at a different model input size")
    return float(calibration["metric_scale"])


class DepthAnything:
    def __init__(self, path, threads=2, short_edge=DEFAULT_SHORT_EDGE, metric_scale=1.0):
        if not 1 <= threads <= 32 or not 56 <= short_edge <= 700:
            raise ValueError("Expected threads in [1, 32] and model short edge in [56, 700]")
        if not 0.1 <= metric_scale <= 10:
            raise ValueError("Metric scale must be between 0.1 and 10")
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0]
        self.short_edge = short_edge
        self.metric_scale = metric_scale

    def __call__(self, rgb):
        height, width = rgb.shape[:2]
        scale = min(self.short_edge / min(height, width), 896 / max(height, width))
        target_h = self.input.shape[-2]
        target_w = self.input.shape[-1]
        if not isinstance(target_h, int):
            target_h = max(14, 14 * round(height * scale / 14))
        if not isinstance(target_w, int):
            target_w = max(14, 14 * round(width * scale / 14))
        scaled = Image.fromarray(rgb).resize((target_w, target_h), Image.Resampling.BICUBIC)
        image = np.asarray(scaled, dtype=np.float32) / 255
        image -= np.array([0.485, 0.456, 0.406], dtype=np.float32)
        image /= np.array([0.229, 0.224, 0.225], dtype=np.float32)
        image = np.ascontiguousarray(image.transpose(2, 0, 1)[None])
        depth = self.session.run(None, {self.input.name: image})[0].squeeze()
        if depth.ndim != 2 or not np.isfinite(depth).all() or (depth <= 0).any():
            raise ValueError("The depth model returned invalid depths")
        return resize_depth(depth, (width, height)) * self.metric_scale


def resize_depth(depth, size):
    return np.asarray(Image.fromarray(depth.astype(np.float32)).resize(size, Image.Resampling.BILINEAR))


def depth_preview(depth, limits=None):
    valid = np.isfinite(depth) & (depth > 0)
    if limits is None:
        limits = np.percentile(depth[valid], [2, 98]) if valid.any() else (0, 1)
    low, high = limits
    value = np.clip((np.where(valid, depth, low) - low) / max(high - low, 1e-6), 0, 1)
    palette = np.array([(252, 224, 124), (228, 105, 73), (143, 49, 114),
                        (60, 50, 111), (27, 58, 110)], dtype=np.float32)
    positions = np.linspace(0, 1, len(palette))
    rgb = np.stack([np.interp(value, positions, palette[:, j]) for j in range(3)], axis=-1).astype(np.uint8)
    rgb[~valid] = (19, 24, 32)
    return rgb


def build_scene(rgb, depth, camera, grid_long_edge=GRID_LONG_EDGE, edge_log=EDGE_LOG,
                baseline=BASELINE, max_band=None, geometry="planar", normals=None, valid=None):
    height, width = depth.shape
    scale = min(1, grid_long_edge / max(height, width))
    size = (max(2, round(width * scale)), max(2, round(height * scale)))
    grid_rgb = np.asarray(Image.fromarray(rgb).resize(size, Image.Resampling.BILINEAR))
    grid_depth = resize_depth(depth, size)
    grid_camera = camera.resized(size[0] / width, size[1] / height)
    if geometry in ("planar", "normal-planar"):
        grid_normals = None
        if geometry == "normal-planar":
            if normals is None or normals.shape != (*depth.shape, 3):
                raise ValueError("Normal-guided geometry requires a normal map aligned with the input depth")
            grid_normals = np.stack([resize_depth(normals[..., index], size) for index in range(3)], axis=-1)
        grid_depth = snap_depth_edges(grid_depth, grid_rgb)
        reach_m = baseline * (0.115 / BASELINE)
        band = 22 if max_band is None else max_band
        rear_depth, rear_rgb = planar_background(grid_depth, grid_rgb, grid_camera, edge_log, reach_m, band, grid_normals)
    elif geometry == "strip":
        band = MAX_BAND if max_band is None else max_band
        rear_depth, rear_rgb = background_layer(grid_depth, grid_rgb, grid_camera, edge_log, baseline, band)
    else:
        raise ValueError(f"Unsupported geometry method: {geometry}")
    if valid is not None and not valid.all():
        grid_valid = np.asarray(Image.fromarray(valid).resize(size, Image.Resampling.NEAREST), dtype=bool)
        grid_depth = np.where(grid_valid, grid_depth, np.inf)
        rear_depth[~grid_valid] = np.inf
    return (triangulate(grid_depth, rgb, grid_camera, edge_log, close_cuts=True),
            triangulate(rear_depth, rear_rgb, grid_camera, edge_log))


def write_scene(output, rgb, depth, camera, layers, baseline, video=False):
    output.mkdir(parents=True, exist_ok=True)
    size = tuple(reversed(depth.shape))
    Image.fromarray(rgb).save(output / "input.jpg", quality=95)
    Image.fromarray(depth_preview(depth)).save(output / "depth.png")
    np.save(output / "depth_m.npy", depth)
    write_glb(output / "scene.glb", layers, camera)
    views = {}
    for name, x in (("left", -baseline), ("center", 0), ("right", baseline)):
        frame, _, visible = render(layers, camera, size, translation=(x, 0, 0))
        Image.fromarray(cropped(frame)).save(output / f"{name}.jpg", quality=94)
        visible = cropped(visible)
        views[name] = {"coverage": float(np.mean(visible > 0)),
                       "background_fraction": float(np.mean(visible >= 2))}
        if len(layers) > 2:
            views[name]["completion_fraction"] = float(np.mean(visible >= 3))
    if video:
        positions = baseline * np.sin(np.linspace(0, 2 * np.pi, 96, endpoint=False))
        frames = (cropped(render(layers, camera, size, translation=(x, 0, 0))[0]) for x in positions)
        crop_height, crop_width = cropped(rgb).shape[:2]
        write_video(output / "walkthrough.mp4", frames, (crop_width, crop_height))
    return views


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", choices=("da2", "moge2"), default="da2")
    parser.add_argument("--model", type=Path, help="Override the ONNX checkpoint for the selected backend")
    parser.add_argument("--camera", type=Path, help="JSON with fx, fy, cx, cy at the loaded image resolution")
    parser.add_argument("--fov", type=float, help="Known horizontal field of view, in degrees")
    parser.add_argument("--baseline", type=float, default=BASELINE, help="Camera travel in either direction, in meters")
    parser.add_argument("--grid", type=int, default=GRID_LONG_EDGE, help="Grid long edge before triangulation")
    parser.add_argument("--geometry", choices=(*GEOMETRY_METHODS, "normal-planar"))
    parser.add_argument("--threads", type=int, default=2, help="CPU inference threads")
    parser.add_argument("--short-edge", type=int, default=DEFAULT_SHORT_EDGE, help="Depth model short edge for dynamic ONNX models")
    parser.add_argument("--moge-tokens", type=int, default=DEFAULT_TOKENS, help="Resolution budget for MoGe-2")
    calibration = parser.add_mutually_exclusive_group()
    calibration.add_argument("--metric-scale", type=float, help="Optional multiplicative depth correction")
    calibration.add_argument("--calibration", type=Path, help="Verified calibration profile for this model")
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--viewer", action="store_true", help="Write a standalone offline 3D viewer")
    parser.add_argument("--complete-background", action="store_true", help="Bake LaMa-inpainted local 3D patches")
    parser.add_argument("--texture-prior", nargs="?", const="", help="Use the trained patch-color model, with an optional path")
    args = parser.parse_args(argv)
    use_moge = args.backend == "moge2"
    model_path = args.model or (ROOT / MOGE2.path if use_moge else DEFAULT_MODEL)
    geometry = args.geometry or ("normal-planar" if use_moge else "planar")
    if geometry == "normal-planar" and not use_moge:
        parser.error("--geometry normal-planar requires --backend moge2")
    if not model_path.is_file():
        parser.error(f"Missing model: {model_path}")
    if not 0 <= args.baseline <= 0.25 or not 32 <= args.grid <= 1024 or not 56 <= args.short_edge <= 700:
        parser.error("Expected baseline within [0, 0.25] m, grid in [32, 1024] and short edge in [56, 700]")
    if not 1 <= args.threads <= 32:
        parser.error("--threads must be in [1, 32]")
    use_completion = args.complete_background and args.baseline > 0
    if args.texture_prior is not None and not use_completion:
        parser.error("--texture-prior requires --complete-background and a positive baseline")
    if use_completion and not verified(ROOT / LAMA.path, LAMA):
        parser.error("Missing or unverified LaMa model. Run project.py assets lama.")
    if use_moge and not 200 <= args.moge_tokens <= 2500:
        parser.error("--moge-tokens must be in [200, 2500]")
    try:
        with Image.open(args.image) as original:
            image = ImageOps.exif_transpose(original).convert("RGB")
        if args.camera:
            values = json.loads(args.camera.read_text())
            if not isinstance(values, dict):
                raise ValueError("Camera intrinsics must contain a JSON object")
            camera = Camera(**{key: float(value) for key, value in values.items()})
            intrinsics_source = str(args.camera)
        else:
            field = 58 if args.fov is None else args.fov
            camera = Camera.from_horizontal_fov(*image.size, field)
            intrinsics_source = f"{'assumed' if args.fov is None else 'provided'} horizontal FOV {field:g} degrees"
        metric_scale = (args.metric_scale if args.metric_scale is not None
                        else load_metric_scale(args.calibration, model_path, args.short_edge,
                                               tokens=args.moge_tokens if use_moge else None))
        if not 0.1 <= metric_scale <= 10:
            raise ValueError("Metric scale must be between 0.1 and 10")
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error))
    if min(image.size) < 8:
        parser.error("The image must measure at least 8 by 8 pixels")
    original_size = image.size
    if not np.isfinite(list(asdict(camera).values())).all() or min(camera.fx, camera.fy) <= 0:
        parser.error("The camera must have finite intrinsics and positive focal lengths")
    image.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
    if image.size != original_size:
        camera = camera.resized(image.width / original_size[0], image.height / original_size[1])
    rgb = np.asarray(image)
    prediction = None
    try:
        if use_moge:
            model = MoGeDepth(model_path, args.threads, args.moge_tokens, metric_scale)
            start = perf_counter()
            calibrated = camera if args.camera or args.fov is not None else None
            prediction = model.predict(rgb, calibrated, fallback_camera=camera)
            depth, camera = prediction.depth, prediction.camera
            if prediction.camera_estimated:
                intrinsics_source = "MoGe-2 projection fit"
        else:
            model = DepthAnything(model_path, threads=args.threads, short_edge=args.short_edge, metric_scale=metric_scale)
            start = perf_counter()
            depth = model(rgb)
        inference_seconds = perf_counter() - start
        geometry_inputs = {"normals": prediction.normals, "valid": prediction.valid} if prediction else {}
        layers = build_scene(rgb, depth, camera, grid_long_edge=args.grid, baseline=args.baseline,
                             geometry=geometry, **geometry_inputs)
        if use_completion:
            from complete_background import LaMa, complete_scene

            anchor_reach = min(.18, args.baseline * (0.10 / BASELINE))
            inpaint = LaMa(ROOT / LAMA.path, threads=args.threads)
            prior = None
            if args.texture_prior is not None:
                from texture_prior import CHECKPOINT, TexturePrior

                prior = TexturePrior.load(Path(args.texture_prior) if args.texture_prior else CHECKPOINT)
            layers = complete_scene(layers, camera, image.size, anchor_reach, inpaint, args.grid, prior)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    args.output.mkdir(parents=True, exist_ok=True)
    record = {"input": str(args.image), "image_size": list(image.size), "camera": asdict(camera),
              "intrinsics_source": intrinsics_source, "depth_backend": args.backend, "model": model_path.name,
              "inference_seconds": inference_seconds, "metric_scale": metric_scale,
              "baseline_m": args.baseline, "geometry": geometry, "mesh_faces": [len(layer.faces) for layer in layers]}
    if use_completion:
        record["completion"] = {"texture_model": LAMA.path, "anchor_translation_m": anchor_reach,
                                "patch_meshes": len(layers) - 2,
                                "trained_texture": args.texture_prior is not None}
    if prediction:
        record.update(moge_tokens=args.moge_tokens, source_valid_fraction=float(prediction.valid.mean()))
    else:
        record["model_short_edge"] = args.short_edge
    with TemporaryDirectory(prefix=".scene-", dir=args.output) as staging:
        staged = Path(staging)
        record["views"] = write_scene(staged, rgb, depth, camera, layers, args.baseline, video=args.video)
        if prediction:
            Image.fromarray(prediction.valid).save(staged / "source_valid.png")
            normal_rgb = ((np.clip(prediction.normals, -1, 1) + 1) * 127.5).astype(np.uint8)
            normal_rgb[~prediction.valid] = 0
            Image.fromarray(normal_rgb).save(staged / "normal.png")
        if args.viewer:
            write_viewer(staged / "scene.glb", staged / "viewer.html")
        record["files"] = sorted(path.name for path in staged.iterdir())
        for path in staged.iterdir():
            path.replace(args.output / path.name)
        (staged / "scene.json").write_text(json.dumps(record, indent=2) + "\n")
        (staged / "scene.json").replace(args.output / "scene.json")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
