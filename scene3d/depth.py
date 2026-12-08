"""Metric depth, MoGe point-map calibration, and normal prediction."""

from dataclasses import dataclass
import json

import numpy as np
import onnxruntime as ort
from PIL import Image
from scipy.ndimage import distance_transform_edt

from .geometry import Camera
from .models import sha256


DEFAULT_SHORT_EDGE = 336
DEFAULT_TOKENS = 800


@dataclass(frozen=True)
class GeometryPrediction:
    depth: np.ndarray
    normals: np.ndarray
    valid: np.ndarray
    camera: Camera
    camera_estimated: bool


def fit_point_map(points, valid, camera):
    """Fit axial shift and, when necessary, a centered square-pixel camera."""
    height, width = points.shape[:2]
    y, x = np.meshgrid(np.linspace(0, height - 1, min(56, height), dtype=int),
                       np.linspace(0, width - 1, min(56, width), dtype=int), indexing="ij")
    good = valid[y, x]
    y, x = y[good], x[good]
    if len(x) < 12:
        raise ValueError("MoGe did not return enough reliable pixels for camera recovery")
    xyz = points[y, x].astype(np.float64)
    if camera is None:
        size = max(height, width)
        cx, cy = (width - 1) / 2, (height - 1) / 2
        rays = np.column_stack(((x - cx) / size, (y - cy) / size))
        # Axial shift and focal size preserve the radial direction in the image plane.
        ray_length = np.linalg.norm(rays, axis=1)
        xy_length = np.linalg.norm(xyz[:, :2], axis=1)
        agrees = ((ray_length > 0.025) &
                  ((rays * xyz[:, :2]).sum(axis=1) > 0.93 * ray_length * xy_length))
        if agrees.sum() < 12:
            raise ValueError("MoGe point directions do not support focal recovery")
        xyz, rays = xyz[agrees], rays[agrees]
        matrix = np.stack((xyz[:, :2], -rays), axis=-1)
        rhs = xyz[:, 2, None] * rays
    else:
        rays = np.column_stack(((x - camera.cx) / camera.fx, (y - camera.cy) / camera.fy))
        matrix = rays[..., None]
        rhs = xyz[:, :2] - xyz[:, 2, None] * rays
    weights = np.ones(len(rhs))
    for _ in range(4):
        root = np.sqrt(weights)[:, None]
        weighted = (matrix * root[..., None]).reshape(-1, matrix.shape[-1])
        solution, _, rank, singular = np.linalg.lstsq(weighted, (rhs * root).ravel(), rcond=None)
        if rank != matrix.shape[-1]:
            raise ValueError("MoGe camera recovery is underconstrained")
        error = np.linalg.norm(matrix @ solution - rhs, axis=1)
        limit = max(2 * float(np.median(error)), 1e-6)
        weights = np.minimum(1, limit / np.maximum(error, 1e-7))
    if camera is None:
        focal = float(solution[0]) * size
        if singular[-1] < .015 * singular[0] or not 0.24 * width <= focal <= 3.8 * width:
            raise ValueError("MoGe recovered a focal length outside its usable range")
        camera = Camera(focal, focal, cx, cy)
    return camera, float(solution[-1])


class MoGeDepth:
    def __init__(self, path, threads=1, tokens=DEFAULT_TOKENS, metric_scale=1.0):
        if not 1 <= threads <= 32 or not 200 <= tokens <= 2500:
            raise ValueError("Expected threads in [1, 32] and MoGe tokens in [200, 2500]")
        if not 0.1 <= metric_scale <= 10:
            raise ValueError("Metric scale must be between 0.1 and 10")
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
        if {item.name for item in self.session.get_inputs()} != {"image", "num_tokens"}:
            raise ValueError("Expected the dynamic MoGe-2 ONNX export")
        outputs = {item.name for item in self.session.get_outputs()}
        scale_output = "metric_scale" if "metric_scale" in outputs else "scale"
        self.outputs = ["points", "normal", "mask", scale_output]
        if not set(self.outputs) <= outputs:
            raise ValueError("Expected MoGe-2 point, normal, mask and metric scale outputs")
        self.tokens = np.asarray(tokens, dtype=np.int64)
        self.metric_scale = metric_scale

    def predict(self, rgb, camera=None, fallback_camera=None):
        image = np.ascontiguousarray(np.moveaxis(rgb, -1, 0)[None], dtype=np.float32) / 255
        points, normals, mask, scale = self.session.run(
            self.outputs, {"image": image, "num_tokens": self.tokens})
        points, normals, mask = points[0], normals[0], mask[0]
        reliable = (mask > 0.5) & np.isfinite(points).all(axis=2)
        estimated = camera is None
        try:
            camera, shift = fit_point_map(points, reliable, camera)
        except ValueError:
            if not estimated or fallback_camera is None:
                raise
            camera, shift = fit_point_map(points, reliable, fallback_camera)
            estimated = False
        meters = float(np.asarray(scale).item()) * self.metric_scale
        depth = (points[..., 2] + shift) * meters
        valid = reliable & np.isfinite(depth) & (depth >= 0.05)
        if not np.isfinite(meters) or meters <= 0 or not valid.any():
            raise ValueError("MoGe returned no positive metric depth")
        if not valid.all():
            nearest = distance_transform_edt(~valid, return_distances=False, return_indices=True)
            depth = depth[tuple(nearest)]
        normals = np.where(valid[..., None] & np.isfinite(normals), normals, 0)
        return GeometryPrediction(depth, normals, valid, camera, estimated)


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
