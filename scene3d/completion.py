"""Fill supported nearby disocclusions and export them as textured 3D patches."""

from itertools import product

from numba import njit
import numpy as np
import onnxruntime as ort
from PIL import Image
from scipy.ndimage import binary_dilation, distance_transform_edt, uniform_filter

from .geometry import triangulate
from .rendering import render


SHAPES = ((12, 24), (24,), (24, 3), (3,))


class LaMa:
    def __init__(self, model_path, threads=1):
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.log_severity_level = 3
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(str(model_path), sess_options=options,
                                            providers=["CPUExecutionProvider"])
        inputs = {item.name: item.shape[1:] for item in self.session.get_inputs() if item.type == "tensor(float)"}
        if inputs != {"image": [3, 512, 512], "mask": [1, 512, 512]}:
            raise ValueError("Expected the OpenCV Zoo 512 × 512 LaMa export")

    def __call__(self, rgb, missing):
        height, width = missing.shape
        factor = 512 / max(width, height)
        shape = (max(1, round(width * factor)), max(1, round(height * factor)))
        w, h = shape
        picture = np.asarray(Image.fromarray(rgb).resize(shape, Image.Resampling.BILINEAR))
        mask = np.asarray(Image.fromarray(missing).resize(shape, Image.Resampling.NEAREST))
        top, left = (512 - h) // 2, (512 - w) // 2
        edges = ((top, 512 - h - top), (left, 512 - w - left))
        image = np.pad(picture, (*edges, (0, 0)), mode="edge")
        selection = np.pad(mask, edges, mode="edge")
        image = np.ascontiguousarray(image.transpose(2, 0, 1)[None], dtype=np.float32) / 255
        filled, = self.session.run(None, {"image": image, "mask": selection[None, None].astype(np.float32)})
        patch = filled[0, :, top:top + h, left:left + w].transpose(1, 2, 0)
        pixels = np.asarray(Image.fromarray(np.rint(np.clip(patch, 0, 255)).astype(np.uint8)).resize(
            (width, height), Image.Resampling.BILINEAR))
        return np.where(missing[..., None], pixels, rgb)


@njit(cache=True)
def _candidate_depth(observed, permitted, radius):
    """Select a far depth with at least two agreeing directional observations."""
    height, width = observed.shape
    depth = np.full_like(observed, np.inf)
    directions = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
    neighbors = np.empty(8, dtype=np.float32)
    for y in range(height):
        for x in range(width):
            if not permitted[y, x]:
                continue
            count = 0
            for dy, dx in directions:
                for step in range(1, radius + 1):
                    iy, ix = y + dy * step, x + dx * step
                    if not 0 <= iy < height or not 0 <= ix < width:
                        break
                    z = observed[iy, ix]
                    if np.isfinite(z):
                        neighbors[count] = z
                        count += 1
                        break
            candidate = 0.0
            for index in range(count):
                z = neighbors[index]
                agreeing = 0
                for other in range(count):
                    if abs(neighbors[other] - z) <= max(0.035, z * 0.035):
                        agreeing += 1
                if agreeing >= 2:
                    candidate = max(candidate, z)
            if candidate > 0:
                depth[y, x] = candidate * 1.009
    return depth


def _source_guard(depth, source_depth, missing_distance, camera, shift, rotation=None):
    height, width = source_depth.shape
    y, x = np.where(np.isfinite(depth))
    z = depth[y, x]
    if rotation is None:
        source_z = z
        u = np.rint(x + camera.fx * shift[0] / z).astype(int)
        v = np.rint(y + camera.fy * shift[1] / z).astype(int)
    else:
        xyz = np.column_stack(((x - camera.cx) * z / camera.fx, (y - camera.cy) * z / camera.fy, z))
        px, py, source_z = (xyz @ rotation.T + shift).T
        u = np.rint(camera.cx + camera.fx * px / np.maximum(source_z, .03)).astype(int)
        v = np.rint(camera.cy + camera.fy * py / np.maximum(source_z, .03)).astype(int)
    inside = (source_z > .03) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
    v, u = v.clip(0, height - 1), u.clip(0, width - 1)
    front = source_depth[v, u]
    behind = source_z >= front + np.maximum(0.012, front * 0.004)
    adjacent = ~np.isfinite(front) & (missing_distance[v, u] <= 4)
    depth[y[~(inside & (behind | adjacent))], x[~(inside & (behind | adjacent))]] = np.inf


def supported_depth(depth, labels, source_depth, source_distance, camera, shift, rotation=None):
    holes = (labels == 0) & (distance_transform_edt(labels == 0) <= 10)
    supported = _candidate_depth(depth, binary_dilation(holes, iterations=2), 12)
    _source_guard(supported, source_depth, source_distance, camera, shift, rotation)
    return holes, supported


def texture_mask(labels, depth, supported):
    # A visible foreground texel is also missing from a patch that sits behind it.
    return (labels == 0) | (np.isfinite(supported) & (depth < .965 * supported))


def complete_scene(layers, camera, size, baseline, fill_texture, grid=384, texture_prior=None):
    """Bake patches into the original camera frame from a fixed local view set."""
    if baseline <= 0:
        return tuple(layers)
    width, height = size
    factor = min(1, grid / max(size))
    dimensions = small_width, small_height = (max(2, round(width * factor)), max(2, round(height * factor)))
    camera = camera.resized(small_width / width, small_height / height)
    _, source_depth, source_layers = render(layers, camera, dimensions)
    missing_distance = distance_transform_edt(source_layers == 0)
    result = list(layers)
    # Four azimuths cover horizontal and vertical disocclusions with four inpainting passes.
    for side, axis in product((-1.0, 1.0), (0, 1)):
        shift = np.zeros(3, dtype=np.float32)
        shift[axis] = side * baseline
        rgb, depth, labels = render(layers, camera, dimensions, translation=shift)
        holes, supported = supported_depth(depth, labels, source_depth, missing_distance, camera, shift)
        if not np.any(holes & np.isfinite(supported)):
            continue
        patch = triangulate(supported, rgb, camera, edge_log=.045)
        if len(patch.faces):
            missing = texture_mask(labels, depth, supported)
            patch.texture = fill_texture(rgb, missing)
            if texture_prior is not None:
                patch.texture = texture_prior(rgb, patch.texture, missing, np.isfinite(supported))
            patch.vertices += shift
            result.append(patch)
    return tuple(result)


def texture_features(observed, painted, missing, samples):
    known = ~missing
    y, x = np.where(samples & missing)
    if not known.any() or not len(x):
        return y[:0], x[:0], np.empty((0, 12), dtype=np.float32)
    distance, nearest = distance_transform_edt(missing, return_indices=True)
    known_float = known.astype(np.float32)
    rgb = observed.astype(np.float32) / 255
    colors = rgb * known_float[..., None]
    local_density = uniform_filter(known_float, size=11)[y, x]
    local_mean = uniform_filter(colors, size=(11, 11, 1))[y, x] / np.maximum(local_density[:, None], .01)
    nearest_color = rgb[nearest[0, y, x], nearest[1, y, x]]
    local_mean = np.where(local_density[:, None] > .01, local_mean, nearest_color)
    features = np.column_stack((painted[y, x].astype(np.float32) / 255, nearest_color, local_mean,
                                np.minimum(16, distance[y, x]) / 16, local_density,
                                (y + .5) / observed.shape[0]))
    return y, x, np.ascontiguousarray(features, dtype=np.float32)


class TexturePrior:
    def __init__(self, mean, scale, weights):
        self.mean, self.scale, self.weights = mean, scale, weights

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as checkpoint:
            mean, scale = checkpoint["mean"], checkpoint["scale"]
            weights = [checkpoint[f"parameter_{index}"] for index in range(4)]
        if (mean.shape != (12,) or scale.shape != mean.shape or (scale <= 0).any()
                or tuple(array.shape for array in weights) != SHAPES
                or not all(np.isfinite(array).all() for array in (mean, scale, *weights))):
            raise ValueError("Invalid texture checkpoint")
        return cls(mean, scale, weights)

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        staged = path.with_suffix(".npz.part")
        with staged.open("wb") as stream:
            np.savez(stream, mean=self.mean, scale=self.scale,
                     **{f"parameter_{index}": param for index, param in enumerate(self.weights)})
        staged.replace(path)

    def predict(self, features):
        x = (features - self.mean) / self.scale
        hidden = np.tanh(x @ self.weights[0] + self.weights[1])
        correction = np.clip(hidden @ self.weights[2] + self.weights[3], -.12, .12)
        return np.clip(features[:, :3] + correction, 0, 1)

    def __call__(self, observed, painted, missing, supported):
        y, x, features = texture_features(observed, painted, missing, supported)
        texture = painted.copy()
        texture[y, x] = np.rint(self.predict(features) * 255).astype(np.uint8)
        return texture


def color_metrics(expected, actual):
    error = expected - actual
    return {"pixels": len(expected), "mae_255": float(255 * np.mean(np.abs(error))),
            "rmse_255": float(255 * np.sqrt(np.mean(error**2)))}


def train(features, targets, validation, epochs, seed=2026):
    rng = np.random.default_rng(seed)
    mean, scale = features.mean(axis=0), np.maximum(.025, features.std(axis=0))
    x = (features - mean) / scale
    w1 = rng.normal(0, .16, SHAPES[0]).astype(np.float32)
    b1, w2, b2 = (np.zeros(shape, dtype=np.float32) for shape in SHAPES[1:])
    params = [w1, b1, w2, b2]
    model = TexturePrior(mean, scale, params)
    trace = []
    vx, vy = validation
    best_mae = color_metrics(vy, vx[:, :3])["mae_255"]
    best, best_epoch = [param.copy() for param in params], 0
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(x))
        for start in range(0, len(order), 256):
            batch = order[start:start + 256]
            h = np.tanh(x[batch] @ w1 + b1)
            error = features[batch, :3] + h @ w2 + b2 - targets[batch]
            dy = np.clip(error, -.06, .06) / len(batch)
            dh = (dy @ w2.T) * (1 - h**2)
            gradients = (x[batch].T @ dh, dh.sum(axis=0), h.T @ dy, dy.sum(axis=0))
            for param, gradient in zip(params, gradients):
                param -= .20 * (gradient + .0003 * param)
        metric = color_metrics(vy, model.predict(vx))
        trace.append({"epoch": epoch, **metric})
        if metric["mae_255"] < best_mae:
            best_mae, best_epoch = metric["mae_255"], epoch
            best = [param.copy() for param in params]
        if epoch == 1 or epoch % 10 == 0:
            print(f"epoch={epoch:02d} RGB validation MAE={metric['mae_255']:.3f}", flush=True)
    return TexturePrior(mean, scale, best), best_epoch, trace
