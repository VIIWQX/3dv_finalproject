"""Fill supported nearby disocclusions and export them as textured 3D patches."""

from itertools import product

from numba import njit
import numpy as np
import onnxruntime as ort
from PIL import Image
from scipy.ndimage import binary_dilation, distance_transform_edt

from geometry import triangulate
from render import render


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
