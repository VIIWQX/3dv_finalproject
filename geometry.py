"""Two image-aligned triangle layers in OpenCV camera coordinates, in meters."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt


@dataclass(frozen=True)
class Camera:
    fx: float
    fy: float
    cx: float
    cy: float

    @classmethod
    def from_horizontal_fov(cls, width, height, degrees):
        if not 5 <= degrees <= 160:
            raise ValueError("Horizontal field of view must be within 5–160 degrees")
        focal = width / (2 * np.tan(np.deg2rad(degrees) / 2))
        return cls(float(focal), float(focal), (width - 1) / 2, (height - 1) / 2)

    def resized(self, sx, sy):
        return Camera(self.fx * sx, self.fy * sy,
                      (self.cx + 0.5) * sx - 0.5, (self.cy + 0.5) * sy - 0.5)

    def cropped(self, x, y):
        return Camera(self.fx, self.fy, self.cx - x, self.cy - y)


@dataclass
class Layer:
    vertices: np.ndarray
    faces: np.ndarray
    uv_pixels: np.ndarray
    texture: np.ndarray


def depth_break(first, second, edge_log):
    """Detect a discontinuity only when both its relative and absolute size are large."""
    return (np.maximum(first, second) > np.minimum(first, second) * np.exp(edge_log)) & (
        np.abs(first - second) > 0.035
    )


def background_layer(depth, rgb, camera, edge_log, baseline, max_band):
    """Extend a locally supported far surface along the near-facing side of an edge."""
    height, width = depth.shape
    rear_depth = np.full_like(depth, np.inf)
    rear_rgb = np.zeros_like(rgb)
    if baseline == 0 or max_band == 0:
        return rear_depth, rear_rgb

    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        # The first coordinate is the far sample. Its neighbor in (dy, dx) is near.
        y0 = max(0, 3 * dy, -dy)
        y1 = height + min(0, 3 * dy, -dy)
        x0 = max(0, 3 * dx, -dx)
        x1 = width + min(0, 3 * dx, -dx)
        if y1 <= y0 or x1 <= x0:
            continue
        far_plane = depth[y0:y1, x0:x1]
        near_plane = depth[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
        y, x = np.nonzero((far_plane > near_plane) & depth_break(far_plane, near_plane, edge_log))
        y += y0
        x += x0
        far = depth[y, x]
        near = depth[y + dy, x + dx]
        outer = depth[y - 3 * dy, x - 3 * dx]
        middle = depth[y - dy, x - dx]
        supported = (
            ~depth_break(far, middle, edge_log * 0.65)
            & ~depth_break(middle, outer, edge_log * 0.8)
        )
        y, x, far, near, outer = (values[supported] for values in (y, x, far, near, outer))
        # Camera translation creates a relative disparity of focal × baseline × Δ(1/z).
        focal = camera.fx if dx else camera.fy
        reach = np.clip(np.ceil(focal * baseline * (1 / near - 1 / far)) + 1, 1, max_band)
        inverse_slope = (1 / far - 1 / outer) / 3
        color = rgb[y, x]
        for step in range(-2, max_band + 1):
            target_y, target_x = y + step * dy, x + step * dx
            inside = ((target_y >= 0) & (target_y < height) & (target_x >= 0)
                      & (target_x < width) & (reach >= step))
            ty, tx = target_y[inside], target_x[inside]
            visible = depth[ty, tx]
            if step <= 0:
                # A short overlap on the observed background avoids a crack at the seam.
                candidate = visible * 1.002
            else:
                seed = far[inside]
                offset = np.clip(step * inverse_slope[inside], -0.12 / seed, 0.12 / seed)
                candidate = 1 / (1 / seed + offset)
            valid = (candidate >= visible * 1.001) & (candidate < rear_depth[ty, tx])
            rear_depth[ty[valid], tx[valid]] = candidate[valid]
            rear_rgb[ty[valid], tx[valid]] = rgb[ty[valid], tx[valid]] if step <= 0 else color[inside][valid]
    # Give bilinear sampling a color gutter around the valid rear texture texels.
    empty = ~np.isfinite(rear_depth)
    if not empty.all():
        distance, nearest = distance_transform_edt(empty, return_indices=True)
        gutter = empty & (distance <= 2)
        rear_rgb[gutter] = rear_rgb[nearest[0, gutter], nearest[1, gutter]]
    return rear_depth, rear_rgb


def triangulate(depth, texture, camera, edge_log, close_cuts=False):
    """Join neighboring rays while refusing triangles across depth discontinuities."""
    height, width = depth.shape
    if min(height, width) < 2:
        raise ValueError("A meshing grid needs at least two rows and columns")
    grid = np.arange(height * width, dtype=np.int32).reshape(depth.shape)
    top_left, top_right = grid[:-1, :-1], grid[:-1, 1:]
    bottom_left, bottom_right = grid[1:, :-1], grid[1:, 1:]

    def candidates(*corners):
        triangles = np.column_stack([corner.ravel() for corner in corners])
        vertex_depth = depth.ravel()[triangles]
        finite = np.isfinite(vertex_depth).all(axis=1)
        finite &= vertex_depth.min(axis=1) > 0
        vertex_depth = vertex_depth[finite]
        accept = ~depth_break(vertex_depth.min(axis=1), vertex_depth.max(axis=1), edge_log)
        return triangles, np.flatnonzero(finite)[accept]

    a0, pa0 = candidates(top_left, bottom_left, top_right)
    a1, pa1 = candidates(top_right, bottom_left, bottom_right)
    b0, pb0 = candidates(top_left, bottom_left, bottom_right)
    b1, pb1 = candidates(top_left, bottom_right, top_right)
    count_a = np.zeros(len(a0), dtype=np.uint8)
    count_b = np.zeros_like(count_a)
    count_a[pa0] += 1
    count_a[pa1] += 1
    count_b[pb0] += 1
    count_b[pb1] += 1
    use_b = count_b > count_a
    faces = np.concatenate((a0[pa0[~use_b[pa0]]], a1[pa1[~use_b[pa1]]],
                            b0[pb0[use_b[pb0]]], b1[pb1[use_b[pb1]]]))
    indices, compact_faces = np.unique(faces, return_inverse=True)
    y, x = np.divmod(indices, width)
    pixels = np.column_stack((x, y)).astype(np.float32)
    z = depth[y, x]
    compact_faces = compact_faces.reshape(-1, 3).astype(np.int32)

    if close_cuts:
        # A cut triangle leaves a crack even in the input view. Give each corner
        # its own patch at its own depth, meeting at the triangle's edge midpoints
        # only in the input projection. The patches never span a depth jump in 3D.
        cut_faces = []
        for triangles, accepted, selected in ((a0, pa0, ~use_b), (a1, pa1, ~use_b),
                                                (b0, pb0, use_b), (b1, pb1, use_b)):
            missing = selected.copy()
            missing[accepted] = False
            cut_faces.append(triangles[missing])
        cut = np.concatenate(cut_faces)
        cut_y, cut_x = np.divmod(cut, width)
        cut_depth = depth[cut_y, cut_x]
        valid = np.isfinite(cut_depth).all(axis=1) & (cut_depth.min(axis=1) > 0)
        cut_xy = np.stack((cut_x[valid], cut_y[valid]), axis=2).astype(np.float32)
        middles = (cut_xy + np.roll(cut_xy, -1, axis=1)) / 2
        centers = np.broadcast_to(cut_xy.mean(axis=1, keepdims=True), cut_xy.shape)
        wedges = np.stack((cut_xy, middles, centers, np.roll(middles, 1, axis=1)), axis=2)
        offsets = (len(pixels) + np.arange(len(wedges) * 3, dtype=np.int32) * 4)[:, None]
        patches = np.concatenate((offsets + [0, 1, 2], offsets + [0, 2, 3]), axis=0).astype(np.int32)
        compact_faces = np.concatenate((compact_faces, patches))
        pixels = np.concatenate((pixels, wedges.reshape(-1, 2)))
        z = np.concatenate((z, np.repeat(cut_depth[valid].ravel(), 4)))

    vertices = np.column_stack(((pixels[:, 0] - camera.cx) * z / camera.fx,
                                (pixels[:, 1] - camera.cy) * z / camera.fy, z)).astype(np.float32)
    uv_pixels = ((pixels + 0.5) * np.array([texture.shape[1] / width, texture.shape[0] / height],
                                          dtype=np.float32) - 0.5)
    return Layer(vertices, compact_faces, uv_pixels, texture)
