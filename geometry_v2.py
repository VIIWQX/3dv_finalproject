"""RGB-aligned depth cuts and locally planar hidden surfaces."""

import math

from numba import njit
import numpy as np
from scipy.ndimage import distance_transform_edt


@njit(cache=True)
def _snap_rows(inverse_depth, colors, snapped, confidence):
    height, width = inverse_depth.shape
    for y in range(height):
        inv = inverse_depth[y]
        for x in range(6, width - 7):
            left = (inv[x - 5] + inv[x - 4] + inv[x - 3]) / 3
            right = (inv[x + 4] + inv[x + 5] + inv[x + 6]) / 3
            jump = abs(right - left)
            if jump < 0.105 * max(left, right) or abs(1 / left - 1 / right) < 0.065:
                continue
            if abs(inv[x - 3] - inv[x - 5]) + abs(inv[x + 6] - inv[x + 4]) > 0.35 * jump:
                continue
            central = abs(inv[x + 2] - inv[x - 1])
            if central < 0.33 * jump:
                continue

            # The strongest aligned RGB difference selects the discrete cut.
            edge = x
            color_jump = 0.0
            color_direction = colors[y, x + 4] - colors[y, x - 3]
            side_contrast = math.sqrt(np.dot(color_direction, color_direction))
            if side_contrast < 24:
                continue
            for offset in range(-1, 2):
                at = x + offset
                difference = colors[y, at + 1] - colors[y, at]
                aligned = np.dot(difference, color_direction) / side_contrast
                strength = aligned * (1 - 0.12 * abs(offset))
                if strength > color_jump:
                    edge, color_jump = at, strength
            if color_jump < max(15, 0.28 * side_contrast):
                continue
            signed_ratio = (inv[edge + 2] - inv[edge - 1]) / (right - left)
            if signed_ratio < 0.27:
                continue
            score = (0.5 + central / jump) * min(color_jump, 100)
            for at in range(edge - 2, edge + 4):
                if score <= confidence[y, at]:
                    continue
                if at <= edge:
                    slope = 0.5 * (inv[x - 3] - inv[x - 5])
                    target = left + max(-0.08 * left, min(0.08 * left, slope * (at - (x - 4))))
                else:
                    slope = 0.5 * (inv[x + 6] - inv[x + 4])
                    target = right + max(-0.08 * right, min(0.08 * right, slope * (at - (x + 5))))
                if 0.035 * target < abs(inv[at] - target) < 0.9 * jump:
                    snapped[y, at] = target
                    confidence[y, at] = score


def snap_depth_edges(depth, rgb):
    """Move blurred depth transitions towards a matching short RGB edge."""
    inverse = np.ascontiguousarray(1 / depth)
    colors = rgb.astype(np.float32)
    snapped = inverse.copy()
    confidence = np.zeros_like(inverse)
    _snap_rows(inverse, colors, snapped, confidence)
    _snap_rows(np.ascontiguousarray(inverse.T), np.ascontiguousarray(colors.transpose(1, 0, 2)),
               snapped.T, confidence.T)
    return 1 / snapped


@njit(cache=True)
def _normal_slopes(normals, inverse, y, x, dy, dx, far, near, fx, fy, cx, cy):
    nx = ny = nz = 0.0
    count = 0
    for u in range(-3, 0):
        for v in range(-1, 2):
            ty, tx = y + u * dy + v * dx, x + u * dx - v * dy
            if abs(inverse[ty, tx] - far) > min(0.12 * far, 0.45 * (near - far)):
                continue
            sample = normals[ty, tx]
            if np.dot(sample, sample) < 0.64:
                continue
            nx += sample[0]
            ny += sample[1]
            nz += sample[2]
            count += 1
    length = math.sqrt(nx * nx + ny * ny + nz * nz)
    if count < 4 or length < 0.88 * count:
        return 0.0, 0.0, False
    along_ray = nx * (x - cx) / fx + ny * (y - cy) / fy + nz
    if abs(along_ray) < 0.20 * length:
        return 0.0, 0.0, False
    along_cut = (nx * dx / fx + ny * dy / fy) / along_ray
    across_cut = (-nx * dy / fx + ny * dx / fy) / along_ray
    return along_cut, across_cut, True


@njit(cache=True)
def _planar_background(depth, rgb, fx, fy, cx, cy, ratio, baseline, max_band, normals=None):
    height, width = depth.shape
    inverse = 1 / depth
    rear = np.full_like(depth, np.inf)
    texture = np.zeros_like(rgb)
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        focal = fx if dx else fy
        for y in range(6, height - 6):
            for x in range(6, width - 6):
                far_z, near_z = depth[y, x], depth[y + dy, x + dx]
                if far_z <= near_z * ratio or far_z - near_z < 0.035:
                    continue
                far = inverse[y, x]
                near = inverse[y + dy, x + dx]
                # Fit inverse z = a + b*u + c*v on the visible far-side patch.
                # u follows the occlusion normal, v follows its tangent.
                weight = su = sv = suu = svv = suv = sq = suq = svq = sqq = 0.0
                for u in range(-5, 1):
                    for v in range(-2, 3):
                        q = inverse[y + u * dy + v * dx, x + u * dx - v * dy]
                        if abs(q - far) > min(0.16 * far, 0.52 * (near - far)):
                            continue
                        w = 1 / (1 + abs(v) * 0.36 + abs(u) * 0.12)
                        weight += w
                        su += u * w
                        sv += v * w
                        suu += u * u * w
                        svv += v * v * w
                        suv += u * v * w
                        sq += q * w
                        suq += u * q * w
                        svq += v * q * w
                        sqq += q * q * w
                if weight < 6:
                    continue
                cuu, cvv, cuv = suu - su * su / weight, svv - sv * sv / weight, suv - su * sv / weight
                cuq, cvq = suq - su * sq / weight, svq - sv * sq / weight
                det = cuu * cvv - cuv * cuv
                if det < 1e-6:
                    continue
                b = (cuq * cvv - cvq * cuv) / det
                c = (cvq * cuu - cuq * cuv) / det
                a = (sq - b * su - c * sv) / weight
                error = sqq - sq * sq / weight - b * cuq - c * cvq
                if a <= 0 or abs(a - far) > 0.075 * far or error > weight * (0.023 * far)**2:
                    continue

                if normals is not None:
                    nu, nv, supported = _normal_slopes(normals, inverse, y, x, dy, dx, far, near, fx, fy, cx, cy)
                    if supported:
                        # Fit depth offset for the predicted orientation on the same visible support.
                        numerator = sq + nu * suq + nv * svq
                        denominator = weight + 2 * (nu * su + nv * sv + nu * nv * suv) + nu * nu * suu + nv * nv * svv
                        anchor = numerator / denominator
                        normal_error = sqq - anchor * numerator
                        tolerance = math.sqrt(max(0.0, error) / weight) + 0.008 * far
                        if abs(anchor - far) <= 0.075 * far and normal_error <= weight * tolerance**2:
                            a = 0.3 * a + 0.7 * anchor
                            b = 0.3 * b + 0.7 * anchor * nu

                reach = min(max_band, 2 + math.ceil(focal * baseline * max(0.0, near - a)))
                for u in range(-2, reach + 1):
                    iy, ix = y + dy * u, x + dx * u
                    if not (0 <= iy < height and 0 <= ix < width):
                        break
                    visible_z = depth[iy, ix]
                    if u <= 0:
                        if abs(inverse[iy, ix] - far) > 0.07 * far:
                            continue
                        candidate_z = 1.002 * visible_z
                    else:
                        q = a + max(-0.16 * a, min(0.16 * a, b * u))
                        candidate_z = 1 / q
                        if candidate_z <= visible_z * 1.008:
                            continue
                    if candidate_z >= rear[iy, ix]:
                        continue
                    rear[iy, ix] = candidate_z
                    if u <= 0:
                        texture[iy, ix] = rgb[iy, ix]
                    else:
                        # Limit texture borrowing to samples compatible with the far surface.
                        tex_offset = min(3, u // 2)
                        ty, tx = y - dy * tex_offset, x - dx * tex_offset
                        if abs(inverse[ty, tx] - far) > 0.05 * far:
                            ty, tx = y, x
                        texture[iy, ix] = rgb[ty, tx]
    return rear, texture


def planar_background(depth, rgb, camera, edge_log, baseline, max_band, normals=None):
    """Extrapolate a supported plane into a baseline-sized band behind each edge."""
    if baseline == 0 or max_band == 0:
        return np.full_like(depth, np.inf), np.zeros_like(rgb)
    rear, texture = _planar_background(np.ascontiguousarray(depth), np.ascontiguousarray(rgb),
                                       camera.fx, camera.fy, camera.cx, camera.cy,
                                       math.exp(edge_log), baseline, max_band, normals)
    empty = ~np.isfinite(rear)
    if not empty.all():
        distance, nearest = distance_transform_edt(empty, return_indices=True)
        gutter = empty & (distance <= 2)
        texture[gutter] = texture[nearest[0, gutter], nearest[1, gutter]]
    return rear, texture
