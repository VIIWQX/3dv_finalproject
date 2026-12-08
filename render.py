"""Render the exported triangles on CPU and write a phototextured GLB."""

from pathlib import Path
import subprocess

from imageio_ffmpeg import get_ffmpeg_exe
from numba import njit
import numpy as np
from PIL import Image
import trimesh


@njit(cache=True)
def rasterize(projected, faces, uv, texture, rgb, z_buffer, layer_buffer, layer_id):
    height, width = z_buffer.shape
    tex_height, tex_width = texture.shape[:2]
    for a, b, c in faces:
        x0, y0, z0 = projected[a]
        x1, y1, z1 = projected[b]
        x2, y2, z2 = projected[c]
        if min(z0, z1, z2) < 0.03:
            continue
        det = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(det) < 1e-7:
            continue
        left = max(0, int(np.ceil(min(x0, x1, x2) - 1e-5)))
        right = min(width - 1, int(np.floor(max(x0, x1, x2) + 1e-5)))
        top = max(0, int(np.ceil(min(y0, y1, y2) - 1e-5)))
        bottom = min(height - 1, int(np.floor(max(y0, y1, y2) + 1e-5)))
        for y in range(top, bottom + 1):
            for x in range(left, right + 1):
                w0 = ((y1 - y2) * (x - x2) + (x2 - x1) * (y - y2)) / det
                w1 = ((y2 - y0) * (x - x2) + (x0 - x2) * (y - y2)) / det
                w2 = 1 - w0 - w1
                if min(w0, w1, w2) < -1e-5:
                    continue
                p0, p1, p2 = w0 / z0, w1 / z1, w2 / z2
                z = 1 / (p0 + p1 + p2)
                if z >= z_buffer[y, x]:
                    continue
                u = (uv[a, 0] * p0 + uv[b, 0] * p1 + uv[c, 0] * p2) * z
                v = (uv[a, 1] * p0 + uv[b, 1] * p1 + uv[c, 1] * p2) * z
                u = min(tex_width - 1.0, max(0.0, u))
                v = min(tex_height - 1.0, max(0.0, v))
                ix, iy = int(u), int(v)
                ix1, iy1 = min(tex_width - 1, ix + 1), min(tex_height - 1, iy + 1)
                fu, fv = u - ix, v - iy
                for channel in range(3):
                    color_top = (1 - fu) * texture[iy, ix, channel] + fu * texture[iy, ix1, channel]
                    color_bottom = (1 - fu) * texture[iy1, ix, channel] + fu * texture[iy1, ix1, channel]
                    rgb[y, x, channel] = round((1 - fv) * color_top + fv * color_bottom)
                z_buffer[y, x] = z
                layer_buffer[y, x] = layer_id


def render(layers, camera, size, translation=(0, 0, 0), rotation=None):
    width, height = size
    rgb = np.full((height, width, 3), (19, 24, 32), dtype=np.uint8)
    z_buffer = np.full((height, width), np.inf, dtype=np.float32)
    layer_buffer = np.zeros((height, width), dtype=np.uint8)
    for index, layer in enumerate(layers, start=1):
        points = layer.vertices - np.asarray(translation, dtype=np.float32)
        if rotation is not None:
            points = points @ rotation
        x, y, z = points.T
        safe_z = np.maximum(z, 0.03)
        projected = np.column_stack((camera.fx * x / safe_z + camera.cx,
                                     camera.fy * y / safe_z + camera.cy, z)).astype(np.float32)
        rasterize(projected, layer.faces, layer.uv_pixels, layer.texture,
                  rgb, z_buffer, layer_buffer, index)
    return rgb, z_buffer, layer_buffer


def write_glb(path, layers, camera=None):
    scene = trimesh.Scene()
    names = ["Visible surfaces", "Estimated hidden background"]
    names.extend(f"Inpainted background {index}" for index in range(1, len(layers) - 1))
    for name, layer in zip(names, layers):
        if len(layer.faces) == 0:
            continue
        height, width = layer.texture.shape[:2]
        uv = (layer.uv_pixels + 0.5) / np.asarray([width, height])
        uv[:, 1] = 1 - uv[:, 1]  # Trimesh's UV origin is the lower left.
        material = trimesh.visual.material.PBRMaterial(
            name=name, baseColorTexture=Image.fromarray(layer.texture),
            metallicFactor=0.0, roughnessFactor=1.0, doubleSided=True,
        )
        mesh = trimesh.Trimesh(vertices=layer.vertices * [1, -1, -1], faces=layer.faces,
                               visual=trimesh.visual.TextureVisuals(uv=uv, material=material),
                               process=False)
        scene.add_geometry(mesh, geom_name=name, node_name=name)
    if not scene.geometry:
        raise ValueError("No valid triangles to export")
    if camera is not None:
        height, width = layers[0].texture.shape[:2]
        camera_layer = next(layer for layer in layers if len(layer.faces))
        scene.camera = trimesh.scene.cameras.Camera(name="Input camera", resolution=(width, height),
                                                      focal=(camera.fx, camera.fy), z_near=0.03, z_far=100)
        scene.camera_transform = np.eye(4)

    def mark_unlit(tree):
        tree.setdefault("extensionsUsed", []).append("KHR_materials_unlit")
        for material in tree["materials"]:
            material.setdefault("extensions", {})["KHR_materials_unlit"] = {}
        if camera is not None:
            input_camera = tree["cameras"][0]
            input_camera["perspective"]["aspectRatio"] = width / height
            input_camera["extras"] = {"fx": camera.fx, "fy": camera.fy, "cx": camera.cx, "cy": camera.cy,
                                      "resolution": [width, height],
                                      "focus_distance": float(np.median(camera_layer.vertices[:, 2]))}

    Path(path).write_bytes(trimesh.exchange.gltf.export_glb(scene, tree_postprocessor=mark_unlit))


def cropped(array, fraction=0.07):
    height, width = array.shape[:2]
    x, y = round(width * fraction), round(height * fraction)
    return array[y:height - y, x:width - x]


def write_video(path, frames, size, fps=24):
    width, height = size
    command = [get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
               "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{width}x{height}",
               "-framerate", str(fps), "-i", "-", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
               "-vcodec", "libx264", "-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
               str(path)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        try:
            for frame in frames:
                encoder.stdin.write(np.ascontiguousarray(frame).tobytes())
        finally:
            encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("FFmpeg did not encode the preview")
