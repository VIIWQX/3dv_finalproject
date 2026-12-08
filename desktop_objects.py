"""Fit a small set of textured 3D object primitives to the bundled TUM desk."""

from pathlib import Path

import numpy as np
from PIL import Image
import trimesh

from geometry import Camera
from scenegen_bridge import glb_camera


def unit(vector):
    return vector / np.linalg.norm(vector)


def rays(pixels, camera):
    x, y = np.asarray(pixels).T
    return np.column_stack(((x - camera.cx) / camera.fx, (y - camera.cy) / camera.fy, np.ones_like(x)))


def desk_frame(depth, camera):
    # Interior patches of the same tabletop, away from silhouettes and depth edges.
    windows = [(105, 292), (179, 316), (260, 321), (301, 340),
               (505, 311), (531, 359), (565, 377), (84, 332)]
    y, x = np.indices((18, 24))
    samples = np.concatenate([np.column_stack(((x + dx).ravel(), (y + dy).ravel())) for dx, dy in windows])
    z = depth[samples[:, 1], samples[:, 0]]
    valid = np.isfinite(z) & (z > 0)
    points = rays(samples[valid], camera) * z[valid, None]
    for _ in range(4):
        center = points.mean(axis=0)
        normal = np.linalg.svd(points - center, full_matrices=False)[2][-1]
        distances = np.abs((points - center) @ normal)
        points = points[distances < max(0.012, np.quantile(distances, 0.72))]
    up = -normal if normal[1] > 0 else normal
    right = unit(np.array([1., 0., 0.]) - up[0] * up)
    axes = np.column_stack((right, up, np.cross(right, up)))
    center_ray = rays([(342., 303.)], camera)[0]
    origin = center_ray * ((center @ up) / (center_ray @ up))
    return origin, axes


def linear_rgb(srgb):
    value = np.asarray(srgb) / 255.
    return np.rint(255 * np.where(value <= .04045, value / 12.92, ((value + .055) / 1.055) ** 2.4)).astype(np.uint8)


def material(color, name):
    return trimesh.visual.material.PBRMaterial(
        name=name, baseColorFactor=np.r_[linear_rgb(color), np.uint8(255)], metallicFactor=0., roughnessFactor=0.79)


def solid(mesh, color, name):
    mesh.visual = trimesh.visual.TextureVisuals(material=material(color, name))
    return mesh


def box(size, center, color, name):
    mesh = trimesh.creation.box(extents=size)
    mesh.apply_translation(center)
    return solid(mesh, color, name)


def profile_mesh(profile, name, palette):
    # Revolve around the glTF vertical axis. Color bands use radial position and height.
    mesh = trimesh.creation.revolve(profile, sections=64)
    mesh.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
    centers = mesh.triangles_center
    radius = np.linalg.norm(centers[:, [0, 2]], axis=1)
    colors = palette(radius, centers[:, 1], np.arctan2(centers[:, 2], centers[:, 0]))
    mesh.visual.face_colors = np.column_stack((linear_rgb(colors), np.full(len(colors), 255, dtype=np.uint8)))
    # Keep smooth surface normals in the exported cylindrical walls.
    mesh.vertex_normals = mesh.vertex_normals
    mesh.metadata["name"] = name
    return mesh


def textured_quad(corners, photo, photo_quad, texture_size, name):
    texture = photo.transform(texture_size, Image.Transform.QUAD, np.asarray(photo_quad).ravel(),
                              Image.Resampling.BICUBIC)
    finish = trimesh.visual.material.PBRMaterial(name=name, baseColorTexture=texture, metallicFactor=0.,
                                                 roughnessFactor=0.9, doubleSided=True)
    uv = np.array([[0, 1], [0, 0], [1, 0], [1, 1]])
    return trimesh.Trimesh(vertices=corners, faces=[[0, 1, 2], [0, 2, 3]],
                           visual=trimesh.visual.TextureVisuals(uv=uv, material=finish), process=False)


def handle(radius, height):
    angle = np.linspace(0, 2 * np.pi, 56, endpoint=False)
    cross = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    centers = np.column_stack((radius * 1.05 + radius * 0.49 * np.cos(angle),
                               height * 0.55 + height * 0.31 * np.sin(angle),
                               np.full(len(angle), radius * 0.04)))
    normal = np.column_stack((np.cos(angle), np.sin(angle), np.zeros(len(angle))))
    tube = radius * 0.135
    points = centers[:, None] + tube * (
        normal[:, None] * np.cos(cross)[None, :, None] + np.array([0., 0., 1.]) * np.sin(cross)[None, :, None])
    a = np.arange(points.shape[0] * points.shape[1]).reshape(points.shape[:2])
    b = np.roll(a, -1, axis=0)
    c = np.roll(a, -1, axis=1)
    d = np.roll(b, -1, axis=1)
    faces = np.concatenate((np.stack((a, b, c), axis=-1), np.stack((c, b, d), axis=-1))).reshape(-1, 3)
    mesh = trimesh.Trimesh(vertices=points.reshape(-1, 3), faces=faces)
    if mesh.volume < 0:
        mesh.invert()
    mesh.vertex_normals = mesh.vertex_normals
    return solid(mesh, [209, 204, 195], "Ceramic handle")


def make_desk(base, output):
    with Image.open(base / "input.jpg") as image:
        photo = image.convert("RGB")
    rgb = np.asarray(photo)
    depth = np.load(base / "depth_m.npy", allow_pickle=False)
    lens = glb_camera(base / "scene.glb")["extras"]
    camera = Camera(*(lens[key] for key in ("fx", "fy", "cx", "cy")))
    origin, axes = desk_frame(depth, camera)
    scene = trimesh.Scene()
    unlit_textures = {"Photo monitor face", "Photo keyboard face"}

    def plane_points(pixels, height=0., normal=axes[:, 1], center=origin):
        directions = rays(pixels, camera)
        return (directions * (((center @ normal) + height) / (directions @ normal))[:, None] - origin) @ axes

    def add_object(label, location, parts, angle=0.):
        transform = trimesh.transformations.rotation_matrix(angle, [0., 1., 0.])
        transform[:3, 3] = location
        scene.graph.update(frame_to=label, frame_from=scene.graph.base_frame, matrix=transform)
        for index, part in enumerate(parts):
            name = f"{label}_{index}"
            scene.add_geometry(part, node_name=name, geom_name=name, parent_node_name=label)

    # Bezel and screen colors come from the photograph. Side and back are fitted geometry.
    screen_center_px = [(313, 159)]
    screen_center = rays(screen_center_px, camera)[0] * np.median(depth[131:183, 266:358])
    upright_front = unit(-axes[:, 2] + 0.14 * axes[:, 0])
    monitor_quad = [(237, 97), (239, 221), (382, 226), (388, 99)]
    screen = plane_points(monitor_quad, normal=upright_front, center=screen_center)
    w = float(np.mean([np.linalg.norm(screen[0] - screen[3]), np.linalg.norm(screen[1] - screen[2])]))
    h = float(np.mean([np.linalg.norm(screen[0] - screen[1]), np.linalg.norm(screen[2] - screen[3])]))
    front = screen.mean(axis=0)
    # Restore the photographed clearance between the lower bezel and its foot.
    clearance = 19 * screen_center[2] / (camera.fy * abs(axes[1, 1]))
    front[1] = max(front[1], h / 2 + clearance)
    yaw = -0.14
    panel = textured_quad([(-w / 2, h / 2, 0.002), (-w / 2, -h / 2, 0.002),
                           (w / 2, -h / 2, 0.002), (w / 2, h / 2, 0.002)],
                          photo, monitor_quad, (512, 512), "Photo monitor face")
    shell_color = np.median(rgb[150:205, 238:242], axis=(0, 1)).astype(int).tolist()
    body = box([w, h, 0.036], [0, 0, -0.018], shell_color, "Monitor bezel")
    enclosure = box([w * 0.84, h * 0.78, 0.034], [0, 0, -0.041], [67, 69, 71], "Monitor rear shell")
    monitor_bottom = front[1] - h / 2
    stand_height = max(0.042, monitor_bottom + 0.045)
    stem = box([0.088, stand_height, 0.052], [0, stand_height / 2 - front[1], -0.050],
               [50, 50, 50], "Monitor stand")
    foot = trimesh.creation.cylinder(radius=0.086, height=0.016, sections=64)
    foot.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
    foot.apply_scale([1., 1., 0.80])
    foot.apply_translation([0, 0.008 - front[1], -0.047])
    add_object("monitor", front, [body, enclosure, stem, solid(foot, [128, 125, 124], "Monitor base"), panel], yaw)

    # Warp the observed keyboard top back onto a flat rectangle in the tabletop frame.
    key_quad = [(221, 257), (204, 291), (377, 309), (385, 269)]
    keys = plane_points(key_quad, 0.023)
    key_right = unit((keys[2] - keys[1]) + (keys[3] - keys[0]))
    key_width = np.mean([np.linalg.norm(keys[0] - keys[3]), np.linalg.norm(keys[1] - keys[2])])
    key_length = np.mean([np.linalg.norm(keys[0] - keys[1]), np.linalg.norm(keys[2] - keys[3])])
    half_w, half_l = key_width / 2, key_length / 2
    top = textured_quad([(-half_w, 0.024, -half_l), (-half_w, 0.024, half_l),
                         (half_w, 0.024, half_l), (half_w, 0.024, -half_l)],
                        photo, key_quad, (512, 256), "Photo keyboard face")
    key_location = keys.mean(axis=0)
    key_location[1] = 0
    add_object("keyboard", key_location, [
        box([key_width, 0.023, key_length], [0, 0.0115, 0], [68, 64, 62], "Keyboard casing"), top],
        np.arctan2(-key_right[2], key_right[0]))

    height = 0.115
    mouth_ray = rays([(465, 301)], camera)[0]
    mouth_z = ((origin @ axes[:, 1]) + height) / (mouth_ray @ axes[:, 1])
    radius = 20.0 * mouth_z / camera.fx
    mug_profile = np.array([(0, 0), (radius * .79, 0), (radius * .91, .012),
                            (radius, height * .95), (radius * .995, height),
                            (radius * .91, height), (radius * .88, height * .95),
                            (radius * .78, .017), (0, .017)])

    def ceramic(radius_rows, y, angle):
        tone = 0.91 + 0.09 * np.clip(y / height, 0, 1)
        interior = (radius_rows < radius * .89) & (y > .015)
        tone[interior] *= .76 + .15 * np.clip(y[interior] / height, 0, 1)
        return np.rint(tone[:, None] * [211, 205, 197]).astype(np.uint8)

    mug = profile_mesh(mug_profile, "Mug", ceramic)
    mug_center = plane_points([(465, 301)], height)[0]
    mug_center[1] = 0
    add_object("mug", mug_center, [mug, handle(radius, height)], -0.25)

    height = .046
    tape_center = plane_points([(574, 310)], height)[0]
    tape_center[1] = 0
    radius = 35.0 * float(np.median(depth[304:333, 566:596])) / camera.fx
    inner = radius * .63
    tape_profile = np.array([(inner, .003), (inner + .003, 0), (radius - .003, 0), (radius, .003),
                             (radius, height - .005), (radius - .005, height), (inner + .005, height),
                             (inner, height - .005), (inner, .003)])

    def tape_color(radius_rows, y, angle):
        tape_gray = np.tile([111, 115, 123], (len(y), 1))
        top = (y > height - .005) & (radius_rows > inner + .003)
        tape_gray[top] = [137, 140, 146]
        interior = radius_rows < (inner + .001)
        tape_gray[interior] = [149, 75, 66]
        tape_gray[interior & (np.cos(angle * 3.0) > 0.80)] = [109, 119, 132]
        return tape_gray.astype(np.uint8)

    add_object("tape", tape_center, [profile_mesh(tape_profile, "Tape roll", tape_color)])

    def mark_photographs(tree):
        tree.setdefault("extensionsUsed", []).append("KHR_materials_unlit")
        for item in tree["materials"]:
            if item.get("name") in unlit_textures:
                item.setdefault("extensions", {})["KHR_materials_unlit"] = {}
        matte = len(tree["materials"])
        tree["materials"].append({"name": "Matte ceramic and tape",
                                  "pbrMetallicRoughness": {"metallicFactor": 0, "roughnessFactor": .88}})
        for mesh in tree["meshes"]:
            for primitive in mesh["primitives"]:
                if "COLOR_0" in primitive["attributes"] and "material" not in primitive:
                    primitive["material"] = matte

    Path(output).write_bytes(trimesh.exchange.gltf.export_glb(scene, tree_postprocessor=mark_photographs))
