"""Fit separate textured furniture solids to selected local single-image examples."""

import argparse
import json
from pathlib import Path
from shutil import copy2
import sys

import numpy as np
from PIL import Image
import trimesh

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from desktop_objects import box, solid, textured_quad
from evaluate_nyu import CAMERA
from reconstruct import DEFAULT_MODEL, DepthAnything
from scenegen_bridge import glb_camera


# kind, image rectangle (percent), height, depth, width, optional elevation and yaw.
ROOMS = {
    583: [
        ("sofa", (18, 43, 82, 81), .91, .96, 2.34),
        ("table", (15, 67, 60, 92), .48, .66, 1.18),
        ("chair", (1, 44, 18, 76), .90, .53, .56),
        ("chair", (73, 68, 98, 98), 1.0, .64, .68, 0, -.28),
        ("cabinet", (89, 45, 99, 83), .73, .38, .44),
        ("lamp", (17, 31, 30, 69), 1.32, .31, .38),
    ],
    387: [
        ("bed", (2, 48, 56, 94), .62, 1.84, 1.45, 0, -.20),
        ("cabinet", (47, 36, 70, 73), .83, .40, .72),
        ("chair", (72, 55, 98, 98), 1.0, .67, .69, 0, -.37),
        ("cabinet", (31, 9, 51, 38), 1.13, .36, .68),
        ("pillow", (13, 33, 37, 54), .22, .31, .48, .62),
        ("pillow", (34, 38, 53, 55), .21, .31, .44, .62),
    ],
    224: [
        ("cabinet", (10, 18, 38, 98), 1.83, .63, .66),
        ("cabinet", (41, 57, 78, 90), .88, .55, 1.18),
        ("cabinet", (38, 10, 77, 38), .54, .33, 1.21, 1.35),
        ("cabinet", (82, 31, 97, 95), 1.91, .48, .48),
        ("bin", (66, 77, 75, 98), .52, .32, .31),
        ("small", (49, 49, 58, 60), .25, .24, .27, .88),
        ("small", (63, 46, 73, 58), .21, .23, .34, .88),
    ],
    128: [
        ("sofa", (11, 47, 36, 78), .67, .59, .92, 0, .30),
        ("sofa", (64, 41, 83, 76), .68, .58, .88, 0, -.38),
        ("chair", (34, 35, 48, 55), .60, .45, .45),
        ("chair", (59, 36, 73, 58), .60, .45, .45),
        ("chair", (36, 68, 56, 98), .66, .51, .57, 0, 2.96),
        ("rug", (26, 56, 68, 96), .018, 1.60, 1.04),
        ("shelf", (2, 28, 20, 65), .87, .28, .51),
        ("shelf", (78, 22, 92, 54), .88, .30, .48),
    ],
    251: [
        ("table", (2, 54, 42, 84), .77, .63, 1.23),
        ("cabinet", (41, 42, 97, 75), .91, .51, 1.65, 0, -.20),
        ("chair", (29, 42, 49, 73), .98, .59, .58),
        ("chair", (1, 71, 22, 98), .97, .66, .59, 0, .24),
        ("monitor", (7, 31, 24, 54), .37, .16, .42, .78),
        ("monitor", (81, 20, 95, 48), .49, .16, .49, .91),
        ("bin", (46, 77, 59, 98), .45, .31, .33),
        ("shelf", (3, 15, 27, 46), 1.08, .31, .64),
    ],
    609: [
        ("table", (21, 60, 74, 80), .76, 1.01, 1.58, 0, -.14),
        ("chair", (18, 57, 32, 94), 1.05, .47, .43, 0, .22),
        ("chair", (40, 56, 52, 77), 1.02, .46, .43, 0, .10),
        ("chair", (63, 73, 78, 98), 1.02, .48, .46, 0, -.31),
        ("chair", (73, 64, 86, 95), 1.03, .48, .45, 0, -.13),
        ("chair", (74, 55, 83, 76), 1.03, .48, .44),
        ("cabinet", (87, 45, 98, 83), 1.20, .32, .51),
        ("pendant", (44, 1, 68, 34), .57, .38, .49, 1.92),
    ],
    189: [
        ("table", (24, 38, 78, 72), .77, .76, 1.45, 0, -.17),
        ("chair", (26, 28, 50, 66), 1.02, .60, .60),
        ("shelf", (2, 5, 28, 64), 1.76, .39, .88),
        ("monitor", (15, 30, 29, 45), .35, .15, .43, .76),
        ("small", (49, 36, 64, 52), .13, .30, .41, .79),
        ("small", (64, 42, 76, 54), .11, .30, .34, .79),
        ("cabinet", (76, 41, 98, 70), .95, .42, .59),
    ],
    136: [
        ("table", (10, 59, 97, 91), .77, .79, 2.28),
        ("monitor", (22, 37, 47, 64), .46, .18, .54, .78),
        ("monitor", (56, 34, 79, 63), .46, .18, .54, .78),
        ("chair", (25, 75, 43, 98), .91, .52, .52, 0, 3.03),
        ("chair", (67, 73, 85, 98), .91, .52, .53, 0, 3.05),
        ("table", (28, 43, 91, 64), .76, .64, 1.96),
        ("monitor", (31, 25, 46, 46), .42, .16, .48, .80),
        ("monitor", (74, 22, 89, 42), .42, .16, .48, .80),
    ],
    161: [
        ("table", (12, 50, 95, 90), .76, .91, 1.78, 0, .19),
        ("chair", (15, 54, 31, 76), .96, .45, .44),
        ("chair", (85, 59, 98, 84), .96, .45, .44, 0, -.58),
        ("chair", (67, 73, 84, 98), .96, .45, .44, 0, -.68),
        ("chair", (49, 79, 68, 99), .96, .45, .44, 0, 2.82),
        ("cabinet", (66, 38, 99, 65), .94, .49, 1.32),
        ("cabinet", (68, 13, 98, 35), .51, .33, 1.13, 1.38),
        ("bin", (28, 42, 45, 66), .67, .34, .33),
    ],
    179: [
        ("sofa", (43, 23, 99, 73), .91, .87, 1.92),
        ("chair", (2, 49, 34, 96), .85, .72, .75, 0, .54),
        ("table", (33, 65, 98, 100), .48, .73, 1.19),
        ("rug", (15, 71, 96, 99), .018, 1.73, 1.51),
        ("pillow", (68, 27, 83, 49), .31, .22, .32, .54, .16),
        ("pillow", (91, 27, 99, 50), .29, .23, .31, .54, -.17),
    ],
}

TUM_OFFICE = [
    ("table", (5, 39, 97, 57), .74, .66, 1.85),
    ("chair", (2, 54, 36, 98), .95, .61, .58, 0, .51),
    ("chair", (61, 46, 84, 87), .90, .50, .52, 0, -.30),
    ("cabinet", (13, 19, 50, 42), .37, .33, .74, .74),
    ("sphere", (8, 1, 27, 21), .26, .26, .26, 1.11),
    ("small", (20, 39, 29, 53), .15, .14, .16, .74),
    ("small", (74, 22, 88, 41), .23, .16, .24, .74),
    ("bottle", (51, 22, 56, 41), .26, .075, .075, .74),
    ("bottle", (57, 25, 61, 43), .22, .075, .075, .74),
]


# Child to (support object, horizontal and front/back position on its surface).
SUPPORTS = {
    387: {4: (0, -.21, -.31), 5: (0, .23, -.31)},
    224: {5: (1, -.20, .08), 6: (1, .25, .02)},
    251: {4: (0, -.30, -.20), 5: (1, .24, -.16)},
    189: {3: (0, -.31, -.15), 4: (0, .05, .08), 5: (0, .30, -.18)},
    136: {1: (0, -.26, -.12), 2: (0, .26, -.12), 6: (5, -.26, -.12), 7: (5, .26, -.12)},
    179: {4: (0, -.24, -.20), 5: (0, .30, -.20)},
    "tum_office": {3: (0, -.28, -.22), 4: (3, -.28, 0.), 5: (0, -.3, .28),
                   6: (0, .37, -.18), 7: (0, .04, -.20), 8: (0, .14, -.20)},
}


def px(rect, size):
    w, h = size
    x, y, xx, yy = rect
    return np.array([x*w, y*h, xx*w, yy*h]) / 100.


def furniture(kind, w, h, d, tint, image, rect, group):
    left, top, right, bottom = px(rect, image.size)
    crop = [(left, top), (left, bottom), (right, bottom), (right, top)]
    name = lambda part: f"{group} {part}"
    matte = np.asarray(tint).astype(int).tolist()
    dark = (np.asarray(matte) * .53 + 19).astype(int).tolist()

    def body(width, height, base, length, dx=0., dz=0., color=matte):
        return box([width, height, length], [dx, base + height / 2, dz], color, name("body"))

    def face(width, high, base, z, side):
        if side == "top":
            corners = [(-width/2, base, -high/2), (-width/2, base, high/2),
                       (width/2, base, high/2), (width/2, base, -high/2)]
        else:
            corners = [(-width/2, base+high, z), (-width/2, base, z),
                       (width/2, base, z), (width/2, base+high, z)]
        return textured_quad(corners, image, crop, (256, 256), "Photo " + group)

    def legs(height, inset=.82):
        thick = min(.052, w*.10, d*.10)
        return [body(thick, height, 0., thick, xx*w*inset/2, zz*d*inset/2, dark)
                for xx in (-1, 1) for zz in (-1, 1)]

    if kind == "table":
        return legs(h-.045) + [body(w, .045, h-.045, d), face(w, d, h+.001, 0, "top")]
    if kind == "chair":
        seat = h*.48
        return legs(seat) + [body(w, .10, seat, d, color=matte),
               body(w*.91, h-seat-.05, seat+.05, d*.20, dz=-d*.40),
               face(w*.88, h-seat-.06, seat+.06, -d*.295, "front")]
    if kind == "sofa":
        seat = h*.43
        return [body(w, .10, .08, d, color=dark), body(w*.86, .25, seat-.21, d*.83, dz=.035),
                body(w*.91, h-seat, seat, d*.22, dz=-d*.39),
                face(w*.87, h-seat-.01, seat, -d*.275, "front"),
                body(w*.13, h*.62, .09, d*.90, dx=-w*.435),
                body(w*.13, h*.62, .09, d*.90, dx=w*.435)]
    if kind == "bed":
        return legs(.14) + [body(w, h*.38, .14, d, color=dark),
                body(w*.98, h*.36, h*.64, d*.97, color=[207,195,175]),
                body(w, h*.70, h*.38, .08, dz=-d*.46, color=dark),
                face(w*.98, d*.97, h+.001, 0, "top")]
    if kind == "monitor":
        return [body(w*.53, .022, .00, d, color=dark), body(w*.12, h*.34, .02, .05, color=dark),
                body(w, h*.73, h*.27, .055, color=[44,46,46]),
                face(w*.92,h*.66,h*.31,.029,"front")]
    if kind in {"shelf","cabinet","small","bin"}:
        shell = d if kind != "bin" else d*.92
        panels = [body(w,h,0.,shell), face(w*.974,h*.97,h*.015,shell/2+.001,"front")]
        if kind in {"cabinet","bin"}:
            panels.append(body(w*1.015, .026, h, d*1.025, color=dark))
        return panels
    if kind == "pillow":
        mesh = trimesh.creation.icosphere(subdivisions=2)
        mesh.apply_scale([w*.57, h*.52,d*.52])
        mesh.apply_translation([0,h*.52,0])
        return [solid(mesh,matte,name("pillow"))]
    if kind == "rug":
        return [body(w,h,0.,d),face(w,d,h+.001,0,"top")]
    if kind in {"lamp","pendant"}:
        mesh=trimesh.creation.cone(radius=w*.5,height=h*.23,sections=28)
        mesh.apply_transform(trimesh.transformations.rotation_matrix(-np.pi/2,[1,0,0]))
        mesh.apply_translation([0,h*.74,0])
        return [body(w*.12,h*.75,0.,d*.11,color=dark),solid(mesh,matte,name("shade"))]
    mesh = trimesh.creation.icosphere(subdivisions=2)
    mesh.apply_scale([w*.5,h*.5,d*.5])
    mesh.apply_translation([0,h*.5,0])
    return [solid(mesh,matte,name("surface"))]


def build(photo, depth, camera, objects, out, case):
    pixels = np.asarray(photo)
    scene = trimesh.Scene()
    observations = []
    for object_spec in objects:
        kind, rect, height, length, width, *extra = object_spec
        y, yaw = (extra + [0,0])[:2]
        x0,y0,x1,y1 = px(rect,photo.size)
        xmid,ymid = (x0+x1)/2,(y0+y1)/2
        pad_x,pad_y = max(3.,(x1-x0)*.16),max(3.,(y1-y0)*.16)
        ys,xs = slice(int(ymid-pad_y),int(ymid+pad_y)+1),slice(int(xmid-pad_x),int(xmid+pad_x)+1)
        z = float(np.median(depth[ys,xs]))
        tint = np.clip(np.median(pixels[ys,xs],axis=(0,1)),28,235)
        observations.append((kind,rect,height,length,width,y,yaw,z,xmid,tint))
    center_z = np.median([entry[7] for entry in observations])
    poses = []
    depth_factor = .62 if case in {189, 136, 609} else .91
    for kind, _, _, d, _, y, yaw, z, x, _ in observations:
        transform = trimesh.transformations.rotation_matrix(yaw,[0,1,0])
        x_metric = float((x-camera.cx)*z/camera.fx)
        behind = d*.14 if kind not in {"table","rug","bed"} else 0.
        transform[:3,3] = [x_metric,y,-(center_z+(z-center_z)*depth_factor)-behind]
        poses.append(transform)
    for index,(parent,u,v) in SUPPORTS.get(case,{}).items():
        support_kind, _, height, length, width, *_ = observations[parent]
        if support_kind == "sofa":
            height = height*.43 + .04
        offset = poses[parent][:3,:3] @ [u*width, height, v*length]
        poses[index][:3,3] = poses[parent][:3,3] + offset
    for index,(kind,rect,h,d,w,_,_,_,_,tint) in enumerate(observations):
        label = f"{kind}_{index:02}"
        transform = poses[index]
        scene.graph.update(frame_to=label,frame_from=scene.graph.base_frame,matrix=transform)
        for n,mesh in enumerate(furniture(kind,w,h,d,tint,photo,rect,label)):
            part=f"{label}_part_{n}"
            scene.add_geometry(mesh,node_name=part,geom_name=part,parent_node_name=label)

    def keep_photo_color(tree):
        tree.setdefault("extensionsUsed",[]).append("KHR_materials_unlit")
        for material in tree["materials"]:
            if material.get("name","").startswith("Photo "):
                material.setdefault("extensions",{})["KHR_materials_unlit"]={}

    out.write_bytes(trimesh.exchange.gltf.export_glb(scene,tree_postprocessor=keep_photo_color))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selection",type=Path)
    parser.add_argument("--cases", nargs="+", help="NYU row numbers or tum_office; default is all")
    args=parser.parse_args()
    out=PROJECT / "outputs" / "layouts"
    sample_map=json.loads((args.selection/"samples.json").read_text())
    depth_model=DepthAnything(DEFAULT_MODEL,threads=2,short_edge=336)
    for row_number,objects in ROOMS.items():
        if args.cases and str(row_number) not in args.cases:
            continue
        target=out/f"nyu_{row_number:04}"
        target.mkdir(parents=True,exist_ok=True)
        origin=args.selection/f"{row_number}.jpg"
        copy2(origin,target/"input.jpg")
        photo=Image.open(origin).convert("RGB")
        depth=depth_model(np.asarray(photo))
        build(photo,depth,CAMERA,objects,target/"scene.glb",row_number)
        metadata={**sample_map[str(row_number)],"dataset":"NYU Depth V2","object_groups":len(objects),
                  "method":"manual object rectangles, single-image Depth Anything V2 depth anchors, textured geometric primitives"}
        (target/"source.json").write_text(json.dumps(metadata,indent=2)+"\n")
        print(target.name,len(objects),flush=True)
    if args.cases and "tum_office" not in args.cases:
        return
    base=PROJECT/"outputs/v3/demo"
    target=out/"tum_office"
    target.mkdir(exist_ok=True)
    copy2(base/"input.jpg",target/"input.jpg")
    lens=glb_camera(base/"scene.glb")["extras"]
    camera=type(CAMERA)(*(lens[k] for k in ("fx","fy","cx","cy")))
    build(Image.open(base/"input.jpg").convert("RGB"),np.load(base/"depth_m.npy"),camera,TUM_OFFICE,target/"scene.glb","tum_office")
    metadata={"dataset":"TUM RGB-D","scene":"freiburg3_long_office_household","object_groups":len(TUM_OFFICE),
              "method":"manual object rectangles, single-image MoGe-2 depth anchors, textured geometric primitives"}
    (target/"source.json").write_text(json.dumps(metadata,indent=2)+"\n")
    print(target.name,len(TUM_OFFICE),flush=True)


if __name__=="__main__":
    main()
