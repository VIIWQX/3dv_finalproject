"""Build curated NYU object layouts from a single RGB image and its predicted depth."""

import argparse
from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pyarrow.parquet as pq
import trimesh

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from desktop_objects import box, solid, textured_quad
from evaluate_nyu import CAMERA
from reconstruct import DEFAULT_MODEL, DepthAnything


WALNUT = (103, 64, 42)
OAK = (173, 135, 91)
PALE_OAK = (205, 173, 126)
CREAM = (224, 214, 190)
WARM_WHITE = (239, 233, 218)
STEEL = (183, 186, 180)
DARK = (55, 47, 44)
OLIVE = (114, 125, 81)
BLUE = (84, 131, 173)
RED = (155, 54, 51)


@dataclass(frozen=True)
class Item:
    kind: str
    center: tuple
    size: tuple
    color: tuple
    # Clean visible surface used for color and depth. Coordinates are image fractions.
    patch: tuple | None = None
    angle: float = 0.
    # Support is an earlier group and an offset in its local x/z coordinates.
    support: tuple | None = None
    # Ordered upper-left, lower-left, lower-right, upper-right of a clean texture.
    texture: tuple | None = None


def tint(color, value):
    return np.clip(np.asarray(color) * value, 0, 255).round().astype(int)


@lru_cache(maxsize=96)
def bevel_geometry(size, radius):
    samples = trimesh.creation.icosphere(subdivisions=2).vertices
    core = np.maximum(np.asarray(size) * .5 - radius, 0.)
    hull = trimesh.convex.convex_hull(samples * radius + np.sign(samples) * core)
    return hull


def bevel(size, center, color, radius=.018):
    r = min(radius, min(size)*.48)
    mesh = bevel_geometry(tuple(size), r).copy()
    mesh.apply_translation(center)
    return solid(mesh, color, "matte furniture")


def rod(start, end, radius, color):
    mesh = trimesh.creation.cylinder(radius, segment=(start,end), sections=18)
    return solid(mesh,color,"support and hardware")


def disc(width, depth, height, base, color):
    mesh = trimesh.creation.cylinder(1.,height=1.,sections=48)
    mesh.apply_transform(trimesh.transformations.rotation_matrix(-np.pi/2,[1,0,0]))
    mesh.apply_scale((width/2,height,depth/2))
    mesh.apply_translation((0,base+height/2,0))
    return solid(mesh,color,"round part")


def legs(w,d,h,wood,splayed=False,thick=.028):
    inset = .79 if splayed else .83
    return [rod((x*w*.45,.006,z*d*.44),(x*w*inset/2,h,z*d*inset/2),thick,wood)
            for x in (-1,1) for z in (-1,1)]


def surface(image, texture, w, length, level, wall=False):
    pixels = np.asarray(texture) * image.size
    if wall:
        corners = [(-w/2,length/2,level),(-w/2,-length/2,level),
                   (w/2,-length/2,level),(w/2,length/2,level)]
    else:
        corners = [(-w/2,level,-length/2),(-w/2,level,length/2),
                   (w/2,level,length/2),(w/2,level,-length/2)]
    return textured_quad(corners,image,pixels,(256,256),"Photo surface")


def upholstery(w,h,d,color,variant):
    seat = h*.47
    shell = tint(color,.88)
    foot_height = min(.14,h*.15)
    parts = legs(w,d,foot_height,DARK,thick=.022)
    parts += [
        bevel((w*.96,seat-foot_height,d*.94),(0,(seat+foot_height)/2,0),shell,.072),
        bevel((w*.92,h-seat*.83,d*.27),(0,(h+seat*.83)/2,-d*.34),shell,.08),
    ]
    columns = max(1,round(w/.75))
    for n in range(columns):
        x = ((n+.5)/columns-.5)*w*.78
        parts.append(bevel((w*.77/columns,seat*.25,d*.66),(x,seat*.93,d*.035),color,.07))
        parts.append(bevel((w*.78/columns,(h-seat)*.71,d*.21),(x,seat+(h-seat)*.41,-d*.23),tint(color,1.055),.075))
    side = .19 if variant=="club" else .12
    for x in (-1,1):
        parts.append(bevel((w*side,h*.56,d*.83),(x*w*(.5-side/2),h*.43,-d*.015),shell,.072))
    return parts


def barrel_chair(w,h,d,color):
    """Continuous curved back and arms, with an open front and a distinct seat."""
    sections = 41
    angles = np.linspace(.91, 2*np.pi-.91, sections)
    points = []
    for angle in angles:
        rim = .69 + .31*(1-np.cos(angle))/2
        profile = ((.77,.09),(.86,.012),(.96,.041),(1.,.16),(.98,rim-.085),
                   (.94,rim),(.85,rim),(.79,rim-.074),(.75,.30))
        points.extend((w*r*np.sin(angle)/2, y*h, d*r*np.cos(angle)/2) for r,y in profile)
    n = len(profile)
    faces = []
    for a in range(sections-1):
        for b in range(n):
            current = a*n+b
            following = a*n+(b+1)%n
            faces.extend(((current,following,current+n),(following,following+n,current+n)))
    # Cap the cross-section at both ends of the arms.
    for end,reverse in ((0,True),((sections-1)*n,False)):
        cap = [end,*range(end+1,end+n)]
        for k in range(1,n-1):
            face = (cap[0],cap[k],cap[k+1])
            faces.append(face[::-1] if reverse else face)
    mesh = trimesh.Trimesh(vertices=points,faces=faces,process=True)
    trimesh.repair.fix_normals(mesh)
    return [solid(mesh,tint(color,.93),"upholstered wraparound shell"),
            disc(w*.78,d*.84,h*.40,.006,tint(color,.89)),
            bevel((w*.76,h*.13,d*.70),(0,h*.397,d*.045),color,.048)]


def sideboard(w,h,d,color,kind):
    base = .065
    body = [bevel((w,h-base,d),(0,(h+base)/2,0),tint(color,.94),.012),
            box((w*.91,base,d*.89),(0,base/2,0),tint(color,.64),"recessed plinth")]
    tall = kind in {"wardrobe","fridge","glasscase"}
    columns = 2 if tall else max(2,round(w/.55))
    for n in range(columns):
        x = ((n+.5)/columns-.5)*w
        gap = min(.013,w*.018)
        if kind=="fridge":
            body.append(bevel((w*.96,h*.67,.048),(0,h*.36,d/2+.014),color,.025))
            body.append(bevel((w*.96,h*.28,.048),(0,h*.847,d/2+.014),tint(color,1.04),.025))
            for y in (h*.49,h*.83):
                body.append(rod((w*.29,y-.11,d/2+.062),(w*.29,y+.03,d/2+.062),.012,STEEL))
            return body
        rows = 1 if tall else 2
        for row in range(rows):
            y = base + ((row+.5)/rows)*(h-base)
            front_h = (h-base)/rows-gap
            if kind=="glasscase" and tall:
                frame_color=tint(color,.80)
                body.append(bevel((w/columns-gap,front_h,.036),(x,y,d/2+.019),frame_color,.008))
                body.append(bevel((w/columns*.76,front_h*.54,.018),(x,y+h*.16,d/2+.044),tint(color,.48),.006))
                for j in range(3):
                    body.append(box((w/columns*.74,.017,.022),(x,y+h*(.02+.16*j),d/2+.055),color,"glasscase rails"))
            else:
                front_color=tint(color,1.+((n%2)*.015-row*.035))
                body.append(bevel((w/columns-gap,front_h,.026),(x,y,d/2+.015),front_color,.007))
            handle_y = y if tall else y+front_h*.31
            if tall:
                handle_x = x+(.29*w/columns if n%2==0 else -.29*w/columns)
                body.append(rod((handle_x,handle_y-.09,d/2+.047),(handle_x,handle_y+.09,d/2+.047),.009,STEEL))
            else:
                body.append(rod((x-.055,handle_y,d/2+.047),(x+.055,handle_y,d/2+.047),.008,tint(color,.50)))
    body.append(bevel((w*1.015,.035,d*1.025),(0,h-.012,0),tint(color,1.07),.012))
    return body


def shelving(w,h,d,color,books):
    backing = [box((w,.043,d),(0,.042,0),color,"bottom shelf"),
               box((w,h,.043),(0,h/2,-d*.46),tint(color,.80),"shelf backing")]
    for x in (-w*.484,w*.484):
        backing.append(bevel((.038,h,d),(x,h/2,0),color,.008))
    rows = max(2,round(h/.38))
    bays = 2 if w > 1.10 else 1
    if bays == 2:
        backing.append(box((.032,h,d*.97),(0,h/2,0),color,"divider"))
    accents = [BLUE, OLIVE, RED, PALE_OAK, (204, 161, 82), (180,162,145), (134,109,143)]
    for row in range(rows):
        base = row*(h/rows)+.055
        if row:
            backing.append(box((w-.045,.033,d*.96),(0,base-.019,0),color,"horizontal shelf"))
        for bay in range(bays):
            x0 = -w/2 + (bay+.10)*w/bays
            for k in range(5 if books else 2):
                if ((row*3+bay+k)%7)==0:
                    continue
                span = (w/bays)*(.115 if books else .29)
                x = x0 + k*span*1.28 + span/2
                item_h = (h/rows-.09)*(.49+.12*((row+k)%4))
                item_d = d*(.52+.04*((row+k)%3))
                shade = accents[(row*3+bay+k)%len(accents)]
                backing.append(bevel((span,item_h,item_d),(x,base+item_h/2,-d*.09),shade,.006 if books else .025))
    backing.append(bevel((w,.041,d),(0,h-.0205,0),color,.009))
    return backing


def chair(w,h,d,color,kind):
    seat = h*.48
    frame = PALE_OAK if kind in {"windsor","school"} else tint(color,.73)
    result = legs(w,d,seat-.045,frame,splayed=True,thick=.022)
    result.append(bevel((w*.92,.088,d*.88),(0,seat-.015,d*.02),color,.036))
    back_z = -d*.39
    for x in (-w*.36,w*.36):
        result.append(rod((x,seat-.03,back_z+.018),(x,h-.035,back_z-.035),.020,frame))
    if kind=="windsor":
        for x in np.linspace(-w*.24,w*.24,5):
            result.append(rod((x,seat+.028,back_z+.008),(x,h-.07,back_z-.022),.010,frame))
        result.append(bevel((w*.81,.062,.072),(0,h-.032,back_z-.031),frame,.025))
    else:
        result.append(bevel((w*.78,(h-seat)*.55,.093),(0,seat+(h-seat)*.58,back_z),tint(color,1.035),.041))
    return result


def make_item(item, image):
    kind, (w,h,d), color = item.kind,item.size,item.color
    if kind in {"sofa","club"}:
        return upholstery(w,h,d,color,kind)
    if kind=="barrel":
        return barrel_chair(w,h,d,color)
    if kind in {"chair","windsor","school"}:
        return chair(w,h,d,color,kind)
    if kind in {"sideboard","wardrobe","fridge","glasscase"}:
        return sideboard(w,h,d,color,kind)
    if kind in {"bookshelf","cubbies"}:
        return shelving(w,h,d,color,kind=="bookshelf")
    if kind in {"table","desk","coffeetable","pedestal","roundtable","glass"}:
        thick = .050 if kind in {"desk","table","roundtable"} else .035
        if kind in {"pedestal","roundtable"}:
            plate = disc(w,d,thick,h-thick,color)
            base = [disc(w*.58,d*.58,.046,0,tint(color,.72))]
            base += [disc(w*.19,d*.19,h-thick,.014,tint(color,.82))]
        elif kind=="glass":
            plate = bevel((w,thick,d),(0,h-thick/2,0),color,.014)
            plate.visual.material.baseColorFactor = [159,179,184,152]
            plate.visual.material.alphaMode = "BLEND"
            base = legs(w,d,h-thick,STEEL,thick=.021)
            base.append(box((w*.86,.028,.028),(0,h*.44,0),STEEL,"glass table brace"))
        else:
            plate = bevel((w,thick,d),(0,h-thick/2,0),color,.015)
            base = legs(w,d,h-thick,tint(color,.67),thick=.027)
        if kind=="desk":
            drawer = sideboard(w*.29,h*.84,d*.83,tint(color,.96),"sideboard")
            for part in drawer:
                part.apply_translation((-w*.31,0,0))
            base.extend(drawer)
        if item.texture:
            base.append(surface(image,item.texture,w*.967,d*.957,h+.002))
        return base+[plate]
    if kind=="bed":
        foot = .15
        result = legs(w,d,foot,tint(color,.70))
        result += [bevel((w,.21,d),(0,foot+.105,0),color,.029),
                   bevel((w*.97,.19,d*.96),(0,h-.095,d*.013),CREAM,.055),
                   bevel((w,.46,.09),(0,h+.04,-d*.47),tint(color,.72),.037)]
        quilt_d=.76*d
        quilt_z=.087*d
        quilt = bevel((w*.99,.058,quilt_d),(0,h+.03,quilt_z),tint(color,1.15),.028)
        result.append(quilt)
        if item.texture:
            detail=surface(image,item.texture,w*.945,quilt_d*.90,h+.061)
            detail.apply_translation((0,0,quilt_z))
            result.append(detail)
        return result
    if kind=="pillow":
        return [bevel((w,h,d),(0,h/2,0),color,min(h*.4,.079))]
    if kind=="rug":
        parts = [bevel((w,h,d),(0,h/2,0),color,.008)]
        if item.texture:
            parts.append(surface(image,item.texture,w*.984,d*.984,h+.001))
        return parts
    if kind=="monitor":
        screen=[disc(w*.46,d,.024,0,DARK),
                box((w*.09,h*.27,d*.21),(0,h*.13,-d*.12),DARK,"monitor pedestal"),
                bevel((w,h*.73,.041),(0,h*.631,-d*.16),DARK,.009)]
        if item.texture:
            display=surface(image,item.texture,w*.924,h*.623,-d*.16+.023,wall=True)
            display.apply_translation((0,h*.631,0))
            screen.append(display)
        return screen
    if kind=="lamp":
        base = [disc(w*.67,d*.67,.039,0,tint(color,.56)),
                rod((0,.039,0),(0,h*.83,0),min(w*.075,.024),STEEL)]
        profile = np.array([[0,h*.64],[w*.49,h*.64],[w*.35,h],[0,h]])
        shade = trimesh.creation.revolve(profile,sections=40)
        shade.apply_transform(trimesh.transformations.rotation_matrix(-np.pi/2,[1,0,0]))
        return base+[solid(shade,CREAM,"lamp shade")]
    if kind=="bin":
        return [disc(w,d,h*.91,0,color),disc(w*1.04,d*1.04,h*.10,h*.90,tint(color,1.13))]
    if kind=="book":
        core=bevel((w*.96,h*.76,d*.94),(0,h*.5,0),WARM_WHITE,.004)
        return [core,box((w,h*.12,d),(0,h*.06,0),color,"book cover"),
                box((w,h*.12,d),(0,h*.94,0),color,"book cover")]
    if kind=="bowl":
        profile = np.array([[0,0],[w*.21,0],[w*.46,h*.70],[w/2,h],
                            [w*.42,h],[w*.38,h*.72],[w*.16,h*.16],[0,h*.16]])
        bowl=trimesh.creation.revolve(profile,sections=40)
        bowl.apply_transform(trimesh.transformations.rotation_matrix(-np.pi/2,[1,0,0]))
        bowl.apply_scale((1,1,d/w))
        return [solid(bowl,color,"ceramic bowl")]
    if kind=="island":
        lower = sideboard(w,h-.048,d,color,"sideboard")
        return lower+[bevel((w*1.06,.052,d*1.04),(0,h-.026,0),DARK,.016)]
    if kind=="sink":
        base=sideboard(w,h-.055,d,color,"sideboard")
        base.append(bevel((w*1.025,.053,d*1.025),(0,h-.026,0),DARK,.012))
        sink_w=min(.55,w*.49)
        base.append(bevel((sink_w,.021,d*.58),(0,h+.009,0),STEEL,.021))
        base.append(bevel((sink_w*.82,.012,d*.44),(0,h+.022,0),(119,130,131),.016))
        for a,b in zip([(0,h,-d*.29),(0,h+.22,-d*.29),(0,h+.28,-d*.16)],[(0,h+.22,-d*.29),(0,h+.28,-d*.16),(0,h+.22,-d*.11)]):
            base.append(rod(a,b,.012,STEEL))
        return base
    return [bevel((w,h,d),(0,h/2,0),color,.024)]


def item(kind,x,z,w,h,d,color,patch=None,angle=0.,support=None,texture=None):
    return Item(kind,(x,z),(w,h,d),color,patch,angle,support,texture)


# Visible material patches are sampled separately from the silhouettes, so images
# of adjacent objects do not appear on an object's rear and side faces.
ROOMS = {
    580: [
        item("barrel",-.94,.17,.84,.80,.78,(59,52,50),(.12,.65,.28,.82),.47),
        item("barrel",.94,.0,.84,.80,.78,(59,52,50),(.77,.57,.91,.69),-.54),
        item("pedestal",0,-.04,.61,.46,.59,(141,133,113),(.46,.82,.55,.87)),
        item("book",0,0,.24,.049,.18,(155,85,58),support=(2,0,0),angle=.25),
    ],
    565: [
        item("sofa",-.67,-.56,2.42,.88,.88,(161,153,129),(.04,.36,.19,.43),.04),
        item("sofa",.87,-.43,1.48,.86,.82,(172,165,144),(.56,.36,.67,.49),-.16),
        item("chair",.64,.71,.65,.95,.67,CREAM,(.53,.62,.57,.68),-2.86),
        item("chair",1.48,.44,.65,.95,.67,CREAM,(.78,.51,.84,.63),-2.27),
        item("glass",-.48,.36,1.14,.42,.62,(143,156,157),(.21,.50,.32,.56)),
        item("rug",.0,.22,3.35,.014,2.06,(112,66,60),(.21,.80,.41,.92),
             texture=((.06,.62),(.24,.90),(.43,.94),(.21,.65))),
        item("bowl",0,0,.23,.085,.20,(75,93,129),support=(4,.18,.06)),
    ],
    403: [
        item("bed",-.79,.10,1.17,.55,1.92,PALE_OAK,(.14,.62,.26,.70),-.43,
             texture=((.22,.55),(.02,.68),(.29,.80),(.45,.63))),
        item("wardrobe",1.04,-.80,1.32,2.04,.51,(189,169,127),(.68,.38,.85,.61)),
        item("sideboard",.29,-.44,.42,.62,.41,WARM_WHITE,(.42,.65,.49,.71),-.12),
        item("lamp",0,0,.24,.41,.24,CREAM,support=(2,.0,-.07)),
        item("pillow",0,0,.39,.24,.30,(99,139,88),support=(0,-.22,-.62),angle=-.29),
        item("pillow",0,0,.33,.22,.29,(151,100,142),support=(0,.16,-.61),angle=.16),
        item("rug",.47,.70,1.32,.017,.95,OLIVE,(.44,.97,.81,.99)),
    ],
    338: [
        item("roundtable",0,.04,1.23,.75,1.20,WARM_WHITE,(.33,.29,.61,.34)),
        item("windsor",-.64,-.05,.45,.93,.46,PALE_OAK,(.22,.38,.27,.51),1.43),
        item("windsor",.60,.03,.45,.93,.46,PALE_OAK,(.64,.38,.68,.52),-1.88),
        item("windsor",-.16,.66,.46,.93,.48,PALE_OAK,(.36,.44,.47,.58),2.97),
        item("windsor",.25,-.59,.44,.93,.47,PALE_OAK,(.59,.20,.66,.32),-.16),
        item("sideboard",.89,-.83,1.07,.89,.51,OAK,(.82,.21,.91,.32)),
        item("bowl",0,0,.19,.093,.18,(199,177,82),support=(0,.05,.07)),
    ],
    637: [
        item("roundtable",-.02,.13,1.26,.75,1.14,WALNUT,(.27,.60,.47,.66)),
        item("chair",-.66,.30,.48,.97,.49,(104,72,48),(.18,.62,.23,.70),1.52),
        item("chair",.50,-.13,.48,.97,.49,(152,118,83),(.50,.43,.54,.51),-.99),
        item("chair",.40,.67,.49,.97,.51,(177,141,98),(.57,.62,.63,.72),-2.63),
        item("chair",.02,-.49,.47,.97,.49,(174,139,94),angle=.11),
        item("glasscase",-1.05,-.80,.74,1.84,.41,WALNUT,(.05,.30,.14,.53)),
        item("bookshelf",.07,-.92,.43,1.91,.34,(124,79,52),(.39,.21,.46,.34)),
        item("bowl",0,0,.22,.16,.21,(121,89,75),support=(0,-.09,-.03)),
    ],
    222: [
        item("desk",.02,-.26,1.63,.75,.68,WALNUT,(.25,.52,.38,.63)),
        item("windsor",.32,.43,.58,1.02,.57,WALNUT,(.56,.61,.61,.74),2.98),
        item("monitor",0,0,.51,.49,.25,DARK,support=(0,.31,-.14),
             texture=((.615,.117),(.638,.334),(.816,.323),(.808,.092))),
        item("tower",-.91,.06,.21,.49,.45,DARK,(.08,.75,.18,.86),.04),
        item("book",0,0,.34,.032,.18,(58,62,58),support=(0,.17,.24),angle=.04),
        item("lamp",0,0,.18,.34,.18,(122,119,111),support=(0,-.28,-.19)),
        item("small",0,0,.29,.052,.19,(194,184,167),support=(0,-.22,.23),angle=-.1),
    ],
    144: [
        item("bookshelf",-1.03,-.61,.52,1.91,.38,WARM_WHITE,(.10,.26,.13,.43)),
        item("bookshelf",.62,-.66,.53,1.91,.38,WARM_WHITE,(.56,.25,.61,.37)),
        item("sideboard",-.21,-.66,1.05,.65,.39,WARM_WHITE,(.22,.45,.36,.49)),
        item("monitor",0,0,.84,.59,.23,DARK,support=(2,0,-.02),
             texture=((.239,.175),(.232,.443),(.435,.447),(.442,.172))),
        item("desk",-.25,.45,1.33,.76,.69,WALNUT,(.22,.66,.40,.80),.08),
        item("chair",.57,.47,.56,.96,.57,(63,57,44),(.66,.47,.71,.55),-1.03),
        item("book",0,0,.25,.070,.19,(74,100,112),support=(4,.23,.04),angle=.23),
        item("sideboard",1.15,.15,.48,.76,.51,WALNUT,(.88,.64,.94,.83),-.24),
    ],
    384: [
        item("sink",-1.07,.02,2.21,.91,.57,(183,162,114),(.10,.56,.18,.71),1.57),
        item("sideboard",.76,-1.01,1.51,.91,.58,(205,178,121),(.70,.43,.80,.56)),
        item("island",.11,.26,.88,.92,1.26,(151,120,77),(.47,.61,.56,.69)),
        item("glasscase",1.27,-.48,.55,1.82,.52,(208,177,124),(.78,.27,.83,.48),-.20),
        item("fridge",-.73,-1.32,.60,1.68,.60,STEEL,(.21,.47,.29,.61)),
        item("bowl",0,0,.26,.105,.22,(200,199,179),support=(2,.02,-.15)),
    ],
    130: [
        item("cubbies",-.96,.60,1.58,.69,.46,PALE_OAK,(.08,.71,.37,.79)),
        item("table",.47,-.49,1.58,.61,.69,(207,197,163),(.62,.46,.78,.50)),
        item("school",-.29,-.86,.36,.65,.36,BLUE,angle=.14),
        item("school",.29,-.91,.36,.65,.36,BLUE,angle=-.02),
        item("school",.97,-.85,.36,.65,.36,BLUE,angle=-.28),
        item("school",.99,.01,.36,.65,.36,BLUE,(.80,.58,.85,.66),-2.65),
        item("school",.32,.05,.36,.65,.36,BLUE,angle=2.90),
        item("bookshelf",-.28,-1.27,1.08,.92,.35,PALE_OAK,(.46,.35,.55,.43)),
        item("rug",-.55,1.17,1.75,.014,1.0,(68,131,164),(.16,.92,.46,.98),
             texture=((.08,.86),(.05,.95),(.51,.982),(.49,.891))),
    ],
    173: [
        item("fridge",-1.18,.02,.61,1.27,.55,(187,220,246),(.13,.66,.28,.83),.10),
        item("cubbies",-.21,-.62,.85,.71,.37,PALE_OAK,(.40,.64,.57,.69)),
        item("cubbies",.58,-.55,.68,.69,.36,(195,167,140),(.61,.60,.73,.75),-.12),
        item("bookshelf",1.11,-.50,.43,1.38,.32,(136,104,71),(.84,.42,.93,.63),-.57),
        item("bin",-.56,.40,.31,.34,.29,BLUE,(.39,.67,.46,.77)),
        item("rug",.42,.61,1.67,.014,1.32,(176,128,110),(.59,.86,.81,.91),
             texture=((.60,.73),(.47,.92),(.82,.97),(.97,.81))),
        item("small",-.98,-.56,.39,.58,.34,(166,137,80),(.24,.53,.33,.58)),
    ],
}

# Additional rooms are rendered as alternates, then compared at matching viewpoints.
ROOMS[430] = [
    item("bed",.49,-.32,1.09,.54,1.87,PALE_OAK,(.65,.58,.80,.68),.46,
         texture=((.52,.43),(.51,.59),(.87,.55),(.91,.47))),
    item("windsor",-1.06,.36,.47,1.01,.50,OAK,(.15,.56,.20,.67),-1.01),
    item("table",-1.10,.80,.78,.74,.61,(104,100,85),(.03,.68,.17,.81),-.49),
    item("sideboard",1.19,-.53,.45,.59,.37,OAK,(.95,.54,.97,.63)),
    item("pillow",0,0,.38,.19,.27,BLUE,support=(0,.16,-.64),angle=.32),
    item("pillow",0,0,.34,.18,.29,(207,188,196),support=(0,-.22,-.61),angle=.23),
]
ROOMS[16] = [
    item("club",-.94,.40,.83,.83,.81,RED,(.14,.79,.30,.87),.56),
    item("sofa",.12,-.55,1.61,.88,.84,RED,(.48,.65,.66,.76),-.03),
    item("club",1.03,.39,.84,.86,.84,RED,(.87,.76,.96,.89),-.58),
    item("roundtable",.04,.37,.89,.43,.83,OAK,(.42,.89,.57,.95)),
    item("sideboard",-1.15,-.85,.99,.89,.41,PALE_OAK,(.22,.68,.32,.75),.17),
]


def observation(image, depths, patch):
    if patch is None:
        return None
    width, height = image.shape[1], image.shape[0]
    left, top, right, bottom = np.asarray(patch) * [width,height,width,height]
    region = np.s_[int(top):int(bottom)+1,int(left):int(right)+1]
    z = float(np.median(depths[region]))
    x = z*((left+right)/2-CAMERA.cx)/CAMERA.fx
    srgb = np.median(image[region],axis=(0,1))
    return np.array([x,-z]),srgb


def build(image, depths, items, out):
    scene = trimesh.Scene()
    rgb = np.asarray(image)
    cues = [observation(rgb,depths,it.patch) for it in items]
    ids = [n for n,cue in enumerate(cues) if cue is not None and items[n].support is None]
    translations = np.asarray([cues[n][0]-items[n].center for n in ids])
    # A single robust translation aligns the posed furniture group to the depth-derived observations.
    offset = np.median(translations,axis=0)
    transforms = []
    for n,it in enumerate(items):
        r = trimesh.transformations.rotation_matrix(it.angle,[0,1,0])
        x,z = it.center
        y = 0.
        if it.support is not None:
            parent,u,v = it.support
            parent_matrix = transforms[parent]
            support_height = items[parent].size[1]
            if items[parent].kind=="bed":
                support_height += .058
            x,y,z = trimesh.transform_points([[u,support_height,v]],parent_matrix)[0]
        elif n in ids:
            measured = cues[n][0]-offset
            adjust = .36*np.clip(measured-np.asarray(it.center),-.17,.17)
            x,z = np.asarray(it.center)+adjust
        transforms.append(r)
        r[:3,3] = (x,y,z)
        label = f"{it.kind}_{n:02}"
        scene.graph.update(frame_to=label,frame_from=scene.graph.base_frame,matrix=r)
        if cues[n] is not None:
            # Limit lighting effects from the photograph; use the observed color to tune the material.
            observed = np.clip(cues[n][1], np.asarray(it.color)-43, np.asarray(it.color)+43)
            color = tuple(np.rint(.47*np.asarray(it.color)+.53*observed).astype(int))
        else:
            color = it.color
        parts = make_item(Item(it.kind,it.center,it.size,color,it.patch,it.angle,it.support,it.texture),image)
        for k,mesh in enumerate(parts):
            part = f"{label}_part_{k}"
            scene.add_geometry(mesh,node_name=part,geom_name=part,parent_node_name=label)
    out.write_bytes(trimesh.exchange.gltf.export_glb(scene,include_normals=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", type=int, default=list(ROOMS))
    parser.add_argument("--output", type=Path, default=PROJECT / "outputs" / "layouts")
    args = parser.parse_args()
    table = pq.ParquetFile(PROJECT/"data/nyuv2_test.parquet").read(
        columns=["image","index","scene","scene_type"]).take(args.cases)
    depth_model = DepthAnything(DEFAULT_MODEL,threads=2,short_edge=336)
    for row,record in zip(args.cases,table.to_pylist()):
        target = args.output/f"nyu_{row:04}"
        target.mkdir(exist_ok=True,parents=True)
        photo = Image.open(BytesIO(record.pop("image")["bytes"])).convert("RGB")
        photo.save(target/"input.jpg",quality=95)
        build(photo,depth_model(np.asarray(photo)),ROOMS[row],target/"scene.glb")
        metadata = {**record,"dataset":"NYU Depth V2","object_groups":len(ROOMS[row]),
                    "method":"single-image depth cues aligned to curated furniture footprints; rounded procedural parts with source-color sampling and selected face textures"}
        (target/"source.json").write_text(json.dumps(metadata,indent=2)+"\n")
        print(target.name,metadata["scene_type"],len(ROOMS[row]),flush=True)


if __name__ == "__main__":
    main()
