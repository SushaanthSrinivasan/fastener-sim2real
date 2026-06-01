import blenderproc as bproc  # MUST be the first import (BlenderProc requirement)
"""
Synthetic fastener dataset generator (BlenderProc) for the ZeroLabel sim2real project.

Renders domain-randomized images of 6 fastener types from CAD meshes, with
auto-generated COCO annotations. Train a detector on this synthetic data, then
test on the REAL tanmai "Detection of fasteners" Universe dataset.

Distribution we're matching (tanmai real set):
  - parts on mostly DARK surfaces (black / dark wood), occasionally lighter
  - strong COLORED ambient lighting (purple / pink / magenta / green RGB-LED casts)
  - 1-few parts per frame, varied 6DOF poses, webcam low-ish angle
  - occasional cable/distractor at frame edge

Targets BlenderProc 2.7+.  RUN WITH:
    blenderproc run scripts/generate.py cad output --num_scenes 400 --imgs_per_scene 3

NOT `python generate.py` — BlenderProc wraps its own Blender. First run may need
minor API tweaks per your installed version; we iterate from the traceback.
"""

import argparse
import os
import glob
import random
import numpy as np
import bpy  # for procedural background textures (node tree access)
import json
from collections import Counter

# ------------------------------------------------------------------ args
parser = argparse.ArgumentParser()
parser.add_argument("cad_dir", help="dir containing the 6 fastener meshes (.obj preferred)")
parser.add_argument("output_dir", help="where rendered images + coco_annotations.json go")
parser.add_argument("--num_scenes", type=int, default=400,
                    help="physics drops; each yields --imgs_per_scene images")
parser.add_argument("--imgs_per_scene", type=int, default=3,
                    help="camera angles rendered per physics scene (cheap variety)")
parser.add_argument("--max_parts", type=int, default=4, help="max fasteners per scene")
parser.add_argument("--res", type=int, default=640, help="render resolution (square)")
args = parser.parse_args()

# COCO category_id must be >=1 (0 = background). File stem must match a key here.
CATEGORIES = {
    "carriage_bolt": 1,
    "hex_bolt": 2,
    "hex_nut": 3,
    "flat_washer": 4,
    "split_washer": 5,
    "r_clip": 6,
}

bproc.init()
bproc.camera.set_resolution(args.res, args.res)

# ------------------------------------------------------------------ load templates
def find_mesh(stem):
    for ext in (".obj", ".ply", ".stl", ".fbx"):
        hits = glob.glob(os.path.join(args.cad_dir, stem + ext))
        if hits:
            return hits[0]
    raise FileNotFoundError(f"No mesh for '{stem}' in {args.cad_dir} (looked for .obj/.ply/.stl/.fbx)")

templates = []
for stem, cat_id in CATEGORIES.items():
    objs = bproc.loader.load_obj(find_mesh(stem))
    obj = objs[0]
    obj.set_cp("category_id", cat_id)
    obj.set_name(stem)
    # Normalize so the longest dimension is ~3cm (tune per your meshes' units).
    bbox = obj.get_bound_box()
    extent = float(np.max(np.ptp(bbox, axis=0)))
    if extent > 0:
        obj.set_scale([0.03 / extent] * 3)
    # gmsh exports flat-triangulated meshes with no normals -> faceted look up close.
    # AUTO shading smooths curved surfaces (shank, threads, dome) while keeping edges
    # below the angle threshold sharp (hex flats, washer rim).
    obj.set_shading_mode("AUTO", 30)
    obj.hide(True)  # template stays hidden; we duplicate per scene
    templates.append(obj)

# ------------------------------------------------------------------ static stage: table plane
plane = bproc.object.create_primitive("PLANE", scale=[1, 1, 1])
plane.set_cp("category_id", 0)
plane.enable_rigidbody(active=False, collision_shape="BOX")

def _plane_nodetree():
    """Get the plane material's node tree + principled BSDF, clearing old texture nodes."""
    mat = plane.get_materials()[0] if plane.get_materials() else plane.new_material("table")
    nt = mat.blender_obj.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    for n in list(nt.nodes):
        if n.type not in ("BSDF_PRINCIPLED", "OUTPUT_MATERIAL"):
            nt.nodes.remove(n)
    return nt, bsdf


def _rand_color(lo, hi, warm=True):
    v = random.uniform(lo, hi)
    if warm:  # faint warm/cool tint like real wood / paper
        return [v, v * random.uniform(0.82, 1.0), v * random.uniform(0.7, 1.0), 1.0]
    return [v, v, v, 1.0]


# Real surface-texture images dropped in textures/ get used at random (best realism).
# Any .jpg/.png/.jpeg works — wood tabletops, desks, walls, paper, fabric.
TEXTURE_DIR = os.path.join(os.path.dirname(__file__), "..", "textures")
TEXTURE_FILES = []
for _ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.PNG", "*.JPEG"):
    TEXTURE_FILES += glob.glob(os.path.join(TEXTURE_DIR, _ext))


def _apply_image_texture(nt, bsdf):
    """Map a random real photo onto the plane: TexCoord -> Mapping -> Image -> Base Color.
    Randomized rotation/scale/offset so one image yields many varied backgrounds."""
    path = random.choice(TEXTURE_FILES)
    img = bpy.data.images.load(path, check_existing=True)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.inputs["Rotation"].default_value[2] = random.choice([0, 1.5708, 3.14159, 4.712]) \
        + random.uniform(-0.15, 0.15)
    s = random.uniform(0.6, 2.2)
    mapping.inputs["Scale"].default_value = (s, s, s)
    mapping.inputs["Location"].default_value = (random.uniform(0, 1), random.uniform(0, 1), 0)
    img_node = nt.nodes.new("ShaderNodeTexImage")
    img_node.image = img
    img_node.extension = "REPEAT"
    nt.links.new(tc.outputs["UV"], mapping.inputs["Vector"])
    nt.links.new(mapping.outputs["Vector"], img_node.inputs["Vector"])
    nt.links.new(img_node.outputs["Color"], bsdf.inputs["Base Color"])


def setup_plane_surface():
    """Pick a background surface that COVERS the real tanmai variety. Prefers a random
    REAL photo from textures/ when present; else procedural wood-grain / pale wall / plain."""
    nt, bsdf = _plane_nodetree()
    bsdf.inputs["Roughness"].default_value = random.uniform(0.3, 0.95)

    if TEXTURE_FILES and random.random() < 0.7:
        _apply_image_texture(nt, bsdf)
        return

    kind = random.choices(
        ["wood", "wall", "dark_plain", "gray_plain"],
        weights=[0.40, 0.25, 0.20, 0.15],
    )[0]

    if kind in ("dark_plain", "gray_plain"):
        lo, hi = (0.02, 0.16) if kind == "dark_plain" else (0.2, 0.85)
        bsdf.inputs["Base Color"].default_value = _rand_color(lo, hi)
        return

    tc = nt.nodes.new("ShaderNodeTexCoord")
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.inputs["Rotation"].default_value[2] = random.uniform(0, 3.14159)  # grain direction
    ramp = nt.nodes.new("ShaderNodeValToRGB")

    if kind == "wood":
        # Real wood = fine PARALLEL streaks, not rolling sine waves. Squash a Noise texture
        # hard on one axis so it stretches into directional grain lines.
        mapping.inputs["Scale"].default_value = (random.uniform(1.5, 4.0),
                                                 random.uniform(30.0, 70.0), 1.0)
        tex = nt.nodes.new("ShaderNodeTexNoise")
        tex.inputs["Scale"].default_value = random.uniform(3.0, 7.0)
        tex.inputs["Detail"].default_value = random.uniform(2.0, 6.0)
        tex.inputs["Roughness"].default_value = random.uniform(0.5, 0.8)
        dark = random.uniform(0.01, 0.12)
        light = dark + random.uniform(0.05, 0.22)
        ramp.color_ramp.elements[0].color = _rand_color(dark, dark + 0.001)
        ramp.color_ramp.elements[1].color = _rand_color(light, light + 0.001)
    else:  # wall / paper — pale, low-contrast, fine isotropic noise
        mapping.inputs["Scale"].default_value = (1.0, 1.0, 1.0)
        tex = nt.nodes.new("ShaderNodeTexNoise")
        tex.inputs["Scale"].default_value = random.uniform(8.0, 40.0)
        tex.inputs["Detail"].default_value = random.uniform(2.0, 8.0)
        base = random.uniform(0.55, 0.92)
        ramp.color_ramp.elements[0].color = _rand_color(base - 0.06, base - 0.05, warm=False)
        ramp.color_ramp.elements[1].color = _rand_color(base, base + 0.001, warm=False)

    nt.links.new(tc.outputs["Generated"], mapping.inputs["Vector"])
    nt.links.new(mapping.outputs["Vector"], tex.inputs["Vector"])
    nt.links.new(tex.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])

def randomize_steel(obj):
    # Real fasteners are METAL, not light-gray clay. Keep metallic high so they catch
    # specular highlights, and cover the spread from dark black-oxide / zinc through
    # bright bare steel. The earlier 0.55-0.9 base read as flat pale clay; widen darker
    # and let a chunk of parts be genuinely dark like the black-oxide hex bolts.
    mat = obj.get_materials()[0] if obj.get_materials() else obj.new_material("steel")
    mat.set_principled_shader_value("Metallic", random.uniform(0.9, 1.0))
    mat.set_principled_shader_value("Roughness", random.uniform(0.15, 0.55))
    if random.random() < 0.35:
        v = random.uniform(0.02, 0.12)   # dark black-oxide / blued finish
    else:
        v = random.uniform(0.25, 0.8)    # zinc / bare steel, slightly grayer than before
    mat.set_principled_shader_value("Base Color", [v, v, v, 1.0])

bproc.renderer.set_max_amount_of_samples(64)
bproc.renderer.enable_segmentation_output(map_by=["category_id", "instance", "name"])

total_images = 0  # written across all scenes

# ------------------------------------------------------------------ scene loop
for scene_i in range(args.num_scenes):
    # --- spawn a random handful of parts above the plane
    active = []
    n = random.randint(1, args.max_parts)
    for _ in range(n):
        tmpl = random.choice(templates)
        dup = tmpl.duplicate()
        dup.hide(False)
        dup.set_location([random.uniform(-0.12, 0.12),
                          random.uniform(-0.12, 0.12),
                          random.uniform(0.10, 0.30)])
        dup.set_rotation_euler([random.uniform(0, np.pi * 2) for _ in range(3)])
        dup.enable_rigidbody(active=True, collision_shape="CONVEX_HULL")
        randomize_steel(dup)
        active.append(dup)

    # --- drop them so they rest naturally (like parts on a table)
    bproc.object.simulate_physics_and_fix_final_poses(
        min_simulation_time=1.0, max_simulation_time=3.0, check_object_interval=0.5
    )

    setup_plane_surface()

    # --- exposure: real webcam shots range from dim to badly OVEREXPOSED (blown highlights).
    # Randomize the scene exposure each frame so the model sees both. Skewed bright because
    # most real webcam images are washed out.
    bpy.context.scene.view_settings.exposure = random.uniform(-0.4, 2.2)

    # --- lighting: 1-3 lamps. The real tanmai photos have strong COLORED casts
    # (purple / pink / magenta / green RGB-LED ambient), so ~half the lamps are
    # saturated colors, the rest neutral white. Domain randomization: if the model
    # has seen magenta-lit bolts in training, a magenta-lit real bolt is in-distribution.
    def random_light_color():
        if random.random() < 0.5:
            # saturated random hue (covers the purple/pink/green real lighting)
            c = [random.uniform(0.0, 1.0) for _ in range(3)]
            c[random.randint(0, 2)] = random.uniform(0.7, 1.0)  # push one channel high
            return c
        # neutral-ish white
        return [random.uniform(0.85, 1.0) for _ in range(3)]

    lights = []
    for _ in range(random.randint(1, 3)):
        light = bproc.types.Light()
        light.set_type(random.choice(["POINT", "POINT", "SUN"]))  # mostly point, some directional
        light.set_location([random.uniform(-0.6, 0.6),
                            random.uniform(-0.6, 0.6),
                            random.uniform(0.3, 1.0)])
        light.set_energy(random.uniform(15, 130))
        light.set_color(random_light_color())
        lights.append(light)

    # faint colored ambient (world) light too — the real scenes aren't pitch black in shadow
    bproc.renderer.set_world_background(
        [random.uniform(0.0, 0.15) for _ in range(3)], strength=random.uniform(0.1, 0.6))

    # --- camera: look at the parts from low-ish webcam angles
    poi = bproc.object.compute_poi(active)
    bproc.utility.reset_keyframes()
    for _ in range(args.imgs_per_scene):
        # spherical-ish placement, biased to lower elevations to mimic the webcam
        radius = random.uniform(0.25, 0.5)
        az = random.uniform(0, 2 * np.pi)
        el = random.uniform(np.deg2rad(20), np.deg2rad(75))
        cam_loc = poi + np.array([radius * np.cos(az) * np.cos(el),
                                  radius * np.sin(az) * np.cos(el),
                                  radius * np.sin(el)])
        rot = bproc.camera.rotation_from_forward_vec(poi - cam_loc,
                                                     inplane_rot=random.uniform(-0.2, 0.2))
        bproc.camera.add_camera_pose(bproc.math.build_transformation_mat(cam_loc, rot))

    # --- render (segmaps come from enable_segmentation_output, set once up top)
    data = bproc.renderer.render()

    # Write THIS scene's frames immediately with append. Each scene resets keyframes to
    # 0,1,..., so accumulating across scenes and writing once collides on file paths
    # (000000.jpg) and the CocoWriter dedupes by path -> only the last scene survives.
    # Per-scene append makes the writer offset image ids + filenames across calls.
    bproc.writer.write_coco_annotations(
        os.path.join(args.output_dir, "coco_data"),
        instance_segmaps=data["instance_segmaps"],
        instance_attribute_maps=data["instance_attribute_maps"],
        colors=data["colors"],
        color_file_format="JPEG",
        append_to_existing_output=(scene_i > 0),
    )
    total_images += len(data["colors"])

    # --- cleanup duplicates + lights for next scene
    for o in active:
        o.delete()
    for l in lights:
        l.delete()

    if (scene_i + 1) % 25 == 0:
        print(f"[generate] {scene_i + 1}/{args.num_scenes} scenes done "
              f"({total_images} images)")

# ------------------------------------------------------------------ canonicalize labels
# BlenderProc's CocoWriter names categories after the Blender INSTANCE name, so duplicates
# come out as "hex_nut.001", "hex_nut.002", ... — which would create phantom classes on
# upload. The category_id is reliable (it's our custom property), so rewrite the categories
# array from our canonical map keyed by id, and keep all 6 classes present.
coco_path = os.path.join(args.output_dir, "coco_data", "coco_annotations.json")
with open(coco_path) as f:
    coco = json.load(f)
id_to_name = {cid: name for name, cid in CATEGORIES.items()}
coco["categories"] = [
    {"id": cid, "name": name, "supercategory": "fastener"}
    for name, cid in CATEGORIES.items()
]
# sanity: every annotation's category_id must be in our map
bad = sorted({a["category_id"] for a in coco["annotations"]} - set(id_to_name))
if bad:
    raise SystemExit(f"[generate] ERROR: annotation category_ids {bad} not in CATEGORIES map")
with open(coco_path, "w") as f:
    json.dump(coco, f)

counts = Counter(a["category_id"] for a in coco["annotations"])
print(f"[generate] DONE — {len(coco['images'])} images "
      f"({total_images} rendered) written to {args.output_dir}/coco_data")
print("[generate] per-class annotation counts:")
for name, cid in CATEGORIES.items():
    print(f"    {cid} {name:<16} {counts.get(cid, 0)}")
