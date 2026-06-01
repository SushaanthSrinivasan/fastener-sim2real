import blenderproc as bproc
"""
Render ONE clean image per fastener type so you can manually inspect each mesh.
One part, centered, lit clearly with neutral light (no heavy color cast).

    blenderproc run scripts/preview_parts.py cad output_preview

Output: output_preview/coco_data/images/000000.jpg ... one per CATEGORIES entry,
in the dict order below. Check each looks like a real fastener.
"""
import argparse
import os
import glob
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("cad_dir")
parser.add_argument("output_dir")
parser.add_argument("--res", type=int, default=640)
args = parser.parse_args()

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


def find_mesh(stem):
    for ext in (".obj", ".ply", ".stl", ".fbx"):
        hits = glob.glob(os.path.join(args.cad_dir, stem + ext))
        if hits:
            return hits[0]
    raise FileNotFoundError(f"No mesh for '{stem}' in {args.cad_dir}")


plane = bproc.object.create_primitive("PLANE", scale=[1, 1, 1])
plane.set_cp("category_id", 0)
mat = plane.new_material("table")
mat.set_principled_shader_value("Base Color", [0.5, 0.5, 0.5, 1.0])
mat.set_principled_shader_value("Roughness", 0.7)

for loc, energy in [([0.4, -0.4, 0.6], 80), ([-0.4, 0.3, 0.5], 50), ([0.0, 0.5, 0.7], 40)]:
    light = bproc.types.Light()
    light.set_type("POINT")
    light.set_location(loc)
    light.set_energy(energy)
    light.set_color([1.0, 1.0, 1.0])

bproc.renderer.set_max_amount_of_samples(64)
bproc.renderer.enable_segmentation_output(map_by=["category_id", "instance", "name"])

print("[preview] order:", list(CATEGORIES.keys()))

for i, (stem, cat_id) in enumerate(CATEGORIES.items()):
    objs = bproc.loader.load_obj(find_mesh(stem))
    obj = objs[0]
    obj.set_cp("category_id", cat_id)
    obj.set_name(stem)
    bbox = obj.get_bound_box()
    extent = float(np.max(np.ptp(bbox, axis=0)))
    if extent > 0:
        obj.set_scale([0.03 / extent] * 3)
    # AUTO smooths curved surfaces, keeps sharp edges (gmsh OBJs have no normals)
    obj.set_shading_mode("AUTO", 30)
    obj.set_location([0, 0, 0.015])

    m = obj.get_materials()[0] if obj.get_materials() else obj.new_material("steel")
    m.set_principled_shader_value("Metallic", 0.95)
    m.set_principled_shader_value("Roughness", 0.3)
    m.set_principled_shader_value("Base Color", [0.6, 0.6, 0.6, 1.0])

    cam_loc = np.array([0.07, -0.07, 0.07])
    rot = bproc.camera.rotation_from_forward_vec(-cam_loc)
    bproc.utility.reset_keyframes()
    bproc.camera.add_camera_pose(bproc.math.build_transformation_mat(cam_loc, rot))

    data = bproc.renderer.render()
    bproc.writer.write_coco_annotations(
        os.path.join(args.output_dir, "coco_data"),
        instance_segmaps=data["instance_segmaps"],
        instance_attribute_maps=data["instance_attribute_maps"],
        colors=data["colors"],
        color_file_format="JPEG",
        append_to_existing_output=(i > 0),
    )
    print(f"[preview] {i}: {stem} -> image {i:06d}.jpg")
    obj.delete()

print(f"[preview] DONE — {len(CATEGORIES)} previews in {args.output_dir}/coco_data/images")
