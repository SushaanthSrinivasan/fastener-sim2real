import blenderproc as bproc
"""
One-time mesh cleanup for the gmsh-converted OBJs. gmsh tessellation leaves coincident
verts / overlapping faces (esp. on the bolt-head chamfer) that render as black patches
regardless of lighting. This loads each mesh in Blender, merges by distance, removes
degenerate faces, recalculates normals outward, and re-exports the OBJ WITH normals so
shading is correct everywhere.

    blenderproc run scripts/clean_meshes.py cad

Overwrites cad/<stem>.obj in place. Backups go to cad/raw_step/ (the STEPs) so this is safe.
"""
import argparse
import os
import glob
import bpy
import bmesh

parser = argparse.ArgumentParser()
parser.add_argument("cad_dir")
args = parser.parse_args()

STEMS = ["carriage_bolt", "hex_bolt", "hex_nut", "flat_washer", "split_washer", "r_clip"]

bproc.init()


def find_mesh(stem):
    for ext in (".obj", ".ply", ".stl", ".fbx"):
        hits = glob.glob(os.path.join(args.cad_dir, stem + ext))
        if hits:
            return hits[0]
    return None


def clean_one(stem):
    src = find_mesh(stem)
    if not src:
        print(f"  SKIP {stem}: not found")
        return False

    objs = bproc.loader.load_obj(src)
    obj = objs[0]
    me = obj.blender_obj.data

    bm = bmesh.new()
    bm.from_mesh(me)
    before_v, before_f = len(bm.verts), len(bm.faces)

    # 1) merge coincident vertices (root cause of some black chamfer faces)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    # 2) drop zero-area / degenerate faces left by the tessellator
    bmesh.ops.dissolve_degenerate(bm, dist=1e-5, edges=bm.edges)
    bm.to_mesh(me)
    bm.free()

    # 3) delete INTERIOR faces — gmsh meshes internal surfaces of the solid that sit
    #    behind the visible face and shadow it black. Blender's edit-mode operator
    #    selects faces whose every edge has >2 connected faces (i.e. internal).
    for o in bpy.data.objects:
        o.select_set(False)
    obj.blender_obj.select_set(True)
    bpy.context.view_layer.objects.active = obj.blender_obj
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="DESELECT")
    bpy.ops.mesh.select_interior_faces()
    bpy.ops.mesh.delete(type="FACE")
    # 4) recalc remaining face normals consistently outward
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.normals_make_consistent(inside=False)
    bpy.ops.object.mode_set(mode="OBJECT")

    me.update()
    after_v, after_f = len(me.vertices), len(me.polygons)

    # re-export OBJ in place, WITH normals (so shading is well-defined)
    dst = os.path.join(args.cad_dir, stem + ".obj")
    for o in bpy.data.objects:
        o.select_set(False)
    obj.blender_obj.select_set(True)
    bpy.context.view_layer.objects.active = obj.blender_obj
    bpy.ops.wm.obj_export(
        filepath=dst,
        export_selected_objects=True,
        export_normals=True,
        export_materials=False,
        export_triangulated_mesh=True,
    )
    print(f"  OK   {stem}: verts {before_v}->{after_v}, faces {before_f}->{after_f}")
    obj.delete()
    return True


print("Cleaning meshes ...")
ok = 0
for stem in STEMS:
    if clean_one(stem):
        ok += 1
print(f"Done: {ok}/{len(STEMS)} cleaned in {os.path.abspath(args.cad_dir)}")
