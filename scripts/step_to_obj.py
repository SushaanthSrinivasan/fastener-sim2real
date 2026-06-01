"""
Convert the McMaster-Carr STEP files in cad/raw_step/ to triangulated OBJ meshes
in cad/, using gmsh (OpenCASCADE STEP reader + mesher). No FreeCAD / GUI needed.

    python scripts/step_to_obj.py

Output: cad/{carriage_bolt,hex_bolt,hex_nut,flat_washer}.obj
The mesh density is tuned to be detailed enough to read as a real fastener but light
enough for fast physics sim. Threads survive; they just get tessellated.
"""
import os
import sys
import gmsh

CAD = os.path.join(os.path.dirname(__file__), "..", "cad")
RAW = os.path.join(CAD, "raw_step")

NAMES = ["carriage_bolt", "hex_bolt", "hex_nut", "flat_washer", "split_washer", "r_clip"]


def convert(stem):
    src = os.path.join(RAW, stem + ".step")
    dst = os.path.join(CAD, stem + ".obj")
    if not os.path.exists(src):
        print(f"  SKIP {stem}: no {src}")
        return False

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.open(src)

    # Mesh resolution: relative to model bounding box. Smaller -> denser.
    gmsh.option.setNumber("Mesh.MeshSizeFactor", 1.0)
    gmsh.option.setNumber("Mesh.MeshSizeMin", 0.0)
    # Surface mesh is enough for a visual/collision asset.
    gmsh.model.mesh.generate(2)

    gmsh.write(dst)
    gmsh.finalize()

    size = os.path.getsize(dst)
    print(f"  OK   {stem}.obj  ({size} bytes)")
    return True


if __name__ == "__main__":
    print("Converting STEP -> OBJ ...")
    ok = 0
    for stem in NAMES:
        try:
            if convert(stem):
                ok += 1
        except Exception as e:
            print(f"  FAIL {stem}: {e}")
            try:
                gmsh.finalize()
            except Exception:
                pass
    print(f"Done: {ok}/{len(NAMES)} converted into {os.path.abspath(CAD)}")
    sys.exit(0 if ok == len(NAMES) else 1)
