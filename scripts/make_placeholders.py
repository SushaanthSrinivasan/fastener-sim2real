"""
Generate 4 crude placeholder fastener meshes (pure Python, no deps) so the
BlenderProc pipeline can be smoke-tested BEFORE real CAD is downloaded.

These are NOT for the final dataset — they're distinct-enough primitive shapes
(hex prism, domed cylinder, etc.) to exercise load -> physics -> render -> COCO.
Swap in real meshes from cad/CAD_SOURCES.md when ready.

    python scripts/make_placeholders.py cad
"""
import argparse
import math
import os

p = argparse.ArgumentParser()
p.add_argument("out_dir", nargs="?", default="cad")
args = p.parse_args()
os.makedirs(args.out_dir, exist_ok=True)


def write_obj(path, verts, faces):
    with open(path, "w") as f:
        for v in verts:
            f.write(f"v {v[0]:.5f} {v[1]:.5f} {v[2]:.5f}\n")
        for face in faces:  # faces are 1-indexed lists of vertex ids
            f.write("f " + " ".join(str(i) for i in face) + "\n")


def ring(n, r, z):
    return [(r * math.cos(2 * math.pi * i / n), r * math.sin(2 * math.pi * i / n), z)
            for i in range(n)]


def prism(n, r, h):
    """Closed n-gon prism centered at origin, height h along z."""
    bot = ring(n, r, -h / 2)
    top = ring(n, r, h / 2)
    verts = bot + top
    faces = []
    # sides
    for i in range(n):
        j = (i + 1) % n
        faces.append([i + 1, j + 1, n + j + 1, n + i + 1])
    # caps (fan)
    faces.append([i + 1 for i in range(n)][::-1])            # bottom
    faces.append([n + i + 1 for i in range(n)])              # top
    return verts, faces


def annulus(n, r_out, r_in, h):
    """Flat washer: ring with a hole, height h."""
    bo, to = ring(n, r_out, -h / 2), ring(n, r_out, h / 2)
    bi, ti = ring(n, r_in, -h / 2), ring(n, r_in, h / 2)
    verts = bo + to + bi + ti
    O = 0
    TO = n
    I = 2 * n
    TI = 3 * n
    faces = []
    for i in range(n):
        j = (i + 1) % n
        faces.append([O + i + 1, O + j + 1, TO + j + 1, TO + i + 1])    # outer wall
        faces.append([I + j + 1, I + i + 1, TI + i + 1, TI + j + 1])    # inner wall
        faces.append([O + i + 1, I + i + 1, I + j + 1, O + j + 1])      # bottom ring
        faces.append([TO + i + 1, TO + j + 1, TI + j + 1, TI + i + 1])  # top ring
    return verts, faces


def merge(a, b):
    va, fa = a
    vb, fb = b
    off = len(va)
    return va + vb, fa + [[i + off for i in f] for f in fb]


def shift(mesh, dz):
    v, f = mesh
    return [(x, y, z + dz) for (x, y, z) in v], f


# --- hex_nut: hex prism with a hole (annulus-ish via hex outer not needed; use thick washer w/ hex feel)
hex_nut = annulus(6, 0.9, 0.45, 0.5)

# --- hex_bolt: hex head + cylindrical shank
hexhead = prism(6, 0.9, 0.4)
shank = prism(16, 0.35, 1.6)
hex_bolt = merge(shift(hexhead, 0.8), shift(shank, -0.4))

# --- carriage_bolt: domed head (low poly cone-ish) + square neck + shank
dome = prism(16, 0.85, 0.35)        # squat cylinder stands in for the dome
neck = prism(4, 0.55, 0.35)         # the signature SQUARE neck
cshank = prism(16, 0.35, 1.6)
carriage_bolt = merge(merge(shift(dome, 0.95), shift(neck, 0.55)), shift(cshank, -0.45))

# --- flat_washer: thin annulus
flat_washer = annulus(24, 1.0, 0.45, 0.12)

for name, mesh in [
    ("hex_nut", hex_nut),
    ("hex_bolt", hex_bolt),
    ("carriage_bolt", carriage_bolt),
    ("flat_washer", flat_washer),
]:
    path = os.path.join(args.out_dir, name + ".obj")
    write_obj(path, *mesh)
    print(f"wrote {path}  ({len(mesh[0])} verts, {len(mesh[1])} faces)")

print("\nPlaceholder meshes written. Run the generator to smoke-test the pipeline,")
print("then replace these with real CAD from cad/CAD_SOURCES.md.")
