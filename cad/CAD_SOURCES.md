# CAD / mesh sources for the 4 fastener classes

Drop 4 mesh files here, named **exactly** so the script's category map finds them:

```
cad/carriage_bolt.obj
cad/hex_bolt.obj
cad/hex_nut.obj
cad/flat_washer.obj
```

`.obj` is preferred (BlenderProc loads it cleanly). `.ply` / `.stl` / `.fbx` also work
(the loader falls back), but if a mesh misbehaves, re-export it as `.obj` from Blender/FreeCAD.

## Where to get them (free)

- **GrabCAD** (https://grabcad.com) — free login. Search "carriage bolt", "hex bolt",
  "hex nut", "flat washer". Tons of STEP/STL. Best variety.
- **TraceParts** (https://traceparts.com) — free CAD library; every standard fastener as
  STEP/STL. Good for ISO/DIN standard parts.
- **McMaster-Carr** (https://mcmaster.com) — every product page has a **CAD** dropdown →
  download STEP. Cleanest, real industrial geometry. (e.g. carriage bolts ~ series 90xxx.)
- **Thingiverse / free3d / CGTrader** — search for OBJ/STL directly if you want to skip CAD conversion.

## STEP -> OBJ (only if you grabbed STEP, since Blender can't import STEP)

1. Open the `.step`/`.stp` in **FreeCAD**.
2. Select the body in the model tree.
3. **File -> Export -> Mesh formats** -> choose **Wavefront OBJ (*.obj)**.
4. Save into `cad/` with the exact name above.

(Or: import STEP in FreeCAD, then `File -> Export` as STL; the script accepts STL too.)

## Sanity notes
- Units don't have to be perfect — the script auto-normalizes each part to ~3cm longest
  dimension. If a part looks wrong-sized in renders, tweak the `0.03` factor in `generate.py`.
- Keep meshes reasonably low-poly (a bolt with 100k tris is overkill and slows rendering).
  Decimate in Blender if needed.
- One clean mesh per class is enough to start. Later you can add variants (different sizes /
  thread pitches) per class to widen the synthetic distribution.
