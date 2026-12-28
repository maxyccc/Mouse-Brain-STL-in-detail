# Build Scripts & Reference Data

[Back to main README](../README.md)

These files are the original generation scripts and small reference manifests, kept for provenance and curiosity. They are not required to print either edition.

## What's here

- `mouse_brain_toy/` — initial 18-part base pipeline and its manifest.
- `mouse_brain_toy_grooved/` — surface-grooving and first histology-window builders.
- `mouse_brain_toy_smooth_printable/` — smoothing, final smooth plates, and showcase rendering.
- `mouse_brain_toy_magnetic/` — magnet layout solver, pocket cutter, and guide renderer.

## Can I rerun them?

Not from this repo alone. The scripts expect their original sibling working folders, raw Allen CCFv3 meshes, atlas caches, and generated intermediate STLs. The shared `build_atlas_inlays.py` helper and a dependency lock are also not part of this recovered source set. Paths still use the original `mouse_brain_toy*` folder names.

The scripts import NumPy, SciPy, scikit-image, Matplotlib, Manifold3D, and trimesh. Treat them as implementation notes for anyone reconstructing the pipeline; the files under [`smooth-printable/`](../smooth-printable/README.md) and [`magnetic/`](../magnetic/README.md) are the final deliverables.
