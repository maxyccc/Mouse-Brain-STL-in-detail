# Smooth & Printable Edition

[Back to main README](../README.md)

The display-friendly brain: smooth, watertight bodies with crisp surface grooves, black atlas inlays, and optional coronal histology windows in the left midbrain (MB) and thalamus (TH). It is also the base geometry for the magnetic edition.

## Print files

`plates/` contains five 3MF files:

| File | What it is |
| --- | --- |
| [`plate_right_smooth_atlas.3mf`](plates/plate_right_smooth_atlas.3mf) | Right hemisphere, all regions. |
| [`plate_left_main_smooth_atlas.3mf`](plates/plate_left_main_smooth_atlas.3mf) | Left hemisphere without MB and TH. |
| [`plate_left_histology_3swap.3mf`](plates/plate_left_histology_3swap.3mf) | Left MB/TH with coronal histology windows, 3-swap black layout. |
| [`plate_left_histology_dual_face_black.3mf`](plates/plate_left_histology_dual_face_black.3mf) | Alternative left MB/TH window layout with black on both faces. |
| [`mouse_brain_smooth_assembled.3mf`](plates/mouse_brain_smooth_assembled.3mf) | Assembled full-brain reference model. |

For a complete brain, print the right plate, the left-main plate, and **one** histology plate. The histology options are alternatives; do not print both as if they were additional parts.

`stl/` holds 34 individual gray-body and black-inlay STLs for the main parts, pre-oriented flat on the build plate. Use these for reprinting or rearranging pieces; the histology options live in their 3MF plates.

Preview images and final metadata are included too:

- [`smooth-edition-overview.png`](smooth-edition-overview.png)
- [`before-vs-after-smoothing.png`](before-vs-after-smoothing.png)
- [`smooth_edition_meta.json`](smooth_edition_meta.json) — inlay label positions, black inlay masses, and collision-audit stats.

## Print notes

- The main plates were packed for a 220 × 220 mm bed.
- Print gray bodies and black inlays on the multi-part plates; use the `3swap` or `dual_face_black` file name to pick the left MB/TH inlay style.
- Bodies keep 94–99% of atlas volume, with fragile dangling stalks removed and 0.35 mm clearance between parts.

Based on the Allen Mouse Brain CCFv3 atlas.
