# Magnetic Edition

[Back to main README](../README.md)

The take-apart build: the same smooth, grooved atlas brain, now with hidden magnet cavities and curved glue-in magnet pockets so it can pull itself back together.

![Magnetic assembly guide](magnet-assembly-guide.png)

## Magnets

You need **42 neodymium disc magnets, 6 × 3 mm**:

- **10 hidden print-pause magnets** in five flat-face pairs. Three pairs sit at the sagittal midline (Isocortex, CB, HB); two sit at the left coronal windows (MB, TH). Their 6.35 × 3.20 mm cavities run from Z = 0.80 to 4.00 mm, behind the 0.60 mm black inlay. On the applicable plates, add a slicer pause at Z = 4.00 mm, drop the magnets into their labeled cavities, and resume.
- **32 glued magnets** in 16 curved inter-lobe pairs, eight pairs per hemisphere. Their pockets are 6.25 mm in diameter and 3.25 mm deep.

Follow [`magnet-assembly-guide.png`](magnet-assembly-guide.png) for placement and [`magnet_plan.json`](magnet_plan.json) for exact pocket coordinates. Double-check polarity before gluing — a flipped magnet turns a neat puzzle into a tiny repelling problem.

> Neodymium magnets can pinch hard and are a serious hazard if swallowed. Keep them away from small children, pets, and anyone with an implanted medical device.

## Print files

`plates/` contains five 3MF files:

| File | What it is |
| --- | --- |
| [`plate_right_magnetic.3mf`](plates/plate_right_magnetic.3mf) | Right hemisphere, all regions. |
| [`plate_left_main_magnetic.3mf`](plates/plate_left_main_magnetic.3mf) | Left hemisphere without MB and TH. |
| [`plate_left_histology_3swap_magnetic.3mf`](plates/plate_left_histology_3swap_magnetic.3mf) | Left MB/TH with coronal windows, 3-swap black layout. |
| [`plate_left_histology_dual_face_magnetic.3mf`](plates/plate_left_histology_dual_face_magnetic.3mf) | Alternative left MB/TH window layout with black on both faces. |
| [`mouse_brain_magnetic_assembled.3mf`](plates/mouse_brain_magnetic_assembled.3mf) | Assembled full-brain reference model. |

For a complete brain, print the right plate, the left-main plate, and **one** histology plate. The histology options are alternatives. `stl/` holds the 30 main gray-body and black-inlay parts, pre-oriented flat on the build plate; use the 3MF plates for the histology variants.

The base smoothing, groove, and inlay details are shared with the [Smooth & Printable edition](../smooth-printable/README.md).
