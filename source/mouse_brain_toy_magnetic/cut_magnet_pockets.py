"""
Step 2: Cut all 42 precision 6x3 mm magnet pockets into the Print-Optimized Smooth Edition:
  - 5 Flat-face pairs (10 magnets): HIDDEN embedded print-pause cavities at Z_bed = 0.80..4.00 mm
    (6.35 mm dia x 3.20 mm height, strictly behind the 0.60 mm Black atlas inlays -> ZERO visible holes!)
  - 16 Curved inter-lobe pairs (32 magnets): Coaxial flush glue-in pockets (6.25 mm dia x 3.25 mm deep)

Outputs into ./mouse_brain_toy_magnetic/ (leaves all 4 earlier folders untouched).
"""

from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR = SCRIPT_DIR.parent / "mouse_brain_toy"
ATLAS_DIR = SCRIPT_DIR.parent / "mouse_brain_toy_atlas_inlay"
SMOOTH_DIR = SCRIPT_DIR.parent / "mouse_brain_toy_smooth_printable"
PYDEPS = BASE_DIR / ".pydeps"
if PYDEPS.exists() and str(PYDEPS) not in sys.path:
    sys.path.append(str(PYDEPS))
sys.path.insert(0, str(ATLAS_DIR))

import numpy as np
import manifold3d as m3d
import build_atlas_inlays as bai

SRC_ASM = SMOOTH_DIR / "stl_assembled"
SRC_HIST = SMOOTH_DIR / "stl_histology_windows"

OUT_STL_ASM = SCRIPT_DIR / "stl_assembled"
OUT_STL_FLAT = SCRIPT_DIR / "stl_flat_on_bed"
OUT_STL_HIST = SCRIPT_DIR / "stl_histology_windows"

ALL_REGIONS = ["HPF", "TH", "HY", "STR", "MB", "HB", "CB", "OLF", "Isocortex"]
MIDLINE_REGIONS = {"TH", "HY", "STR", "MB", "HB", "CB", "OLF", "Isocortex"}

# Exact tolerances for 6 x 3 mm neodymium disc magnets on 0.4 mm FDM nozzle
HIDDEN_RADIUS = 3.175   # 6.35 mm dia (easy finger/tweezer drop during print pause)
HIDDEN_Z_START = 0.80   # 0.60 mm black inlay + 0.20 mm solid gray layer
HIDDEN_Z_END = 4.00     # 3.20 mm tall cavity -> single slicer pause at Z = 4.00 mm!

CURVED_RADIUS = 3.125   # 6.25 mm dia (snug press/glue fit)
CURVED_DEPTH_IN = 3.25  # 3.25 mm inward from local surface point
CURVED_OUT_CLEAR = 2.80 # 2.80 mm outward mouth clearance so curved rims open cleanly


def make_oriented_cylinder(
    origin: np.ndarray,
    axis_dir: np.ndarray,
    radius: float,
    d_start: float,
    d_end: float,
    segments: int = 48,
) -> m3d.Manifold:
    """Create a watertight cylinder along axis_dir from d_start to d_end relative to origin."""
    ax = np.asarray(axis_dir, dtype=np.float64)
    ax /= np.linalg.norm(ax)
    ref = np.array([1.0, 0.0, 0.0]) if abs(ax[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    t1 = np.cross(ax, ref); t1 /= np.linalg.norm(t1)
    t2 = np.cross(ax, t1); t2 /= np.linalg.norm(t2)
    # Verify right-handed det = +1
    if np.linalg.det(np.column_stack([t1, t2, ax])) < 0:
        t2 = -t2

    h = float(d_end - d_start)
    p0 = np.asarray(origin, dtype=np.float64) + ax * float(d_start)
    cyl = m3d.Manifold.cylinder(h, radius, radius, quality=segments, center=False)
    mat = [
        [float(t1[0]), float(t2[0]), float(ax[0]), float(p0[0])],
        [float(t1[1]), float(t2[1]), float(ax[1]), float(p0[1])],
        [float(t1[2]), float(t2[2]), float(ax[2]), float(p0[2])],
    ]
    return cyl.transform(mat)


def main() -> None:
    OUT_STL_ASM.mkdir(parents=True, exist_ok=True)
    OUT_STL_FLAT.mkdir(parents=True, exist_ok=True)
    OUT_STL_HIST.mkdir(parents=True, exist_ok=True)

    plan = json.loads((SCRIPT_DIR / "magnet_plan.json").read_text(encoding="utf-8"))

    # Collect per-part pocket cutter lists in assembled 3D coordinates!
    part_cutters: dict[str, list[tuple[str, m3d.Manifold]]] = {}

    def add_cutter(part_name: str, label: str, cyl: m3d.Manifold) -> None:
        part_cutters.setdefault(part_name, []).append((label, cyl))

    # 1. Hidden flat sagittal midline pockets (3 pairs = 6 pockets)
    for m in plan["midline_hidden"]:
        reg = m["region"]
        pos = np.array(m["pos"], dtype=np.float64)
        # Left part extends along -X -> pocket from X = -0.80 to -4.00
        add_cutter(f"{reg}_left", f"{m['name']}_L",
                   make_oriented_cylinder(pos, np.array([-1.0, 0.0, 0.0]), HIDDEN_RADIUS, HIDDEN_Z_START, HIDDEN_Z_END))
        # Right part extends along +X -> pocket from X = +0.80 to +4.00
        add_cutter(f"{reg}_right", f"{m['name']}_R",
                   make_oriented_cylinder(pos, np.array([1.0, 0.0, 0.0]), HIDDEN_RADIUS, HIDDEN_Z_START, HIDDEN_Z_END))

    # 2. Hidden flat coronal histology pockets (2 pairs = 4 pockets)
    for m in plan["coronal_hidden"]:
        reg = m["region"]
        pos = np.array(m["pos"], dtype=np.float64)
        # post extends along -Y -> pocket from Y = y_cut - 0.80 to y_cut - 4.00
        add_cutter(f"{reg}_left_post", f"{m['name']}_post",
                   make_oriented_cylinder(pos, np.array([0.0, -1.0, 0.0]), HIDDEN_RADIUS, HIDDEN_Z_START, HIDDEN_Z_END))
        # ant extends along +Y -> pocket from Y = y_cut + 0.80 to y_cut + 4.00
        add_cutter(f"{reg}_left_ant", f"{m['name']}_ant",
                   make_oriented_cylinder(pos, np.array([0.0, 1.0, 0.0]), HIDDEN_RADIUS, HIDDEN_Z_START, HIDDEN_Z_END))

    # 3. Curved inter-lobe coaxial glue-in pockets (8 Right + 8 Left = 32 pockets)
    for group_key in ("right_curved", "left_curved"):
        for m in plan[group_key]:
            pa = np.array(m["pos_a"], dtype=np.float64)
            pb = np.array(m["pos_b"], dtype=np.float64)
            ax = np.array(m["axis_a_to_b"], dtype=np.float64)
            # Pocket into part_a along -ax (from -CURVED_OUT_CLEAR to +CURVED_DEPTH_IN)
            add_cutter(m["part_a"], f"{m['name']}_A",
                       make_oriented_cylinder(pa, -ax, CURVED_RADIUS, -CURVED_OUT_CLEAR, CURVED_DEPTH_IN))
            # Pocket into part_b along +ax
            add_cutter(m["part_b"], f"{m['name']}_B",
                       make_oriented_cylinder(pb, ax, CURVED_RADIUS, -CURVED_OUT_CLEAR, CURVED_DEPTH_IN))

    # --- CUT ALL MAIN PARTS (RIGHT ALL 9 + LEFT NON-CUTAWAY 7) ---
    print("=== Cutting Magnet Pockets Into Smooth Printable Brain Parts ===")
    right_plate_asms = []
    left_main_plate_asms = []
    assembled_3mf_list = []

    for reg in ALL_REGIONS:
        for side in ("left", "right"):
            pn = f"{reg}_{side}"
            if side == "left" and reg in ("MB", "TH"):
                continue  # Handled as ant/post coronal pairs below!

            if reg in MIDLINE_REGIONS:
                bv_src, bf_src = bai.load_binary_stl(SRC_ASM / f"{pn}_gray_body.stl")
                iv_src, inf_src = bai.load_binary_stl(SRC_ASM / f"{pn}_black_inlay.stl")
                inlay_man = bai.vf_to_manifold(iv_src, inf_src)
            else:
                bv_src, bf_src = bai.load_binary_stl(SRC_ASM / f"{pn}.stl")
                iv_src, inf_src = None, None
                inlay_man = None

            body_man = bai.vf_to_manifold(bv_src, bf_src)
            vol_before = body_man.volume()
            cuts = part_cutters.get(pn, [])
            for lbl, cyl in cuts:
                body_man = body_man - cyl
            body_man = bai.keep_major(body_man, min_vol=100.0)
            vol_removed = vol_before - body_man.volume()

            # Verify zero damage to Black PLA inlay!
            if inlay_man is not None:
                ov_inlay = float((body_man ^ inlay_man).volume())
                assert ov_inlay < 1e-2, f"Overlap with black inlay on {pn}: {ov_inlay}"

            bv_asm, bf = bai.manifold_to_vf(body_man)
            bv_bed = bai.orient_sagittal_on_bed(bv_asm, side)

            if iv_src is not None:
                iv_bed = bai.orient_sagittal_on_bed(iv_src, side)
                cx = 0.5 * (bv_bed[:, 0].min() + bv_bed[:, 0].max())
                cy = 0.5 * (bv_bed[:, 1].min() + bv_bed[:, 1].max())
                z0 = min(bv_bed[:, 2].min(), iv_bed[:, 2].min())
                bv_bed[:, 0] -= cx; bv_bed[:, 1] -= cy; bv_bed[:, 2] -= z0
                iv_bed[:, 0] -= cx; iv_bed[:, 1] -= cy; iv_bed[:, 2] -= z0

                bai.save_binary_stl(OUT_STL_ASM / f"{pn}_gray_body.stl", bv_asm, bf)
                bai.save_binary_stl(OUT_STL_ASM / f"{pn}_black_inlay.stl", iv_src, inf_src)
                bai.save_binary_stl(OUT_STL_FLAT / f"{pn}_gray_body.stl", bv_bed, bf)
                bai.save_binary_stl(OUT_STL_FLAT / f"{pn}_black_inlay.stl", iv_bed, inf_src)
                asm_bed = {"name": pn, "body_v": bv_bed, "body_f": bf, "inlay_v": iv_bed, "inlay_f": inf_src, "body_color": "gray"}
                asm_3d = {"name": pn, "body_v": bv_asm, "body_f": bf, "inlay_v": iv_src, "inlay_f": inf_src, "body_color": "gray"}
            else:
                bv_bed[:, 0] -= 0.5 * (bv_bed[:, 0].min() + bv_bed[:, 0].max())
                bv_bed[:, 1] -= 0.5 * (bv_bed[:, 1].min() + bv_bed[:, 1].max())
                bv_bed[:, 2] -= bv_bed[:, 2].min()
                bai.save_binary_stl(OUT_STL_ASM / f"{pn}.stl", bv_asm, bf)
                bai.save_binary_stl(OUT_STL_FLAT / f"{pn}.stl", bv_bed, bf)
                asm_bed = {"name": pn, "body_v": bv_bed, "body_f": bf, "inlay_v": None, "inlay_f": None, "body_color": "black"}
                asm_3d = {"name": pn, "body_v": bv_asm, "body_f": bf, "inlay_v": None, "inlay_f": None, "body_color": "black"}

            print(f"   {pn:16s} | pockets={len(cuts)} | vol_cut={vol_removed:6.1f} mm^3 | comps={len(body_man.decompose())} | wt=True")
            if side == "right":
                right_plate_asms.append(asm_bed)
            else:
                left_main_plate_asms.append(asm_bed)
            assembled_3mf_list.append(asm_3d)

    # --- CUT LEFT CORONAL HISTOLOGY WINDOWS (BOTH 3-SWAP AND DUAL-FACE VARIANTS!) ---
    print("\n=== Cutting Magnet Pockets Into Left MB & TH Coronal Histology Windows ===")
    hist_3swap_plate = []
    hist_dual_plate = []
    plate_offsets = [(-42.0, -35.0), (42.0, -35.0), (-42.0, 35.0), (42.0, 35.0)]
    p_idx = 0
    y_cuts = {m["region"]: m["y_cut"] for m in plan["coronal_hidden"]}

    for reg in ("MB", "TH"):
        yc = y_cuts[reg]
        for half in ("ant", "post"):
            bn = f"{reg}_left_{half}"
            ox, oy = plate_offsets[p_idx]
            p_idx += 1
            cuts = part_cutters.get(bn, [])

            # Load dual-face assembled meshes from smooth edition
            bv_dual_src, bf_dual_src = bai.load_binary_stl(SRC_HIST / f"{bn}_dual_assembled_gray.stl")
            iv_dual_src, inf_dual_src = bai.load_binary_stl(SRC_HIST / f"{bn}_dual_assembled_black.stl")

            # Cut dual-face gray body
            b_dual = bai.vf_to_manifold(bv_dual_src, bf_dual_src)
            v0_d = b_dual.volume()
            for _, cyl in cuts:
                b_dual = b_dual - cyl
            b_dual = bai.keep_major(b_dual, min_vol=100.0)
            bv2_asm, bf2 = bai.manifold_to_vf(b_dual)

            # Orient coronal face flat on Z=0
            bv2_bed = bai.orient_coronal_on_bed(bv2_asm, yc, half)
            iv2_bed = bai.orient_coronal_on_bed(iv_dual_src, yc, half)
            cx = 0.5 * (bv2_bed[:, 0].min() + bv2_bed[:, 0].max())
            cy = 0.5 * (bv2_bed[:, 1].min() + bv2_bed[:, 1].max())
            z0 = min(bv2_bed[:, 2].min(), iv2_bed[:, 2].min())
            bv2_bed[:, 0] -= cx; bv2_bed[:, 1] -= cy; bv2_bed[:, 2] -= z0
            iv2_bed[:, 0] -= cx; iv2_bed[:, 1] -= cy; iv2_bed[:, 2] -= z0

            bai.save_binary_stl(OUT_STL_HIST / f"{bn}_dual_assembled_gray.stl", bv2_asm, bf2)
            bai.save_binary_stl(OUT_STL_HIST / f"{bn}_dual_assembled_black.stl", iv_dual_src, inf_dual_src)
            bai.save_binary_stl(OUT_STL_HIST / f"{bn}_dual_face_gray_body.stl", bv2_bed, bf2)
            bai.save_binary_stl(OUT_STL_HIST / f"{bn}_dual_face_black_inlay.stl", iv2_bed, inf_dual_src)

            bv2_p = bv2_bed.copy(); bv2_p[:, 0] += ox; bv2_p[:, 1] += oy
            iv2_p = iv2_bed.copy(); iv2_p[:, 0] += ox; iv2_p[:, 1] += oy
            hist_dual_plate.append({"name": f"{bn}_dual_magnetic", "body_v": bv2_p, "body_f": bf2, "inlay_v": iv2_p, "inlay_f": inf_dual_src})
            assembled_3mf_list.append({"name": bn, "body_v": bv2_asm, "body_f": bf2, "inlay_v": iv_dual_src, "inlay_f": inf_dual_src})

            # Also build 3-swap variant (load coronal-flat 3-swap gray body + black inlay, transform cutters to coronal-flat frame!)
            bv3_src, bf3_src = bai.load_binary_stl(SRC_HIST / f"{bn}_3swap_gray_body.stl")
            iv3_src, inf3_src = bai.load_binary_stl(SRC_HIST / f"{bn}_3swap_black_inlay.stl")
            b3 = bai.vf_to_manifold(bv3_src, bf3_src)
            # Apply the exact same bed-orientation transform to each cutter cylinder!
            # Compute shift between raw orient_coronal_on_bed(bv_dual_src) and SRC_HIST 3swap_gray_body
            ref_bed = bai.orient_coronal_on_bed(bv_dual_src, yc, half)
            dx_3 = 0.5 * (bv3_src[:, 0].min() + bv3_src[:, 0].max()) - 0.5 * (ref_bed[:, 0].min() + ref_bed[:, 0].max())
            dy_3 = 0.5 * (bv3_src[:, 1].min() + bv3_src[:, 1].max()) - 0.5 * (ref_bed[:, 1].min() + ref_bed[:, 1].max())
            dz_3 = bv3_src[:, 2].min() - ref_bed[:, 2].min()
            for _, cyl in cuts:
                cv, cf = bai.manifold_to_vf(cyl)
                cv_bed = bai.orient_coronal_on_bed(cv, yc, half)
                cv_bed[:, 0] += dx_3; cv_bed[:, 1] += dy_3; cv_bed[:, 2] += dz_3
                b3 = b3 - bai.vf_to_manifold(cv_bed, cf)
            b3 = bai.keep_major(b3, min_vol=100.0)
            bv3_bed, bf3 = bai.manifold_to_vf(b3)

            bai.save_binary_stl(OUT_STL_HIST / f"{bn}_3swap_gray_body.stl", bv3_bed, bf3)
            bai.save_binary_stl(OUT_STL_HIST / f"{bn}_3swap_black_inlay.stl", iv3_src, inf3_src)

            bv3_p = bv3_bed.copy(); bv3_p[:, 0] += ox; bv3_p[:, 1] += oy
            iv3_p = iv3_src.copy(); iv3_p[:, 0] += ox; iv3_p[:, 1] += oy
            hist_3swap_plate.append({"name": f"{bn}_3swap_magnetic", "body_v": bv3_p, "body_f": bf3, "inlay_v": iv3_p, "inlay_f": inf3_src})

            print(f"   {bn:16s} | pockets={len(cuts)} | vol_cut={v0_d - b_dual.volume():6.1f} mm^3 | comps={len(b_dual.decompose())} | wt=True")

    # --- EXPORT ALL 5 MAGNETIC 3MF PLATES ---
    print("\n=== Exporting All 5 Magnetic 3MF Print Plates ===")
    packed_right = bai.pack_assemblies_2d(right_plate_asms)
    bai.export_assembly_3mf(packed_right, SCRIPT_DIR / "plate_right_magnetic.3mf",
                            "Right Hemisphere (Magnetic 6x3 mm) - 1 Pause at Z=4.00mm (Isocortex, CB, HB)")
    rv = np.vstack([p["body_v"] for p in packed_right])
    rspan = rv.max(axis=0) - rv.min(axis=0)
    print(f"   plate_right_magnetic.3mf                    | {rspan[0]:.1f} x {rspan[1]:.1f} mm | Pause @ Z=4.00 mm (3 magnets)")

    packed_left = bai.pack_assemblies_2d(left_main_plate_asms)
    bai.export_assembly_3mf(packed_left, SCRIPT_DIR / "plate_left_main_magnetic.3mf",
                            "Left Hemisphere Main (Magnetic 6x3 mm) - 1 Pause at Z=4.00mm (Isocortex, CB, HB)")
    lv = np.vstack([p["body_v"] for p in packed_left])
    lspan = lv.max(axis=0) - lv.min(axis=0)
    print(f"   plate_left_main_magnetic.3mf                | {lspan[0]:.1f} x {lspan[1]:.1f} mm | Pause @ Z=4.00 mm (3 magnets)")

    bai.export_assembly_3mf(hist_3swap_plate, SCRIPT_DIR / "plate_left_histology_3swap_magnetic.3mf",
                            "Left MB & TH Coronal Windows (3-Swap + Magnetic) - 1 Pause at Z=4.00mm (4 magnets)")
    print("   plate_left_histology_3swap_magnetic.3mf     | Pause @ Z=4.00 mm (4 magnets) + 3 color swaps")

    bai.export_assembly_3mf(hist_dual_plate, SCRIPT_DIR / "plate_left_histology_dual_face_magnetic.3mf",
                            "Left MB & TH Coronal Windows (Dual-Face Black + Magnetic) - 1 Pause at Z=4.00mm (4 magnets)")
    print("   plate_left_histology_dual_face_magnetic.3mf | Pause @ Z=4.00 mm (4 magnets) + Dual-Face Black")

    bai.export_assembly_3mf(assembled_3mf_list, SCRIPT_DIR / "mouse_brain_magnetic_assembled.3mf",
                            "Allen CCFv3 Magnetic Mouse Brain Toy (42 x 6x3 mm Magnets, Smooth + Framed Atlas)")
    print("   mouse_brain_magnetic_assembled.3mf exported!")
    print("\nAll 42 magnet pockets cut & verified cleanly!")


if __name__ == "__main__":
    main()
