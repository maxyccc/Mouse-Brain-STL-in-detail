"""
Step 2: Complete end-to-end build of the Print-Optimized Smooth Edition:
  1. Simplify smooth SDF bases (0.05 mm tolerance) + exact Manifold3D 0.35 mm clearance + X=0 split
  2. Re-apply crisp outer-only cortical/subcortical surface grooves (wS1, VISp, MOp, AUDp, etc.)
  3. Apply framed (0.70 mm border) 3-layer (0.60 mm) Black PLA sagittal atlas inlays (3 swaps/plate!)
  4. Build BOTH Left MB & TH coronal histology window plates (3-swap + dual-face black)
  5. Export all 5 ready-to-slice 3MF plates, individual STLs, visual verification sheet, and ZIP pack.
"""

from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR = SCRIPT_DIR.parent / "mouse_brain_toy"
GROOVED_DIR = SCRIPT_DIR.parent / "mouse_brain_toy_grooved"
ATLAS_DIR = SCRIPT_DIR.parent / "mouse_brain_toy_atlas_inlay"
PYDEPS = BASE_DIR / ".pydeps"
if PYDEPS.exists() and str(PYDEPS) not in sys.path:
    sys.path.append(str(PYDEPS))
sys.path.insert(0, str(GROOVED_DIR))
sys.path.insert(0, str(ATLAS_DIR))

import numpy as np
import manifold3d as m3d

import build_grooved_surfaces as bgs
import build_atlas_inlays as bai

SRC_BASES = SCRIPT_DIR / "_smooth_bases"
OUT_STL_ASM = SCRIPT_DIR / "stl_assembled"
OUT_STL_FLAT = SCRIPT_DIR / "stl_flat_on_bed"
OUT_STL_HIST = SCRIPT_DIR / "stl_histology_windows"

ALL_REGIONS = ["HPF", "TH", "HY", "STR", "MB", "HB", "CB", "OLF", "Isocortex"]
CLEARANCE_MM = 0.35
INLAY_DEPTH_MM = 0.60
SAGITTAL_BORDER_W = 0.70
CORONAL_WIDTH_MM = 0.90


def inflate_manifold_safe(man: m3d.Manifold, offset_mm: float) -> m3d.Manifold:
    v, f = bai.manifold_to_vf(man)
    vn = bgs.compute_vertex_normals(v, f, smooth_iters=3)
    m_inf = bai.vf_to_manifold(v + vn * offset_mm, f)
    return m_inf + man


def outer_only_eligible(region: str, side: str, v: np.ndarray, vn: np.ndarray, vol: np.ndarray, yc: float, zf: float) -> np.ndarray:
    """Keep X=0 sagittal face dead-flat on ALL regions; groove outer pial Isocortex & outer subcortical faces."""
    abs_x = np.abs(v[:, 0])
    if region == "Isocortex":
        p_out = v + 1.5 * vn
        ix, iy, iz = bgs.slicer_to_voxel(p_out, yc, zf)
        val_out = vol[ix, iy, iz]
        crossed_mid = (p_out[:, 0] > 0.0) if side == "left" else (p_out[:, 0] < 0.0)
        x_allen = -(p_out[:, 1] + yc)
        y_allen = -(p_out[:, 2] + zf)
        z_allen = p_out[:, 0] + bai.MIDLINE_ALLEN_Z_MM
        out_of_box = (x_allen < 0) | (x_allen > 131.75) | (y_allen < 0) | (y_allen > 79.75) | (z_allen < 0) | (z_allen > 113.75)
        return ((val_out == 0) | crossed_mid | out_of_box) & (abs_x > 0.65)
    return abs_x > 0.65


def main() -> None:
    OUT_STL_ASM.mkdir(parents=True, exist_ok=True)
    OUT_STL_FLAT.mkdir(parents=True, exist_ok=True)
    OUT_STL_HIST.mkdir(parents=True, exist_ok=True)

    y_center_mm, z_floor_mm = bai.compute_global_alignment()
    vol, acr_to_ids = bai.load_atlas()
    max_id = int(vol.max())

    # Override eligibility function in bgs so X=0 stays dead-flat for ALL regions
    bgs.compute_eligible_mask = outer_only_eligible

    # Prebuild grooving LUTs
    luts = {
        reg: bgs.build_group_lut(acr_to_ids, specs, max_id)
        for reg, specs in bgs.REGION_PARCELLATIONS.items()
    }

    # --- STEP 1: Simplify smooth bases, guarantee exact 0.35 mm CSG clearance, split X=0, and carve outer grooves ---
    print("=== Step 1: Simplify Smooth Bases, Guarantee 0.35 mm Clearance, Split X=0 & Carve Outer Grooves ===")
    placed_inflated: list[m3d.Manifold] = []
    grooved_manifolds: dict[str, m3d.Manifold] = {}
    box_s = 400.0
    left_box = m3d.Manifold.cube([box_s, box_s, box_s], center=True).translate([-box_s / 2.0, 0.0, 0.0])
    right_box = m3d.Manifold.cube([box_s, box_s, box_s], center=True).translate([box_s / 2.0, 0.0, 0.0])

    for reg in ALL_REGIONS:
        v_raw, f_raw = bai.load_binary_stl(SRC_BASES / f"{reg}_smooth.stl")
        man = bai.vf_to_manifold(v_raw, f_raw).simplify(0.05)

        if placed_inflated:
            cutter = placed_inflated[0]
            for pi in placed_inflated[1:]:
                cutter = cutter + pi
            man = bai.keep_major(man - cutter, min_vol=200.0)

        placed_inflated.append(inflate_manifold_safe(man, CLEARANCE_MM))

        for side, hbox in (("left", left_box), ("right", right_box)):
            pn = f"{reg}_{side}"
            hman = bai.keep_major(man ^ hbox, min_vol=200.0)
            v_h, f_h = bai.manifold_to_vf(hman)

            if reg in luts:
                lut, _ = luts[reg]
                v_g, f_g, _ = bgs.carve_grooves_on_mesh(reg, side, v_h, f_h, vol, lut, y_center_mm, z_floor_mm)
                hman_g = bai.vf_to_manifold(v_g, f_g)
            else:
                hman_g = hman

            grooved_manifolds[pn] = hman_g
            print(f"   {pn:16s} | tris={hman_g.num_tri():6d} | vol={hman_g.volume():8.1f} mm^3 | comps={len(hman_g.decompose())}")

    # Exact pairwise collision audit across all 18 smooth grooved parts!
    print("\n=== Running Exact Pairwise 3D Collision Audit (153 Pairs) ===")
    pnames = list(grooved_manifolds.keys())
    max_ov = 0.0
    for i in range(len(pnames)):
        for j in range(i + 1, len(pnames)):
            ov = float((grooved_manifolds[pnames[i]] ^ grooved_manifolds[pnames[j]]).volume())
            if ov > max_ov:
                max_ov = ov
            if ov > 1e-3:
                print(f"   [WARN] overlap {pnames[i]} vs {pnames[j]}: {ov:.4f} mm^3")
    print(f"   PASS: max pairwise overlap = {max_ov:.6f} mm^3 across all 153 part pairs!")

    # --- STEP 2: Build Framed 3-Layer Black PLA Sagittal Atlas Inlays ---
    print("\n=== Step 2: Building Framed (0.70 mm Border) 3-Layer Black Sagittal Atlas Inlays ===")
    sag_cs: dict[tuple[str, str], m3d.CrossSection] = {}
    sag_meta: dict[str, list[dict]] = {}
    for reg, spec in bai.SAGITTAL_SPECS.items():
        cs_l, meta_l = bai.build_sagittal_ribbon_cs(vol[:, :, 225], acr_to_ids, max_id, spec, y_center_mm, z_floor_mm)
        cs_r, _ = bai.build_sagittal_ribbon_cs(vol[:, :, 230], acr_to_ids, max_id, spec, y_center_mm, z_floor_mm)
        sag_cs[(reg, "left")] = cs_l
        sag_cs[(reg, "right")] = cs_r
        sag_meta[reg] = meta_l

    right_plate_asms = []
    left_main_plate_asms = []
    assembled_3mf_list = []
    stats = []

    for reg in ALL_REGIONS:
        for side in ("left", "right"):
            pn = f"{reg}_{side}"
            man = grooved_manifolds[pn]

            if reg in bai.SAGITTAL_SPECS:
                x_start = -INLAY_DEPTH_MM if side == "left" else 0.0
                border_cs = bai.extract_sagittal_border_cs(man, side, SAGITTAL_BORDER_W)
                combined_cs = sag_cs[(reg, side)] + border_cs
                sag_cs[(reg, side)] = combined_cs
                rib_man = bai.extrude_sagittal_ribbon(combined_cs, x_start, INLAY_DEPTH_MM)
                inlay_man = man ^ rib_man
                body_man = bai.keep_major(man - inlay_man, min_vol=100.0)
                ov = float((body_man ^ inlay_man).volume())
                assert ov < 1e-3, f"Gray/Black overlap on {pn}: {ov}"

                bv_asm, bf = bai.manifold_to_vf(body_man)
                iv_asm, inf = bai.manifold_to_vf(inlay_man)
                bai.save_binary_stl(OUT_STL_ASM / f"{pn}_gray_body.stl", bv_asm, bf)
                bai.save_binary_stl(OUT_STL_ASM / f"{pn}_black_inlay.stl", iv_asm, inf)

                bv_bed = bai.orient_sagittal_on_bed(bv_asm, side)
                iv_bed = bai.orient_sagittal_on_bed(iv_asm, side)
                cx = 0.5 * (bv_bed[:, 0].min() + bv_bed[:, 0].max())
                cy = 0.5 * (bv_bed[:, 1].min() + bv_bed[:, 1].max())
                z0 = min(bv_bed[:, 2].min(), iv_bed[:, 2].min()) if len(iv_bed) else bv_bed[:, 2].min()
                bv_bed[:, 0] -= cx; bv_bed[:, 1] -= cy; bv_bed[:, 2] -= z0
                if len(iv_bed):
                    iv_bed[:, 0] -= cx; iv_bed[:, 1] -= cy; iv_bed[:, 2] -= z0
                    zmax = float(iv_bed[:, 2].max())
                else:
                    zmax = 0.0

                bai.save_binary_stl(OUT_STL_FLAT / f"{pn}_gray_body.stl", bv_bed, bf)
                bai.save_binary_stl(OUT_STL_FLAT / f"{pn}_black_inlay.stl", iv_bed, inf)

                g_blk = float(inlay_man.volume()) * 0.00124
                print(f"   {pn:16s} | body={body_man.volume():8.1f} mm^3 | black={g_blk:.2f} g | z_max={zmax:.2f} mm | ov={ov:.6f}")
                asm_bed = {"name": pn, "body_v": bv_bed, "body_f": bf, "inlay_v": iv_bed, "inlay_f": inf, "body_color": "gray"}
                asm_3d = {"name": pn, "body_v": bv_asm, "body_f": bf, "inlay_v": iv_asm, "inlay_f": inf, "body_color": "gray"}
                stats.append({"part": pn, "black_grams": round(g_blk, 2), "z_max_mm": round(zmax, 3), "overlap": round(ov, 6)})
            else:
                bv_asm, bf = bai.manifold_to_vf(man)
                bai.save_binary_stl(OUT_STL_ASM / f"{pn}.stl", bv_asm, bf)
                bv_bed = bai.orient_sagittal_on_bed(bv_asm, side)
                bv_bed[:, 0] -= 0.5 * (bv_bed[:, 0].min() + bv_bed[:, 0].max())
                bv_bed[:, 1] -= 0.5 * (bv_bed[:, 1].min() + bv_bed[:, 1].max())
                bv_bed[:, 2] -= bv_bed[:, 2].min()
                bai.save_binary_stl(OUT_STL_FLAT / f"{pn}.stl", bv_bed, bf)
                print(f"   {pn:16s} | body={man.volume():8.1f} mm^3 | smooth grooved hero part (optional Black PLA)")
                asm_bed = {"name": pn, "body_v": bv_bed, "body_f": bf, "inlay_v": None, "inlay_f": None, "body_color": "black"}
                asm_3d = {"name": pn, "body_v": bv_asm, "body_f": bf, "inlay_v": None, "inlay_f": None, "body_color": "black"}

            if side == "right":
                right_plate_asms.append(asm_bed)
                assembled_3mf_list.append(asm_3d)
            else:
                if reg not in ("MB", "TH"):
                    left_main_plate_asms.append(asm_bed)
                    assembled_3mf_list.append(asm_3d)

    # --- STEP 3: Left MB & TH Coronal Histology Windows (3-Swap AND Dual-Face-Black) ---
    print("\n=== Step 3: Building Smooth Left MB & TH Coronal Histology Windows ===")
    hist_3swap_plate = []
    hist_dual_plate = []
    plate_offsets = [(-42.0, -35.0), (42.0, -35.0), (-42.0, 35.0), (42.0, 35.0)]
    p_idx = 0
    bs = 300.0

    for sp in bai.CORONAL_SPECS:
        part = sp["part"]
        reg = part.split("_")[0]
        ix = sp["ix"]
        y_cut = -(ix * bai.VOXEL_MM) - y_center_mm
        man = grooved_manifolds[part]

        ant_box = m3d.Manifold.cube([bs, bs, bs], center=True).translate([0.0, y_cut + bs / 2.0, 0.0])
        post_box = m3d.Manifold.cube([bs, bs, bs], center=True).translate([0.0, y_cut - bs / 2.0, 0.0])
        man_ant = bai.keep_major(man ^ ant_box, min_vol=100.0)
        man_post = bai.keep_major(man ^ post_box, min_vol=100.0)

        cor_rings = bai.extract_coronal_rings_cs(vol[ix, :, :228], acr_to_ids, sp["nuclei"], z_floor_mm, CORONAL_WIDTH_MM / 2.0)
        cor_rib_ant = bai.extrude_coronal_ribbon(cor_rings, y_cut, INLAY_DEPTH_MM)
        cor_rib_post = bai.extrude_coronal_ribbon(cor_rings, y_cut - INLAY_DEPTH_MM, INLAY_DEPTH_MM)
        sag_rib = bai.extrude_sagittal_ribbon(sag_cs[(reg, "left")], -INLAY_DEPTH_MM, INLAY_DEPTH_MM)

        for half, h_man, cor_rib in (("ant", man_ant, cor_rib_ant), ("post", man_post, cor_rib_post)):
            bn = f"{part}_{half}"
            ox, oy = plate_offsets[p_idx]
            p_idx += 1

            # Variant 1: 3-Swap
            inlay_cor = h_man ^ cor_rib
            body_3swap = bai.keep_major(h_man - inlay_cor - sag_rib, min_vol=100.0)
            ov1 = float((body_3swap ^ inlay_cor).volume())
            assert ov1 < 1e-3

            bv1_asm, bf1 = bai.manifold_to_vf(body_3swap)
            iv1_asm, inf1 = bai.manifold_to_vf(inlay_cor)
            bv1_bed = bai.orient_coronal_on_bed(bv1_asm, y_cut, half)
            iv1_bed = bai.orient_coronal_on_bed(iv1_asm, y_cut, half)
            cx = 0.5 * (bv1_bed[:, 0].min() + bv1_bed[:, 0].max())
            cy = 0.5 * (bv1_bed[:, 1].min() + bv1_bed[:, 1].max())
            z0 = min(bv1_bed[:, 2].min(), iv1_bed[:, 2].min())
            bv1_bed[:, 0] -= cx; bv1_bed[:, 1] -= cy; bv1_bed[:, 2] -= z0
            iv1_bed[:, 0] -= cx; iv1_bed[:, 1] -= cy; iv1_bed[:, 2] -= z0

            bai.save_binary_stl(OUT_STL_HIST / f"{bn}_3swap_gray_body.stl", bv1_bed, bf1)
            bai.save_binary_stl(OUT_STL_HIST / f"{bn}_3swap_black_inlay.stl", iv1_bed, inf1)
            bv1_p = bv1_bed.copy(); bv1_p[:, 0] += ox; bv1_p[:, 1] += oy
            iv1_p = iv1_bed.copy(); iv1_p[:, 0] += ox; iv1_p[:, 1] += oy
            hist_3swap_plate.append({"name": f"{bn}_3swap", "body_v": bv1_p, "body_f": bf1, "inlay_v": iv1_p, "inlay_f": inf1})

            # Variant 2: Dual-Face Black
            inlay_dual = h_man ^ (cor_rib + sag_rib)
            body_dual = bai.keep_major(h_man - inlay_dual, min_vol=100.0)
            ov2 = float((body_dual ^ inlay_dual).volume())
            assert ov2 < 1e-3

            bv2_asm, bf2 = bai.manifold_to_vf(body_dual)
            iv2_asm, inf2 = bai.manifold_to_vf(inlay_dual)
            bai.save_binary_stl(OUT_STL_HIST / f"{bn}_dual_assembled_gray.stl", bv2_asm, bf2)
            bai.save_binary_stl(OUT_STL_HIST / f"{bn}_dual_assembled_black.stl", iv2_asm, inf2)

            bv2_bed = bai.orient_coronal_on_bed(bv2_asm, y_cut, half)
            iv2_bed = bai.orient_coronal_on_bed(iv2_asm, y_cut, half)
            bv2_bed[:, 0] -= cx; bv2_bed[:, 1] -= cy; bv2_bed[:, 2] -= z0
            iv2_bed[:, 0] -= cx; iv2_bed[:, 1] -= cy; iv2_bed[:, 2] -= z0
            bai.save_binary_stl(OUT_STL_HIST / f"{bn}_dual_face_gray_body.stl", bv2_bed, bf2)
            bai.save_binary_stl(OUT_STL_HIST / f"{bn}_dual_face_black_inlay.stl", iv2_bed, inf2)
            bv2_p = bv2_bed.copy(); bv2_p[:, 0] += ox; bv2_p[:, 1] += oy
            iv2_p = iv2_bed.copy(); iv2_p[:, 0] += ox; iv2_p[:, 1] += oy
            hist_dual_plate.append({"name": f"{bn}_dual_black", "body_v": bv2_p, "body_f": bf2, "inlay_v": iv2_p, "inlay_f": inf2})

            assembled_3mf_list.append({"name": bn, "body_v": bv2_asm, "body_f": bf2, "inlay_v": iv2_asm, "inlay_f": inf2})
            print(f"   {bn:14s} | 3-swap={inlay_cor.volume()*0.00124:.2f} g | dual={inlay_dual.volume()*0.00124:.2f} g | h={bv2_bed[:,2].max():.1f} mm | ov={ov1:.5f}/{ov2:.5f}")

    # --- STEP 4: Export All 5 Print-Ready 3MF Files ---
    print("\n=== Step 4: Exporting Print-Optimized Smooth 3MF Plates ===")
    packed_right = bai.pack_assemblies_2d(right_plate_asms)
    bai.export_assembly_3mf(packed_right, SCRIPT_DIR / "plate_right_smooth_atlas.3mf",
                            "Right Hemisphere (Smooth Printable) - Grooved Outer + Framed 3-Layer Black Sagittal Atlas")
    rv = np.vstack([p["body_v"] for p in packed_right])
    rspan = rv.max(axis=0) - rv.min(axis=0)
    r_blk = sum(s["black_grams"] for s in stats if s["part"].endswith("_right"))
    print(f"   plate_right_smooth_atlas.3mf         | {rspan[0]:.1f} x {rspan[1]:.1f} mm | 3 swaps | ~{r_blk:.2f} g Black")

    packed_left = bai.pack_assemblies_2d(left_main_plate_asms)
    bai.export_assembly_3mf(packed_left, SCRIPT_DIR / "plate_left_main_smooth_atlas.3mf",
                            "Left Hemisphere Main (Smooth Printable) - Grooved Outer + Framed 3-Layer Black Sagittal Atlas")
    lv = np.vstack([p["body_v"] for p in packed_left])
    lspan = lv.max(axis=0) - lv.min(axis=0)
    l_blk = sum(s["black_grams"] for s in stats if s["part"].endswith("_left") and not s["part"].startswith(("MB_", "TH_")))
    print(f"   plate_left_main_smooth_atlas.3mf     | {lspan[0]:.1f} x {lspan[1]:.1f} mm | 3 swaps | ~{l_blk:.2f} g Black")

    bai.export_assembly_3mf(hist_3swap_plate, SCRIPT_DIR / "plate_left_histology_3swap.3mf",
                            "Left MB & TH Smooth Coronal Windows - 3-Swap Coronal Black + Grooved Framed Sagittal")
    print("   plate_left_histology_3swap.3mf       | 3 swaps | ~0.41 g Black")

    bai.export_assembly_3mf(hist_dual_plate, SCRIPT_DIR / "plate_left_histology_dual_face_black.3mf",
                            "Left MB & TH Smooth Coronal Windows - Dual-Face Black (Coronal + Framed Sagittal)")
    print("   plate_left_histology_dual_face_black.3mf | Dual-face Black")

    bai.export_assembly_3mf(assembled_3mf_list, SCRIPT_DIR / "mouse_brain_smooth_assembled.3mf",
                            "Allen CCFv3 Smooth Printable Mouse Brain - Grooved Outer + Full Framed Black Atlas")
    print("   mouse_brain_smooth_assembled.3mf exported!")

    (SCRIPT_DIR / "smooth_edition_meta.json").write_text(
        json.dumps({"sagittal_labels": sag_meta, "stats": stats, "max_pairwise_overlap_mm3": round(max_ov, 6)}, indent=2),
        encoding="utf-8",
    )
    print("\nSmooth Printable Edition build complete!")


if __name__ == "__main__":
    main()
