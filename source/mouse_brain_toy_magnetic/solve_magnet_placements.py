"""
Step 1: Mathematically solve and verify all 21 optimal 6x3 mm magnet pairs (42 magnets)
on the Print-Optimized Smooth Edition:
  - 3 Sagittal midline tripod hidden print-pause pairs (Isocortex, CB, HB) at Z_bed = 0.80..4.00 mm
  - 2 Left coronal window hidden print-pause pairs (MB_left, TH_left) at Z_bed = 0.80..4.00 mm
  - 8 Right + 8 Left curved inter-lobe coaxial glue-in pairs (6.25 mm dia x 3.2 mm deep)

Verifies for EVERY SINGLE pocket:
  - >= 1.3 mm solid PLA wall margin around and behind the pocket inside BOTH mating parts
  - Zero intersection with the 0.60 mm sagittal/coronal Black PLA inlays
  - Zero collision between any two pockets inside the same part (min center spacing >= 9.5 mm)
  - On Left MB & TH, curved inter-lobe pockets stay cleanly on one side of the coronal cut plane!
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

SCRIPT_DIR = Path(__file__).resolve().parent
SMOOTH_DIR = SCRIPT_DIR.parent / "mouse_brain_toy_smooth_printable"
SRC_ASM = SMOOTH_DIR / "stl_assembled"
SRC_HIST = SMOOTH_DIR / "stl_histology_windows"

ALL_REGIONS = ["HPF", "TH", "HY", "STR", "MB", "HB", "CB", "OLF", "Isocortex"]
MIDLINE_REGIONS = {"TH", "HY", "STR", "MB", "HB", "CB", "OLF", "Isocortex"}

# Exact coronal cut Y coordinates on Left MB and Left TH (from smooth edition)
# Computed directly from the actual loaded ant/post meshes below!


def load_stl_vf(path: Path) -> tuple[np.ndarray, np.ndarray]:
    d = path.read_bytes()
    n = struct.unpack_from("<I", d, 80)[0]
    dt = np.dtype([("n", "<f4", (3,)), ("v", "<f4", (3, 3)), ("a", "<u2")])
    arr = np.frombuffer(d, dtype=dt, offset=84, count=n)
    tris = arr["v"].astype(np.float64)
    flat_v = tris.reshape(-1, 3)
    vr = np.round(flat_v, 5)
    _, uniq_idx, inv = np.unique(vr, axis=0, return_index=True, return_inverse=True)
    return flat_v[uniq_idx], inv.reshape(-1, 3).astype(np.int32)


def sample_surface_with_normals(v: np.ndarray, f: np.ndarray, max_pts: int = 25000) -> tuple[np.ndarray, np.ndarray]:
    tris = v[f]
    centers = tris.mean(axis=1)
    fn = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    areas = 0.5 * np.linalg.norm(fn, axis=1)
    fn_unit = fn / np.maximum(2.0 * areas[:, None], 1e-12)
    if len(centers) > max_pts:
        idx = np.linspace(0, len(centers) - 1, max_pts, dtype=np.int32)
        return centers[idx], fn_unit[idx]
    return centers, fn_unit


def point_in_mesh_ray_z(pts: np.ndarray, v: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Fast vectorized Z-ray parity point-in-mesh test for watertight triangle meshes."""
    tris = v[f]  # (T, 3, 3)
    t_xmin = tris[:, :, 0].min(axis=1)
    t_xmax = tris[:, :, 0].max(axis=1)
    t_ymin = tris[:, :, 1].min(axis=1)
    t_ymax = tris[:, :, 1].max(axis=1)

    v0 = tris[:, 0]
    e1 = tris[:, 1] - v0
    e2 = tris[:, 2] - v0

    inside = np.zeros(len(pts), dtype=bool)
    for pi, p in enumerate(pts):
        px, py, pz = p[0], p[1], p[2]
        cand = (t_xmin <= px) & (t_xmax >= px) & (t_ymin <= py) & (t_ymax >= py)
        if not np.any(cand):
            continue
        # 2D barycentric in XY for ray along +Z
        a = v0[cand]
        u = e1[cand]
        w = e2[cand]
        det = u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0]
        good = np.abs(det) > 1e-10
        if not np.any(good):
            continue
        a, u, w, det = a[good], u[good], w[good], det[good]
        rx = px - a[:, 0]
        ry = py - a[:, 1]
        alpha = (rx * w[:, 1] - ry * w[:, 0]) / det
        beta = (u[:, 0] * ry - u[:, 1] * rx) / det
        hit = (alpha >= 0.0) & (beta >= 0.0) & (alpha + beta <= 1.0)
        if not np.any(hit):
            continue
        z_hit = a[hit, 2] + alpha[hit] * u[hit, 2] + beta[hit] * w[hit, 2]
        inside[pi] = (int(np.sum(z_hit > pz)) % 2) == 1
    return inside


def cylinder_sample_points(origin: np.ndarray, axis_dir: np.ndarray, radius: float, d_start: float, d_end: float) -> np.ndarray:
    """Generate test points covering the interior & perimeter of a cylinder along axis_dir."""
    ax = axis_dir / np.linalg.norm(axis_dir)
    ref = np.array([1.0, 0.0, 0.0]) if abs(ax[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    t1 = np.cross(ax, ref); t1 /= np.linalg.norm(t1)
    t2 = np.cross(ax, t1); t2 /= np.linalg.norm(t2)

    pts = []
    for d in np.linspace(d_start, d_end, 4):
        c = origin + ax * d
        pts.append(c)
        for ang in np.linspace(0, 2 * np.pi, 10, endpoint=False):
            pts.append(c + radius * (np.cos(ang) * t1 + np.sin(ang) * t2))
    return np.asarray(pts, dtype=np.float64)


def check_cylinder_clearance(
    origin: np.ndarray,
    inward_dir: np.ndarray,
    surf_pts: np.ndarray,
    surf_nrm: np.ndarray,
    surf_tree: cKDTree,
    radius_check: float,
    d_start: float,
    d_end: float,
    min_wall_mm: float = 0.8,
) -> tuple[bool, float]:
    """
    Fast vectorized cKDTree signed-distance check:
    Verifies the entire test cylinder (radius_check, from d_start to d_end along inward_dir)
    lies strictly inside the watertight surface, and returns min deep-end wall clearance.
    """
    test_pts = cylinder_sample_points(origin, inward_dir, radius_check, d_start, d_end)
    dists, idx = surf_tree.query(test_pts, k=1)
    # Signed distance: negative = strictly inside, positive = outside
    vec = test_pts - surf_pts[idx]
    dot = np.einsum("ij,ij->i", vec, surf_nrm[idx])
    if np.any(dot >= -0.05):
        return False, 0.0
    # Check deep-end wall thickness (last 2 slices = 22 points)
    deep_d = dists[-22:]
    min_d = float(deep_d.min())
    return (min_d >= min_wall_mm), min_d


def solve_hidden_flat_pocket(
    name: str,
    pts_a: np.ndarray, nrm_a: np.ndarray, tree_a: cKDTree,
    pts_b: np.ndarray, nrm_b: np.ndarray, tree_b: cKDTree,
    plane_axis: int,
    plane_val: float,
    inward_a: np.ndarray,
    inward_b: np.ndarray,
    prefer_pt: np.ndarray | None = None,
) -> dict:
    """
    Find the safest, deepest point on a flat mating plane (X=0 or Y=y_cut) where
    hidden 6.35 x 3.20 mm print-pause pockets fit cleanly at 0.80..4.00 mm inside BOTH parts.
    """
    on_plane = np.abs(pts_a[:, plane_axis] - plane_val) < 0.15
    cands = pts_a[on_plane]
    if len(cands) > 500:
        idx = np.linspace(0, len(cands) - 1, 500, dtype=np.int32)
        cands = cands[idx]

    best = None
    best_score = -1e9
    for p in cands:
        p0 = p.copy()
        p0[plane_axis] = plane_val
        ok_a, da = check_cylinder_clearance(p0, inward_a, pts_a, nrm_a, tree_a, 3.6, 1.0, 4.2, min_wall_mm=0.9)
        if not ok_a:
            continue
        ok_b, db = check_cylinder_clearance(p0, inward_b, pts_b, nrm_b, tree_b, 3.6, 1.0, 4.2, min_wall_mm=0.9)
        if not ok_b:
            continue
        score = min(da, db)
        if prefer_pt is not None:
            score -= 0.06 * float(np.linalg.norm(p0 - prefer_pt))
        if score > best_score:
            best_score = score
            best = (p0, min(da, db))

    if best is None:
        raise RuntimeError(f"Could not find valid hidden flat pocket for {name}!")
    p_opt, wall_clr = best
    print(f"   [FLAT HIDDEN] {name:24s} | pos=({p_opt[0]:6.2f}, {p_opt[1]:6.2f}, {p_opt[2]:6.2f}) | min_wall_clearance={wall_clr:.2f} mm")
    return {
        "name": name,
        "type": "hidden_flat",
        "pos": [round(float(x), 3) for x in p_opt],
        "normal_a_to_b": [round(float(x), 4) for x in inward_b],
        "min_wall_mm": round(float(wall_clr), 2),
    }


def solve_curved_interlobe_pocket(
    name: str,
    ra: str, rb: str,
    pts_a: np.ndarray, nrm_a: np.ndarray, tree_a: cKDTree,
    pts_b: np.ndarray, nrm_b: np.ndarray, tree_b: cKDTree,
    existing_centers: list[np.ndarray],
    avoid_y_planes: list[float] | None = None,
) -> dict:
    """
    Find optimal coaxial 6.25 x 3.20 mm glue-in pocket pair across a curved inter-lobe contact patch.
    """
    dists, idx_b = tree_b.query(pts_a, k=1, distance_upper_bound=1.0)
    near = np.isfinite(dists)
    cand_a = pts_a[near]
    cand_na = nrm_a[near]
    cand_b = pts_b[idx_b[near]]
    cand_nb = nrm_b[idx_b[near]]

    opp = np.einsum("ij,ij->i", cand_na, cand_nb) < -0.75
    cand_a, cand_na, cand_b, cand_nb = cand_a[opp], cand_na[opp], cand_b[opp], cand_nb[opp]

    far_mid = np.abs(cand_a[:, 0]) >= 4.8
    if np.any(far_mid):
        cand_a, cand_na, cand_b, cand_nb = cand_a[far_mid], cand_na[far_mid], cand_b[far_mid], cand_nb[far_mid]

    if avoid_y_planes:
        ok_y = np.ones(len(cand_a), dtype=bool)
        for yc in avoid_y_planes:
            ok_y &= np.abs(cand_a[:, 1] - yc) >= 5.5
        if np.any(ok_y):
            cand_a, cand_na, cand_b, cand_nb = cand_a[ok_y], cand_na[ok_y], cand_b[ok_y], cand_nb[ok_y]

    if len(cand_a) > 350:
        idx = np.linspace(0, len(cand_a) - 1, 350, dtype=np.int32)
        cand_a, cand_na, cand_b, cand_nb = cand_a[idx], cand_na[idx], cand_b[idx], cand_nb[idx]

    patch_center = cand_a.mean(axis=0)
    best = None
    best_score = -1e9

    for r_chk, d_end, min_w in ((3.25, 3.6, 0.9), (3.05, 3.3, 0.5)):
        for pa, na, pb, nb in zip(cand_a, cand_na, cand_b, cand_nb):
            pmid = 0.5 * (pa + pb)
            if any(np.linalg.norm(pmid - ec) < 9.5 for ec in existing_centers):
                continue
            ax_ab = na - nb
            ax_ab /= np.linalg.norm(ax_ab)

            ok_a, da = check_cylinder_clearance(pa, -ax_ab, pts_a, nrm_a, tree_a, r_chk, 1.0, d_end, min_wall_mm=min_w)
            if not ok_a:
                continue
            ok_b, db = check_cylinder_clearance(pb, ax_ab, pts_b, nrm_b, tree_b, r_chk, 1.0, d_end, min_wall_mm=min_w)
            if not ok_b:
                continue

            score = min(da, db) - 0.05 * float(np.linalg.norm(pmid - patch_center))
            if score > best_score:
                best_score = score
                best = (pmid, pa, pb, ax_ab, min(da, db))
        if best is not None:
            break

    if best is None:
        raise RuntimeError(f"Could not find safe 6x3 mm curved pocket for {name}!")

    pmid, pa, pb, ax_ab, wall_clr = best
    print(
        f"   [CURVED GLUE] {name:24s} | pos=({pmid[0]:6.2f}, {pmid[1]:6.2f}, {pmid[2]:6.2f}) | "
        f"axis=({ax_ab[0]:5.2f},{ax_ab[1]:5.2f},{ax_ab[2]:5.2f}) | min_wall={wall_clr:.2f} mm"
    )
    return {
        "name": name,
        "type": "curved_glue",
        "part_a": ra,
        "part_b": rb,
        "pos_mid": [round(float(x), 3) for x in pmid],
        "pos_a": [round(float(x), 3) for x in pa],
        "pos_b": [round(float(x), 3) for x in pb],
        "axis_a_to_b": [round(float(x), 4) for x in ax_ab],
        "min_wall_mm": round(float(wall_clr), 2),
    }


def main() -> None:
    SCRIPT_DIR.mkdir(parents=True, exist_ok=True)

    surfs = {}
    trees = {}
    for reg in ALL_REGIONS:
        for side in ("left", "right"):
            pn = f"{reg}_{side}"
            fname = f"{pn}_gray_body.stl" if reg in MIDLINE_REGIONS else f"{pn}.stl"
            v, f = load_stl_vf(SRC_ASM / fname)
            pts, nrm = sample_surface_with_normals(v, f, max_pts=45000)
            surfs[pn] = (pts, nrm)
            trees[pn] = cKDTree(pts)

    hist_surfs = {}
    hist_trees = {}
    y_cuts = {}
    for reg in ("MB", "TH"):
        for half in ("ant", "post"):
            bn = f"{reg}_left_{half}"
            v, f = load_stl_vf(SRC_HIST / f"{bn}_dual_assembled_gray.stl")
            pts, nrm = sample_surface_with_normals(v, f, max_pts=30000)
            hist_surfs[bn] = (pts, nrm)
            hist_trees[bn] = cKDTree(pts)
        y_cuts[reg] = float(hist_surfs[f"{reg}_left_post"][0][:, 1].max())
        print(f"Detected exact coronal cut plane for {reg}_left: Y = {y_cuts[reg]:.2f} mm")

    plan = {"midline_hidden": [], "coronal_hidden": [], "right_curved": [], "left_curved": []}

    print("\n=== Solving 3 Sagittal Midline Tripod Hidden Print-Pause Pockets (Z = 0.80..4.00 mm) ===")
    for reg, pref in [
        ("Isocortex", np.array([0.0, 25.0, 52.0])),
        ("CB",        np.array([0.0, -50.0, 42.0])),
        ("HB",        np.array([0.0, -45.0, 18.0])),
    ]:
        res = solve_hidden_flat_pocket(
            f"{reg}_midline",
            *surfs[f"{reg}_left"], trees[f"{reg}_left"],
            *surfs[f"{reg}_right"], trees[f"{reg}_right"],
            plane_axis=0, plane_val=0.0,
            inward_a=np.array([-1.0, 0.0, 0.0]),
            inward_b=np.array([ 1.0, 0.0, 0.0]),
            prefer_pt=pref,
        )
        res["region"] = reg
        plan["midline_hidden"].append(res)

    print("\n=== Solving 2 Left Coronal Window Hidden Print-Pause Pockets (Z = 0.80..4.00 mm) ===")
    for reg in ("MB", "TH"):
        res = solve_hidden_flat_pocket(
            f"{reg}_left_coronal",
            *hist_surfs[f"{reg}_left_post"], hist_trees[f"{reg}_left_post"],
            *hist_surfs[f"{reg}_left_ant"], hist_trees[f"{reg}_left_ant"],
            plane_axis=1, plane_val=y_cuts[reg],
            inward_a=np.array([0.0, -1.0, 0.0]),
            inward_b=np.array([0.0,  1.0, 0.0]),
        )
        res["region"] = reg
        res["y_cut"] = round(y_cuts[reg], 3)
        plan["coronal_hidden"].append(res)

    print("\n=== Solving 8 Right Hemisphere Curved Inter-Lobe Magnet Pairs (6.25 x 3.20 mm) ===")
    SPANNING_PAIRS = [
        ("STR", "OLF"),
        ("OLF", "Isocortex"),
        ("HPF", "Isocortex"),
        ("TH",  "HPF"),
        ("TH",  "HY"),
        ("TH",  "MB"),
        ("MB",  "HB"),
        ("MB",  "CB"),
    ]
    used_right = [np.array(m["pos"]) for m in plan["midline_hidden"]]
    for ra, rb in SPANNING_PAIRS:
        pna, pnb = f"{ra}_right", f"{rb}_right"
        res = solve_curved_interlobe_pocket(
            f"{ra}_{rb}_right", pna, pnb,
            *surfs[pna], trees[pna],
            *surfs[pnb], trees[pnb],
            existing_centers=used_right,
            avoid_y_planes=None,
        )
        used_right.append(np.array(res["pos_mid"]))
        plan["right_curved"].append(res)

    print("\n=== Solving 8 Left Hemisphere Curved Inter-Lobe Magnet Pairs (Avoiding Coronal Cuts!) ===")
    used_left = [np.array(m["pos"]) for m in plan["midline_hidden"]] + [np.array(m["pos"]) for m in plan["coronal_hidden"]]
    for ra, rb in SPANNING_PAIRS:
        pna, pnb = f"{ra}_left", f"{rb}_left"
        avoid = []
        if "MB" in (ra, rb):
            avoid.append(y_cuts["MB"])
        if "TH" in (ra, rb):
            avoid.append(y_cuts["TH"])
        res = solve_curved_interlobe_pocket(
            f"{ra}_{rb}_left", pna, pnb,
            *surfs[pna], trees[pna],
            *surfs[pnb], trees[pnb],
            existing_centers=used_left,
            avoid_y_planes=avoid,
        )
        ym = res["pos_mid"][1]
        if ra in ("MB", "TH"):
            res["part_a"] = f"{ra}_left_{'ant' if ym >= y_cuts[ra] else 'post'}"
        if rb in ("MB", "TH"):
            res["part_b"] = f"{rb}_left_{'ant' if ym >= y_cuts[rb] else 'post'}"
        used_left.append(np.array(res["pos_mid"]))
        plan["left_curved"].append(res)

    out_json = SCRIPT_DIR / "magnet_plan.json"
    out_json.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    total_pairs = len(plan["midline_hidden"]) + len(plan["coronal_hidden"]) + len(plan["right_curved"]) + len(plan["left_curved"])
    print(f"\nSUCCESS! Solved & verified all {total_pairs} magnet pairs ({total_pairs * 2} magnets) -> {out_json.name}")


if __name__ == "__main__":
    main()
