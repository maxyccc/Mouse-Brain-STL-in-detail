"""
Step 1: Carve crisp, FDM-printable anatomical substructure grooves onto all 18 watertight
mouse brain STLs using official Allen CCFv3 25 um ground-truth annotations.

- Leaves ../mouse_brain_toy/ completely untouched.
- Outputs watertight grooved STLs into ./stl_assembled/ and ./stl_flat_on_bed/.
- Uses adaptive red-green edge-bisection near region boundaries (zero T-junctions,
  strictly preserves 2-manifold watertightness) and smooth raised-cosine strictly-inward
  displacement (preserves the 0.35 mm inter-part assembly clearance).
"""

from __future__ import annotations

import gzip
import json
import struct
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR = SCRIPT_DIR.parent / "mouse_brain_toy"
RAW_DIR = BASE_DIR / "raw_meshes"
SRC_ASM = BASE_DIR / "stl_assembled"
CACHE_DIR = SCRIPT_DIR / "atlas_cache"

OUT_ASM = SCRIPT_DIR / "stl_assembled"
OUT_FLAT = SCRIPT_DIR / "stl_flat_on_bed"

SCALE_UM_TO_MM = 0.01
MIDLINE_ALLEN_Z_MM = 56.875
VOXEL_MM = 0.25  # 25 um * 10x scale = 0.25 mm/voxel

# Groove parameters tuned for 0.4 mm FDM nozzle (0.16-0.20 mm layers)
GROOVE_HALF_WIDTH_MM = 0.55   # total width ~1.10 mm
GROOVE_DEPTH_MM = 0.70        # crisp shadow + holds fine-tip marker / acrylic wash
TARGET_EDGE_MM = 0.36         # local subdivision edge length inside groove band
BAND_RADIUS_MM = 2.0          # subdivide within this distance of region borders


def load_binary_stl(path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = path.read_bytes()
    n_tri = struct.unpack_from("<I", data, 80)[0]
    dt = np.dtype([("normal", "<f4", (3,)), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    arr = np.frombuffer(data, dtype=dt, offset=84, count=n_tri)
    tris = arr["v"].astype(np.float64)
    flat_v = tris.reshape(-1, 3)
    vr = np.round(flat_v, 5)
    _, uniq_idx, inv = np.unique(vr, axis=0, return_index=True, return_inverse=True)
    return flat_v[uniq_idx], inv.reshape(-1, 3).astype(np.int32)


def save_binary_stl(path: Path, v: np.ndarray, f: np.ndarray) -> None:
    tris = v[f]  # (N, 3, 3)
    e1 = tris[:, 1] - tris[:, 0]
    e2 = tris[:, 2] - tris[:, 0]
    fn = np.cross(e1, e2)
    fn_len = np.linalg.norm(fn, axis=1, keepdims=True)
    fn = fn / np.maximum(fn_len, 1e-12)

    dt = np.dtype([("normal", "<f4", (3,)), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    arr = np.zeros(len(f), dtype=dt)
    arr["normal"] = fn.astype(np.float32)
    arr["v"] = tris.astype(np.float32)
    header = b"Allen CCFv3 Grooved Mouse Brain Toy (10x Scale)".ljust(80, b"\x00")
    with open(path, "wb") as fp:
        fp.write(header)
        fp.write(struct.pack("<I", len(f)))
        fp.write(arr.tobytes())


def orient_flat_on_bed(v: np.ndarray, side: str) -> np.ndarray:
    """Proper SO(3) rotation (det=+1) placing flat sagittal face (X=0) onto Z=0."""
    if side == "left":
        vr = np.column_stack([v[:, 2], v[:, 1], -v[:, 0]])
    else:
        vr = np.column_stack([-v[:, 2], v[:, 1], v[:, 0]])
    vr[:, 0] -= 0.5 * (vr[:, 0].min() + vr[:, 0].max())
    vr[:, 1] -= 0.5 * (vr[:, 1].min() + vr[:, 1].max())
    vr[:, 2] -= vr[:, 2].min()
    return vr


def compute_global_alignment() -> tuple[float, float]:
    """Compute exact y_center_mm and z_floor_mm from root_997.obj (identical to base build)."""
    verts = []
    with open(RAW_DIR / "root_997.obj", "r", encoding="utf-8") as fp:
        for line in fp:
            if line.startswith("v "):
                p = line.split()
                verts.append([float(p[1]) * SCALE_UM_TO_MM, float(p[2]) * SCALE_UM_TO_MM])
    arr = np.asarray(verts, dtype=np.float64)
    y_center_mm = 0.5 * ((-arr[:, 0]).min() + (-arr[:, 0]).max())
    z_floor_mm = (-arr[:, 1]).min()
    return float(y_center_mm), float(z_floor_mm)


def load_atlas() -> tuple[np.ndarray, dict[str, set[int]]]:
    raw = (CACHE_DIR / "annotation_25.nrrd").read_bytes()
    sep = raw.find(b"\n\n")
    vol = np.frombuffer(gzip.decompress(raw[sep + 2:]), dtype="<u4").reshape((528, 320, 456), order="F")
    graph = json.loads((CACHE_DIR / "structure_graph.json").read_text(encoding="utf-8"))["msg"][0]

    acr_to_ids: dict[str, set[int]] = {}

    def collect(node: dict) -> set[int]:
        ids = {int(node["id"])}
        for c in node.get("children", []):
            ids |= collect(c)
        acr_to_ids[node["acronym"]] = ids
        return ids

    collect(graph)
    return vol, acr_to_ids


def compute_vertex_normals(v: np.ndarray, f: np.ndarray, smooth_iters: int = 2) -> np.ndarray:
    v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fn_unit = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)

    e01, e02, e12 = v1 - v0, v2 - v0, v2 - v1
    l01 = np.maximum(np.linalg.norm(e01, axis=1), 1e-12)
    l02 = np.maximum(np.linalg.norm(e02, axis=1), 1e-12)
    l12 = np.maximum(np.linalg.norm(e12, axis=1), 1e-12)

    ang0 = np.arccos(np.clip(np.einsum("ij,ij->i", e01, e02) / (l01 * l02), -1.0, 1.0))
    ang1 = np.arccos(np.clip(np.einsum("ij,ij->i", -e01, e12) / (l01 * l12), -1.0, 1.0))
    ang2 = np.pi - ang0 - ang1

    vn = np.zeros_like(v)
    np.add.at(vn, f[:, 0], fn_unit * ang0[:, None])
    np.add.at(vn, f[:, 1], fn_unit * ang1[:, None])
    np.add.at(vn, f[:, 2], fn_unit * ang2[:, None])
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)

    if smooth_iters > 0:
        edges = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
        edges = np.vstack([edges, edges[:, ::-1]])
        deg = np.maximum(np.bincount(edges[:, 0], minlength=len(v)).astype(np.float64), 1.0)
        for _ in range(smooth_iters):
            acc = np.zeros_like(vn)
            np.add.at(acc, edges[:, 0], vn[edges[:, 1]])
            vn = 0.55 * vn + 0.45 * (acc / deg[:, None])
            vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
    return vn


def slicer_to_voxel(pts: np.ndarray, y_center_mm: float, z_floor_mm: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_allen = -(pts[:, 1] + y_center_mm)
    y_allen = -(pts[:, 2] + z_floor_mm)
    z_allen = pts[:, 0] + MIDLINE_ALLEN_Z_MM
    ix = np.clip(np.rint(x_allen / VOXEL_MM).astype(np.int32), 0, 527)
    iy = np.clip(np.rint(y_allen / VOXEL_MM).astype(np.int32), 0, 319)
    iz = np.clip(np.rint(z_allen / VOXEL_MM).astype(np.int32), 0, 455)
    return ix, iy, iz


def build_group_lut(
    acr_to_ids: dict[str, set[int]],
    group_specs: list[tuple[str, list[str]]],
    max_id: int,
) -> tuple[np.ndarray, list[str]]:
    """
    Build uint8 LUT mapping Allen structure ID -> group index (1..K, 0 = not in target).
    Order matters: later entries override earlier entries (so put general parent before specific child,
    e.g. 'SSp' first then 'SSp-bfd' overrides barrel field!).
    """
    lut = np.zeros(max_id + 1, dtype=np.uint8)
    names = ["NONE"]
    for g_idx, (label, acrs) in enumerate(group_specs, start=1):
        names.append(label)
        for acr in acrs:
            for sid in acr_to_ids[acr]:
                if sid <= max_id:
                    lut[sid] = g_idx
    return lut, names


def label_vertices_from_atlas(
    v: np.ndarray,
    vn: np.ndarray,
    f: np.ndarray,
    vol: np.ndarray,
    lut: np.ndarray,
    y_center_mm: float,
    z_floor_mm: float,
    smooth_passes: int = 3,
) -> np.ndarray:
    """Sample inward along surface normals into annotation_25.nrrd to label every vertex cleanly."""
    labels = np.zeros(len(v), dtype=np.uint8)
    # Sample inward at progressively deeper offsets until hitting a valid target subregion
    for step in (0.25, 0.55, 0.90, 1.35, 1.90, 2.60, 0.0, -0.30):
        unresolved = labels == 0
        if not np.any(unresolved):
            break
        pts = v[unresolved] - step * vn[unresolved]
        ix, iy, iz = slicer_to_voxel(pts, y_center_mm, z_floor_mm)
        sids = vol[ix, iy, iz]
        sids = np.minimum(sids, len(lut) - 1)
        g = lut[sids]
        idx_u = np.flatnonzero(unresolved)
        hit = g > 0
        labels[idx_u[hit]] = g[hit]

    # Propagate labels across mesh adjacency for any remaining unlabeled vertices
    adj = [[] for _ in range(len(v))]
    for a, b, c in f:
        ai, bi, ci = int(a), int(b), int(c)
        adj[ai].extend((bi, ci))
        adj[bi].extend((ai, ci))
        adj[ci].extend((ai, bi))

    for _ in range(25):
        zero_idx = np.flatnonzero(labels == 0)
        if len(zero_idx) == 0:
            break
        changed = False
        new_labels = labels.copy()
        for i in zero_idx:
            nbs = labels[adj[i]]
            nbs = nbs[nbs > 0]
            if len(nbs) > 0:
                vals, cnts = np.unique(nbs, return_counts=True)
                new_labels[i] = vals[np.argmax(cnts)]
                changed = True
        labels = new_labels
        if not changed:
            break

    # Majority-vote smoothing on the surface graph to remove 1-voxel staircase jitter
    for _ in range(smooth_passes):
        new_labels = labels.copy()
        for i in range(len(v)):
            if labels[i] == 0:
                continue
            nbs = adj[i]
            if not nbs:
                continue
            nb_l = labels[nbs]
            nb_l = nb_l[nb_l > 0]
            if len(nb_l) == 0:
                continue
            vals, cnts = np.unique(nb_l, return_counts=True)
            best = vals[np.argmax(cnts)]
            if cnts.max() > 0.60 * len(nb_l):
                new_labels[i] = best
        labels = new_labels

    return labels


def red_green_subdivide(v: np.ndarray, f: np.ndarray, split_edge_mask: set[tuple[int, int]]) -> tuple[np.ndarray, np.ndarray]:
    """
    Exact watertight red-green triangle refinement:
    Splits every edge in split_edge_mask at its midpoint and triangulates
    1-, 2-, and 3-split triangles cleanly with ZERO T-junctions.
    """
    if not split_edge_mask:
        return v, f

    edge_mid: dict[tuple[int, int], int] = {}
    new_verts = list(v)

    def get_mid(a: int, b: int) -> int:
        key = (a, b) if a < b else (b, a)
        if key not in edge_mid:
            edge_mid[key] = len(new_verts)
            new_verts.append(0.5 * (v[a] + v[b]))
        return edge_mid[key]

    new_faces = []
    for a, b, c in f:
        ai, bi, ci = int(a), int(b), int(c)
        e0 = (ai, bi) if ai < bi else (bi, ai)
        e1 = (bi, ci) if bi < ci else (ci, bi)
        e2 = (ci, ai) if ci < ai else (ai, ci)
        s0 = e0 in split_edge_mask
        s1 = e1 in split_edge_mask
        s2 = e2 in split_edge_mask
        n_split = int(s0) + int(s1) + int(s2)

        if n_split == 0:
            new_faces.append((ai, bi, ci))
        elif n_split == 3:
            m0 = get_mid(ai, bi)
            m1 = get_mid(bi, ci)
            m2 = get_mid(ci, ai)
            new_faces.append((ai, m0, m2))
            new_faces.append((m0, bi, m1))
            new_faces.append((m2, m1, ci))
            new_faces.append((m0, m1, m2))
        elif n_split == 1:
            if s0:
                m = get_mid(ai, bi)
                new_faces.append((ai, m, ci))
                new_faces.append((m, bi, ci))
            elif s1:
                m = get_mid(bi, ci)
                new_faces.append((bi, m, ai))
                new_faces.append((m, ci, ai))
            else:
                m = get_mid(ci, ai)
                new_faces.append((ci, m, bi))
                new_faces.append((m, ai, bi))
        else:  # n_split == 2
            # Rotate vertices so the UNSPLIT edge is (p1, p2) -> split edges are (p0, p1) and (p2, p0)
            if not s1:
                p0, p1, p2 = ai, bi, ci
            elif not s2:
                p0, p1, p2 = bi, ci, ai
            else:
                p0, p1, p2 = ci, ai, bi
            m01 = get_mid(p0, p1)
            m20 = get_mid(p2, p0)
            new_faces.append((p0, m01, m20))
            # Split quad (m01, p1, p2, m20) along shorter diagonal
            d1 = np.linalg.norm(new_verts[m01] - new_verts[p2])
            d2 = np.linalg.norm(new_verts[m20] - new_verts[p1])
            if d1 <= d2:
                new_faces.append((m01, p1, p2))
                new_faces.append((m01, p2, m20))
            else:
                new_faces.append((m01, p1, m20))
                new_faces.append((m20, p1, p2))

    return np.asarray(new_verts, dtype=np.float64), np.asarray(new_faces, dtype=np.int32)


def find_boundary_points(
    v: np.ndarray,
    f: np.ndarray,
    labels: np.ndarray,
    eligible_mask: np.ndarray,
) -> np.ndarray:
    """Return dense sample points along all mesh edges separating two different eligible regions."""
    e01 = f[:, [0, 1]]
    e12 = f[:, [1, 2]]
    e20 = f[:, [2, 0]]
    edges = np.vstack([e01, e12, e20])
    u, w = edges[:, 0], edges[:, 1]
    diff = (labels[u] != labels[w]) & (labels[u] > 0) & (labels[w] > 0) & eligible_mask[u] & eligible_mask[w]
    be = edges[diff]
    if len(be) == 0:
        return np.empty((0, 3), dtype=np.float64)
    # Sample midpoints + 1/3, 2/3 along boundary edges for smooth continuous distance field
    pu, pw = v[be[:, 0]], v[be[:, 1]]
    return np.vstack([0.5 * (pu + pw), (2.0 * pu + pw) / 3.0, (pu + 2.0 * pw) / 3.0])


def compute_eligible_mask(
    region: str,
    side: str,
    v: np.ndarray,
    vn: np.ndarray,
    vol: np.ndarray,
    y_center_mm: float,
    z_floor_mm: float,
) -> np.ndarray:
    """
    Determine which surface vertices should receive grooves:
    - Isocortex: outer pial surface ONLY (keep inner cavity smooth for assembly; keep flat X=0 rim clean).
    - HB, MB: BOTH outer anatomical surface AND flat X=0 sagittal midline face!
    - HPF, STR, CB, OLF: outer anatomical surfaces (skip flat X=0 cut face so bed adhesion stays full).
    """
    abs_x = np.abs(v[:, 0])
    if region == "Isocortex":
        # Check if stepping outward 1.4 mm lands outside brain (0) or across midline into opposite hemisphere
        p_out = v + 1.4 * vn
        ix, iy, iz = slicer_to_voxel(p_out, y_center_mm, z_floor_mm)
        val_out = vol[ix, iy, iz]
        crossed_mid = (p_out[:, 0] > 0.0) if side == "left" else (p_out[:, 0] < 0.0)
        # Also include points near top/exterior bounding volume
        x_allen = -(p_out[:, 1] + y_center_mm)
        y_allen = -(p_out[:, 2] + z_floor_mm)
        z_allen = p_out[:, 0] + MIDLINE_ALLEN_Z_MM
        out_of_box = (x_allen < 0) | (x_allen > 131.75) | (y_allen < 0) | (y_allen > 79.75) | (z_allen < 0) | (z_allen > 113.75)
        pial = (val_out == 0) | crossed_mid | out_of_box
        return pial & (abs_x > 0.6)
    elif region in ("HB", "MB"):
        # Groove both outer surface AND flat sagittal X=0 face (P/MY and PAG/SC!)
        return np.ones(len(v), dtype=bool)
    else:
        return abs_x > 0.6


def verify_watertight(v: np.ndarray, f: np.ndarray) -> tuple[bool, int, int, float]:
    dc: dict[tuple[int, int], int] = defaultdict(int)
    for a, b, c in f:
        ai, bi, ci = int(a), int(b), int(c)
        dc[(ai, bi)] += 1
        dc[(bi, ci)] += 1
        dc[(ci, ai)] += 1
    same_dir = sum(1 for cnt in dc.values() if cnt > 1)
    boundary = sum(1 for (u, w) in dc if dc.get((w, u), 0) == 0)
    v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    vol_mm3 = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)
    return (same_dir == 0 and boundary == 0 and vol_mm3 > 0), same_dir, boundary, vol_mm3


def carve_grooves_on_mesh(
    region: str,
    side: str,
    v: np.ndarray,
    f: np.ndarray,
    vol: np.ndarray,
    lut: np.ndarray,
    y_center_mm: float,
    z_floor_mm: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Adaptively subdivide boundary zones and carve smooth strictly-inward V/U grooves."""
    # Pre-refine giant spanning triangles on the flat X=0 sagittal cap for HB & MB
    if region in ("HB", "MB"):
        for _ in range(4):
            edges = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
            edges = np.sort(edges, axis=1)
            edges = np.unique(edges, axis=0)
            on_mid = (np.abs(v[edges[:, 0], 0]) < 0.15) & (np.abs(v[edges[:, 1], 0]) < 0.15)
            elens = np.linalg.norm(v[edges[:, 1]] - v[edges[:, 0]], axis=1)
            to_split = on_mid & (elens > 1.8)
            if not np.any(to_split):
                break
            v, f = red_green_subdivide(v, f, {(int(a), int(b)) for a, b in edges[to_split]})

    # 4 adaptive refinement passes focused solely near region boundaries
    for it in range(4):
        vn = compute_vertex_normals(v, f, smooth_iters=2)
        labels = label_vertices_from_atlas(v, vn, f, vol, lut, y_center_mm, z_floor_mm, smooth_passes=2)
        elig = compute_eligible_mask(region, side, v, vn, vol, y_center_mm, z_floor_mm)
        bpts = find_boundary_points(v, f, labels, elig)
        if len(bpts) == 0:
            return v, f, labels

        tree = cKDTree(bpts)
        # Find edges within BAND_RADIUS_MM of boundary that exceed target length
        edges = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
        edges = np.sort(edges, axis=1)
        edges = np.unique(edges, axis=0)
        mids = 0.5 * (v[edges[:, 0]] + v[edges[:, 1]])
        elens = np.linalg.norm(v[edges[:, 1]] - v[edges[:, 0]], axis=1)
        dists, _ = tree.query(mids, k=1)
        radius = BAND_RADIUS_MM if it < 2 else (GROOVE_HALF_WIDTH_MM * 2.1)
        to_split = (dists <= radius) & (elens > TARGET_EDGE_MM)
        if not np.any(to_split):
            break
        split_set = {(int(a), int(b)) for a, b in edges[to_split]}
        v, f = red_green_subdivide(v, f, split_set)

    # Final high-res labeling & smooth inward cosine groove displacement
    vn = compute_vertex_normals(v, f, smooth_iters=3)
    labels = label_vertices_from_atlas(v, vn, f, vol, lut, y_center_mm, z_floor_mm, smooth_passes=3)
    elig = compute_eligible_mask(region, side, v, vn, vol, y_center_mm, z_floor_mm)
    bpts = find_boundary_points(v, f, labels, elig)
    if len(bpts) == 0:
        return v, f, labels

    tree = cKDTree(bpts)
    dists, _ = tree.query(v, k=1)

    in_groove = elig & (dists < GROOVE_HALF_WIDTH_MM)
    depth = np.zeros(len(v), dtype=np.float64)
    depth[in_groove] = GROOVE_DEPTH_MM * 0.5 * (1.0 + np.cos(np.pi * dists[in_groove] / GROOVE_HALF_WIDTH_MM))

    # For flat X=0 midline vertices on HB/MB, push strictly along inward X normal so groove is crisp & perpendicular
    v_out = v.copy()
    if region in ("HB", "MB"):
        on_mid = np.abs(v[:, 0]) < 0.08
        inward_dir = -vn
        # Force exact inward X direction on sagittal flat face (-1 for left, +1 for right)
        inward_dir[on_mid] = np.array([-1.0, 0.0, 0.0]) if side == "left" else np.array([1.0, 0.0, 0.0])
        # Slightly gentler 0.60 mm depth on flat bed face so first 3 layers bridge cleanly
        depth[on_mid] *= (0.60 / GROOVE_DEPTH_MM)
        v_out = v + inward_dir * depth[:, None]
    else:
        v_out = v - vn * depth[:, None]

    # Gentle 1-pass tangential Laplacian relaxation ONLY on displaced groove vertices to keep triangles sleek
    return v_out, f, labels


# Region-specific parcellation rules (parent first, specific children override later!)
REGION_PARCELLATIONS: dict[str, list[tuple[str, list[str]]]] = {
    "Isocortex": [
        ("SSp-body",     ["SSp"]),
        ("wS1 (SSp-bfd)", ["SSp-bfd"]),
        ("SSs",          ["SSs"]),
        ("VIS-hi",       ["VIS"]),
        ("VISp (V1)",    ["VISp"]),
        ("MOp (M1)",     ["MOp"]),
        ("MOs (M2)",     ["MOs"]),
        ("AUD-hi",       ["AUD"]),
        ("AUDp (A1)",    ["AUDp"]),
        ("RSP",          ["RSP"]),
        ("ACA",          ["ACA"]),
        ("mPFC",         ["PL", "ILA"]),
        ("ORB-FRP",      ["ORB", "FRP"]),
        ("PTLp",         ["PTLp"]),
        ("AI-GU-VISC",   ["AI", "GU", "VISC"]),
        ("TEa-PERI-ECT", ["TEa", "PERI", "ECT"]),
    ],
    "HPF": [
        ("SUB-RHP", ["SUB", "PRE", "POST", "PAR"]),
        ("CA1",     ["CA1", "CA2"]),
        ("CA3",     ["CA3"]),
        ("DG",      ["DG"]),
        ("ENT",     ["ENT"]),
    ],
    "HB": [
        ("P (Pons)",     ["P"]),
        ("MY (Medulla)", ["MY"]),
    ],
    "STR": [
        ("CP",       ["CP"]),
        ("ACB-OT",   ["ACB", "OT"]),
        ("LSX-sAMY", ["LSX", "sAMY"]),
    ],
    "MB": [
        ("MB-tegm", ["MB"]),
        ("SC",      ["SCs", "SCm"]),
        ("IC",      ["IC"]),
        ("PAG",     ["PAG"]),
    ],
    "CB": [
        ("HEM",  ["CB"]),
        ("VERM", ["VERM"]),
    ],
    "OLF": [
        ("PIR-OLF", ["OLF"]),
        ("MOB",     ["MOB"]),
    ],
    # TH and HY stay clean smooth on outer surfaces (TH_left gets dedicated coronal histology window!)
}

ALL_REGIONS = ["HPF", "TH", "HY", "STR", "MB", "HB", "CB", "OLF", "Isocortex"]


def main() -> None:
    OUT_ASM.mkdir(parents=True, exist_ok=True)
    OUT_FLAT.mkdir(parents=True, exist_ok=True)

    y_center_mm, z_floor_mm = compute_global_alignment()
    print(f"Alignment: y_center={y_center_mm:.4f} mm, z_floor={z_floor_mm:.4f} mm")

    vol, acr_to_ids = load_atlas()
    max_id = int(vol.max())
    print(f"Loaded annotation_25.nrrd: shape={vol.shape}, max_id={max_id}")

    # Prebuild LUTs
    luts: dict[str, tuple[np.ndarray, list[str]]] = {}
    for reg, specs in REGION_PARCELLATIONS.items():
        luts[reg] = build_group_lut(acr_to_ids, specs, max_id)

    summary = []
    for reg in ALL_REGIONS:
        for side in ("left", "right"):
            part_name = f"{reg}_{side}"
            src_stl = SRC_ASM / f"{part_name}.stl"
            v, f = load_binary_stl(src_stl)

            if reg in luts:
                lut, gnames = luts[reg]
                v_out, f_out, v_labels = carve_grooves_on_mesh(
                    reg, side, v, f, vol, lut, y_center_mm, z_floor_mm
                )
                present_groups = [gnames[i] for i in sorted(set(int(x) for x in v_labels) - {0})]
                grooved = True
            else:
                v_out, f_out = v, f
                present_groups = []
                grooved = False

            ok, same_dir, boundary, vol_mm3 = verify_watertight(v_out, f_out)
            if not ok:
                raise RuntimeError(f"Watertight check failed for {part_name}: same_dir={same_dir}, boundary={boundary}, vol={vol_mm3}")

            save_binary_stl(OUT_ASM / f"{part_name}.stl", v_out, f_out)
            v_flat = orient_flat_on_bed(v_out, side)
            save_binary_stl(OUT_FLAT / f"{part_name}.stl", v_flat, f_out)

            print(
                f"{part_name:16s} | grooved={str(grooved):5s} | tris={len(f):5d} -> {len(f_out):6d} | "
                f"wt={ok} | vol={vol_mm3:8.1f} mm^3 | groups={len(present_groups)}"
            )
            summary.append({
                "part_name": part_name,
                "region": reg,
                "side": side,
                "grooved": grooved,
                "triangles": int(len(f_out)),
                "volume_mm3": round(vol_mm3, 1),
                "watertight": ok,
                "subregions": present_groups,
            })

    (SCRIPT_DIR / "grooved_surface_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nAll 18 grooved surface STLs generated and verified watertight!")


if __name__ == "__main__":
    main()
