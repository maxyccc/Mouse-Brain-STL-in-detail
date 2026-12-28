"""
Build a 3D-printable, disassemblable multi-part Allen CCFv3 mouse brain toy.

Features:
- Uses official Allen Institute CCFv3 (ccf_2017) structure meshes.
- Scales to 10x life size (~132 mm long, palm-sized for FDM printing).
- Maps to standard Z-up slicer coordinates (SO(3) proper rotation, det=+1):
    X = Left (-X) to Right (+X), exact sagittal midline at X = 0
    Y = Posterior (-Y) to Anterior (+Y)
    Z = Ventral (0) to Dorsal (+Z)
- Filters tiny detached noise/nerve-root fragments (< 500 mm^3 raw; < 150 mm^3 post-cut).
- Closes all open boundary loops cleanly to guarantee strict 2-manifold watertight meshes.
- Subtracts inner regions with 0.35 mm physical assembly clearance via Manifold3D CSG.
- Splits every region cleanly at X = 0 into Left and Right hemispheres with flat mating faces.
- Exports:
    1) stl_assembled/     : 18 STLs in unified anatomical Z-up coordinates
    2) stl_flat_on_bed/   : 18 STLs pre-rotated with flat sagittal cut face on Z = 0
    3) mouse_brain_puzzle.3mf : color-coded multi-part 3MF with official Allen CCFv3 hex colors
    4) manifest.json      : exact dimensions, volumes, triangle counts, watertightness & collision audit
"""

from __future__ import annotations

import json
import sys
import zipfile
from collections import defaultdict, deque
from pathlib import Path
import xml.etree.ElementTree as ET

# Append workspace .pydeps AFTER system site-packages so JS311 numpy/scipy stay consistent
SCRIPT_DIR = Path(__file__).resolve().parent
PYDEPS = SCRIPT_DIR / ".pydeps"
if PYDEPS.exists() and str(PYDEPS) not in sys.path:
    sys.path.append(str(PYDEPS))

import numpy as np
import trimesh
import manifold3d as m3d

# --- CONFIGURATION ---
RAW_DIR = SCRIPT_DIR / "raw_meshes"
OUT_ASSEMBLED = SCRIPT_DIR / "stl_assembled"
OUT_FLAT = SCRIPT_DIR / "stl_flat_on_bed"
OUT_3MF = SCRIPT_DIR / "mouse_brain_puzzle.3mf"
OUT_MANIFEST = SCRIPT_DIR / "manifest.json"

# Allen CCFv3 meshes are in micrometers (~13,200 um long).
# 0.01 = 10x life size (~132 mm long, palm-sized for FDM printing).
SCALE_UM_TO_MM = 0.01

# Exact voxel-centered sagittal midline in Allen CCFv3 (456 voxels * 25 um):
# (456 - 1) * 25 / 2 = 5687.5 um = 56.875 mm
MIDLINE_ALLEN_Z_MM = 56.875

# Physical gap (mm) carved between adjacent parts so FDM prints fit without binding.
CLEARANCE_MM = 0.35

# Minimum volume thresholds (mm^3) to remove microscopic stray fragments / slivers.
MIN_RAW_COMP_VOL_MM3 = 500.0
MIN_FINAL_COMP_VOL_MM3 = 150.0

# Regions ordered INNER / CORE -> OUTER (matches user prompt; no further split of SSp/VISp).
REGIONS = [
    ("HPF",       1089, "Hippocampal formation", "#7ED04B"),
    ("TH",         549, "Thalamus",              "#FF7080"),
    ("HY",        1097, "Hypothalamus",          "#E64438"),
    ("STR",        477, "Striatum",              "#98D6F9"),
    ("MB",         313, "Midbrain",              "#FF64FF"),
    ("HB",        1065, "Hindbrain (Pons + Medulla)", "#FF9B88"),
    ("CB",         512, "Cerebellum",            "#F0F080"),
    ("OLF",        698, "Olfactory areas",       "#9AD2BD"),
    ("Isocortex",  315, "Cerebral cortex (Isocortex)", "#70FF71"),
]


def load_obj_raw(path: Path) -> tuple[np.ndarray, np.ndarray]:
    verts, faces = [], []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("v "):
                parts = line.split()
                verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif line.startswith("f "):
                parts = line.split()[1:4]
                faces.append([int(p.split("/")[0]) - 1 for p in parts])
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int32)


def allen_to_slicer_coords(v_um: np.ndarray, y_center_mm: float, z_floor_mm: float) -> np.ndarray:
    """
    Proper SO(3) rotation (det = +1) from Allen CCFv3 (um) to Z-up slicer space (mm):
      X_new =  (Z_allen * 0.01) - MIDLINE_ALLEN_Z_MM   [Left < 0, Right > 0, midline = 0]
      Y_new = -(X_allen * 0.01) - y_center_mm          [Posterior < 0, Anterior > 0]
      Z_new = -(Y_allen * 0.01) - z_floor_mm           [Ventral = 0, Dorsal > 0]
    """
    v_mm = v_um * SCALE_UM_TO_MM
    out = np.empty_like(v_mm)
    out[:, 0] = v_mm[:, 2] - MIDLINE_ALLEN_Z_MM
    out[:, 1] = -v_mm[:, 0] - y_center_mm
    out[:, 2] = -v_mm[:, 1] - z_floor_mm
    return out


def merge_vertices_and_clean(v: np.ndarray, f: np.ndarray, decimals: int = 5) -> tuple[np.ndarray, np.ndarray]:
    vr = np.round(v, decimals)
    _, uniq_idx, inv = np.unique(vr, axis=0, return_index=True, return_inverse=True)
    # Keep original unrounded coordinates for unique vertices
    v_new = v[uniq_idx]
    f_new = inv[f].astype(np.int32)
    # Drop degenerate triangles
    good = (f_new[:, 0] != f_new[:, 1]) & (f_new[:, 1] != f_new[:, 2]) & (f_new[:, 2] != f_new[:, 0])
    f_new = f_new[good]
    return v_new, f_new


def split_components(v: np.ndarray, f: np.ndarray) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Split mesh into connected components and compute absolute signed volume."""
    n = len(v)
    parent = np.arange(n, dtype=np.int32)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, c in f:
        ra, rb, rc = find(int(a)), find(int(b)), find(int(c))
        if rb != ra:
            parent[rb] = ra
        if rc != ra:
            parent[rc] = ra

    comp_faces: dict[int, list[int]] = defaultdict(list)
    for fi, tri in enumerate(f):
        comp_faces[find(int(tri[0]))].append(fi)

    comps = []
    for fis in comp_faces.values():
        fs = f[fis]
        used_v, inv = np.unique(fs, return_inverse=True)
        vs = v[used_v]
        fs_local = inv.reshape(-1, 3).astype(np.int32)
        v0, v1, v2 = vs[fs_local[:, 0]], vs[fs_local[:, 1]], vs[fs_local[:, 2]]
        vol = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)
        comps.append((vs, fs_local, abs(vol)))
    comps.sort(key=lambda item: item[2], reverse=True)
    return comps


def fix_winding_bfs(f: np.ndarray) -> tuple[np.ndarray, int]:
    """Ensure consistent face winding across all shared edges via BFS."""
    f = f.copy()
    uedge: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
    for fi, (a, b, c) in enumerate(f):
        ai, bi, ci = int(a), int(b), int(c)
        for u, w in ((ai, bi), (bi, ci), (ci, ai)):
            key = (u, w) if u < w else (w, u)
            d = 1 if u < w else -1
            uedge[key].append((fi, d))

    adj: dict[int, list[tuple[int, bool]]] = defaultdict(list)
    for items in uedge.values():
        if len(items) == 2:
            (f1, d1), (f2, d2) = items
            same_dir = (d1 == d2)
            adj[f1].append((f2, same_dir))
            adj[f2].append((f1, same_dir))

    visited = np.zeros(len(f), dtype=bool)
    flip = np.zeros(len(f), dtype=bool)
    for start in range(len(f)):
        if visited[start]:
            continue
        visited[start] = True
        q = deque([start])
        while q:
            u = q.popleft()
            for nb, same_dir in adj[u]:
                need_flip = bool(flip[u]) ^ same_dir
                if not visited[nb]:
                    visited[nb] = True
                    flip[nb] = need_flip
                    q.append(nb)

    f[flip] = f[flip][:, [0, 2, 1]]
    return f, int(flip.sum())


def close_boundary_loops(v: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """
    Close all open directed boundary loops with centroid fan triangles,
    preserving outward winding across shared half-edges (including splitting
    any figure-8 pinch loops cleanly into simple cycles).
    """
    edge_counts: dict[tuple[int, int], int] = defaultdict(int)
    for a, b, c in f:
        ai, bi, ci = int(a), int(b), int(c)
        edge_counts[(ai, bi)] += 1
        edge_counts[(bi, ci)] += 1
        edge_counts[(ci, ai)] += 1

    adj: dict[int, list[int]] = defaultdict(list)
    b_edges = []
    for (u, w), cnt in edge_counts.items():
        if edge_counts.get((w, u), 0) == 0:
            adj[u].append(w)
            b_edges.append((u, w))

    if not b_edges:
        return v, f, 0

    used_edges: set[tuple[int, int]] = set()
    new_verts = list(v)
    new_faces = list(f)
    loops_closed = 0

    for u, w in b_edges:
        if (u, w) in used_edges:
            continue
        # Trace walk and extract simple cycles whenever a vertex repeats
        path = [u, w]
        used_edges.add((u, w))
        pos = {u: 0, w: 1}
        cur = w
        safety = 0
        while safety < 10000:
            safety += 1
            nxt = None
            for cand in adj.get(cur, []):
                if (cur, cand) not in used_edges:
                    nxt = cand
                    break
            if nxt is None:
                break
            used_edges.add((cur, nxt))
            if nxt in pos:
                cycle = path[pos[nxt]:]
                # Cap this simple cycle
                if len(cycle) == 3:
                    a, b, c = cycle
                    new_faces.append([b, a, c])
                    loops_closed += 1
                elif len(cycle) > 3:
                    c_idx = len(new_verts)
                    centroid = np.mean(v[cycle], axis=0)
                    new_verts.append(centroid)
                    k = len(cycle)
                    for i in range(k):
                        vi = cycle[i]
                        vj = cycle[(i + 1) % k]
                        new_faces.append([vj, vi, c_idx])
                    loops_closed += 1
                # Pop cycle back to nxt and continue if unused edges remain at nxt
                for rv in path[pos[nxt] + 1:]:
                    pos.pop(rv, None)
                path = path[:pos[nxt] + 1]
                cur = nxt
            else:
                pos[nxt] = len(path)
                path.append(nxt)
                cur = nxt

    v_out = np.asarray(new_verts, dtype=np.float64)
    f_out = np.asarray(new_faces, dtype=np.int32)
    return v_out, f_out, loops_closed


def ensure_positive_volume(v: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    vol = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)
    if vol < 0:
        f = f[:, [0, 2, 1]].copy()
    return v, f


def mesh_to_manifold(v: np.ndarray, f: np.ndarray) -> m3d.Manifold:
    v, f = ensure_positive_volume(v, f)
    mesh = m3d.Mesh(
        vert_properties=np.ascontiguousarray(v, dtype=np.float32),
        tri_verts=np.ascontiguousarray(f, dtype=np.uint32),
    )
    mesh.merge()
    man = m3d.Manifold(mesh)
    if man.status() != m3d.Error.NoError or man.num_tri() == 0:
        raise RuntimeError(f"Manifold construction failed: status={man.status()}, tris={man.num_tri()}")
    return man


def manifold_to_vf(man: m3d.Manifold) -> tuple[np.ndarray, np.ndarray]:
    mesh = man.to_mesh()
    v = np.asarray(mesh.vert_properties[:, :3], dtype=np.float64)
    f = np.asarray(mesh.tri_verts, dtype=np.int32)
    return v, f


def manifold_to_trimesh(man: m3d.Manifold) -> trimesh.Trimesh:
    v, f = manifold_to_vf(man)
    return trimesh.Trimesh(vertices=v, faces=f, process=False)


def filter_manifold_components(man: m3d.Manifold, min_vol_mm3: float) -> m3d.Manifold:
    """Decompose a Manifold into connected components and keep only solids >= min_vol_mm3."""
    parts = man.decompose()
    kept = [p for p in parts if p.volume() >= min_vol_mm3]
    if not kept:
        # Fallback: keep largest if everything is smaller
        parts.sort(key=lambda p: p.volume(), reverse=True)
        kept = parts[:1]
    result = kept[0]
    for p in kept[1:]:
        result = result + p
    return result


def compute_smooth_vertex_normals(v: np.ndarray, f: np.ndarray, smooth_iters: int = 2) -> np.ndarray:
    """Angle-weighted vertex normals with optional Laplacian smoothing to avoid crease fold-overs."""
    v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fn_norm = np.linalg.norm(fn, axis=1, keepdims=True)
    fn_unit = fn / np.maximum(fn_norm, 1e-12)

    # Interior angles at each vertex of each triangle
    e01 = v1 - v0
    e02 = v2 - v0
    e12 = v2 - v1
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
        # Build vertex neighbor sums via edges
        edges = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
        edges = np.vstack([edges, edges[:, ::-1]])
        deg = np.bincount(edges[:, 0], minlength=len(v)).astype(np.float64)
        deg = np.maximum(deg, 1.0)
        for _ in range(smooth_iters):
            acc = np.zeros_like(vn)
            np.add.at(acc, edges[:, 0], vn[edges[:, 1]])
            vn = 0.5 * vn + 0.5 * (acc / deg[:, None])
            vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)

    return vn


def inflate_manifold(man: m3d.Manifold, offset_mm: float) -> m3d.Manifold:
    """
    Create a slightly expanded watertight Manifold for physical assembly clearance.
    Uses smooth angle-weighted vertex normals and validates volume expansion via Manifold3D.
    """
    v, f = manifold_to_vf(man)
    vn = compute_smooth_vertex_normals(v, f, smooth_iters=3)
    v_inf = v + vn * offset_mm
    orig_vol = man.volume()
    try:
        m_inf = mesh_to_manifold(v_inf, f)
        if m_inf.volume() > orig_vol:
            # Union with original guarantees the inflated shell strictly encloses the original
            return m_inf + man
    except Exception as exc:
        print(f"   [warn] direct inflation failed ({exc}), retrying with extra normal smoothing")

    vn2 = compute_smooth_vertex_normals(v, f, smooth_iters=8)
    m_inf = mesh_to_manifold(v + vn2 * offset_mm, f)
    return m_inf + man


def split_hemispheres(man: m3d.Manifold) -> tuple[m3d.Manifold, m3d.Manifold]:
    """Slice a Manifold along the exact sagittal midline X = 0."""
    size = 400.0
    left_box = m3d.Manifold.cube([size, size, size], center=True).translate([-size / 2.0, 0.0, 0.0])
    right_box = m3d.Manifold.cube([size, size, size], center=True).translate([size / 2.0, 0.0, 0.0])
    left = man ^ left_box
    right = man ^ right_box
    return left, right


def orient_flat_on_bed(mesh: trimesh.Trimesh, side: str) -> trimesh.Trimesh:
    """
    Rotate a hemisphere part with a proper SO(3) rotation (det = +1) so its
    flat sagittal cut face (X = 0) lies flat on Z = 0, centered in XY.
      Left  (x <= 0): (x, y, z) -> ( z, y, -x)   [det = +1]
      Right (x >= 0): (x, y, z) -> (-z, y,  x)   [det = +1]
    """
    v = mesh.vertices.copy()
    if side == "left":
        v_rot = np.column_stack([v[:, 2], v[:, 1], -v[:, 0]])
    else:
        v_rot = np.column_stack([-v[:, 2], v[:, 1], v[:, 0]])
    # Center X and Y on build plate origin, rest bottom exactly on Z = 0
    v_rot[:, 0] -= 0.5 * (v_rot[:, 0].min() + v_rot[:, 0].max())
    v_rot[:, 1] -= 0.5 * (v_rot[:, 1].min() + v_rot[:, 1].max())
    v_rot[:, 2] -= v_rot[:, 2].min()
    return trimesh.Trimesh(vertices=v_rot, faces=mesh.faces.copy(), process=False)


def export_colored_3mf(parts: list[dict], out_path: Path) -> None:
    """
    Write a standards-compliant multi-part .3mf assembly with official Allen CCFv3
    base materials & named objects (opens cleanly in Bambu Studio, PrusaSlicer,
    OrcaSlicer, Cura, and Windows 3D Viewer).
    """
    ns_core = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
    ET.register_namespace("", ns_core)

    model = ET.Element(f"{{{ns_core}}}model", {
        "unit": "millimeter",
        "xml:lang": "en-US",
    })
    ET.SubElement(model, f"{{{ns_core}}}metadata", {"name": "Title"}).text = (
        "Allen CCFv3 Disassemblable Mouse Brain Puzzle (10x Scale)"
    )
    ET.SubElement(model, f"{{{ns_core}}}metadata", {"name": "Designer"}).text = (
        "Generated from Allen Institute Mouse Brain CCFv3 (ccf_2017)"
    )

    resources = ET.SubElement(model, f"{{{ns_core}}}resources")
    basemats = ET.SubElement(resources, f"{{{ns_core}}}basematerials", {"id": "1"})

    # Unique material per region
    region_mat_idx: dict[str, int] = {}
    for p in parts:
        reg = p["region"]
        if reg not in region_mat_idx:
            region_mat_idx[reg] = len(region_mat_idx)
            ET.SubElement(basemats, f"{{{ns_core}}}base", {
                "name": f"{reg} - {p['full_name']}",
                "displaycolor": p["color_hex"].upper(),
            })

    build = ET.SubElement(model, f"{{{ns_core}}}build")

    obj_id = 2
    for p in parts:
        mesh: trimesh.Trimesh = p["mesh_assembled"]
        mat_idx = region_mat_idx[p["region"]]
        obj = ET.SubElement(resources, f"{{{ns_core}}}object", {
            "id": str(obj_id),
            "name": p["part_name"],
            "type": "model",
            "pid": "1",
            "pindex": str(mat_idx),
        })
        m_el = ET.SubElement(obj, f"{{{ns_core}}}mesh")
        verts_el = ET.SubElement(m_el, f"{{{ns_core}}}vertices")
        for x, y, z in mesh.vertices:
            ET.SubElement(verts_el, f"{{{ns_core}}}vertex", {
                "x": f"{x:.4f}", "y": f"{y:.4f}", "z": f"{z:.4f}"
            })
        tris_el = ET.SubElement(m_el, f"{{{ns_core}}}triangles")
        for a, b, c in mesh.faces:
            ET.SubElement(tris_el, f"{{{ns_core}}}triangle", {
                "v1": str(int(a)), "v2": str(int(b)), "v3": str(int(c))
            })
        ET.SubElement(build, f"{{{ns_core}}}item", {"objectid": str(obj_id)})
        obj_id += 1

    model_xml = ET.tostring(model, encoding="utf-8", xml_declaration=True)

    content_types = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>'
        '</Types>'
    )
    rels = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Target="/3D/3dmodel.model" Id="rel0" '
        'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>'
        '</Relationships>'
    )

    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", rels)
        zf.writestr("3D/3dmodel.model", model_xml)


def main() -> None:
    OUT_ASSEMBLED.mkdir(parents=True, exist_ok=True)
    OUT_FLAT.mkdir(parents=True, exist_ok=True)

    # Compute consistent global bounding alignment from root mesh
    root_path = RAW_DIR / "root_997.obj"
    v_root, _ = load_obj_raw(root_path)
    v_root_mm = v_root * SCALE_UM_TO_MM
    # Before centering: Y_new = -X_allen_mm, Z_new = -Y_allen_mm
    y_center_mm = 0.5 * ((-v_root_mm[:, 0]).min() + (-v_root_mm[:, 0]).max())
    z_floor_mm = (-v_root_mm[:, 1]).min()
    print(f"Global alignment: midline_allen_z={MIDLINE_ALLEN_Z_MM:.3f} mm, y_center={y_center_mm:.2f} mm, z_floor={z_floor_mm:.2f} mm")

    placed_inflated: list[m3d.Manifold] = []
    exported_parts: list[dict] = []
    final_manifolds: list[tuple[str, m3d.Manifold]] = []

    for acronym, sid, full_name, color_hex in REGIONS:
        obj_path = RAW_DIR / f"{acronym}_{sid}.obj"
        print(f"\n=== Processing {acronym} ({full_name}) ===")
        v_raw, f_raw = load_obj_raw(obj_path)
        v_rot = allen_to_slicer_coords(v_raw, y_center_mm, z_floor_mm)
        v_clean, f_clean = merge_vertices_and_clean(v_rot, f_raw)

        # Keep only major anatomical components before hole-capping
        comps = split_components(v_clean, f_clean)
        major_manifolds = []
        dropped = 0
        for vs, fs, vol in comps:
            if vol < MIN_RAW_COMP_VOL_MM3:
                dropped += 1
                continue
            fs_fixed, n_flipped = fix_winding_bfs(fs)
            vs_cap, fs_cap, n_loops = close_boundary_loops(vs, fs_fixed)
            vs_cap, fs_cap = merge_vertices_and_clean(vs_cap, fs_cap)
            man_comp = mesh_to_manifold(vs_cap, fs_cap)
            major_manifolds.append(man_comp)
            print(f"   kept raw comp: vol={man_comp.volume():.1f} mm^3, flipped={n_flipped}, closed_loops={n_loops}")
        print(f"   dropped {dropped} tiny raw fragments (< {MIN_RAW_COMP_VOL_MM3:.0f} mm^3)")

        region_man = major_manifolds[0]
        for mc in major_manifolds[1:]:
            region_man = region_man + mc
        raw_vol = region_man.volume()

        # Subtract all previously placed (inner) parts inflated by CLEARANCE_MM
        if placed_inflated:
            cutter = placed_inflated[0]
            for pi in placed_inflated[1:]:
                cutter = cutter + pi
            region_man = region_man - cutter
            region_man = filter_manifold_components(region_man, MIN_FINAL_COMP_VOL_MM3)

        cut_vol = region_man.volume()
        print(f"   after clearance cuts: vol={cut_vol:.1f} mm^3 (kept {100.0 * cut_vol / raw_vol:.1f}% of raw)")

        # Record inflated version of this region for outer shells
        placed_inflated.append(inflate_manifold(region_man, CLEARANCE_MM))

        # Split along sagittal midline X = 0
        left_man, right_man = split_hemispheres(region_man)
        for side, hman in (("left", left_man), ("right", right_man)):
            hman = filter_manifold_components(hman, MIN_FINAL_COMP_VOL_MM3)
            if hman.num_tri() == 0 or hman.volume() <= 0:
                print(f"   [WARN] {acronym}_{side} is empty!")
                continue
            part_name = f"{acronym}_{side}"
            tm_asm = manifold_to_trimesh(hman)
            tm_flat = orient_flat_on_bed(tm_asm, side)

            # Measure flat sagittal contact area (triangles resting on Z <= 0.05 mm in flat orientation)
            flat_z = tm_flat.vertices[tm_flat.faces, 2]
            on_bed = np.all(flat_z <= 0.05, axis=1)
            bed_area_mm2 = float(tm_flat.area_faces[on_bed].sum())

            asm_path = OUT_ASSEMBLED / f"{part_name}.stl"
            flat_path = OUT_FLAT / f"{part_name}.stl"
            tm_asm.export(asm_path)
            tm_flat.export(flat_path)

            ext = tm_flat.extents
            n_comps = len(hman.decompose())
            print(
                f"   exported {part_name:16s} | vol={hman.volume():8.1f} mm^3 | "
                f"tris={hman.num_tri():6d} | wt={tm_asm.is_watertight} | comps={n_comps} | "
                f"flat_dims=({ext[0]:5.1f} x {ext[1]:5.1f} x {ext[2]:5.1f}) mm | bed_area={bed_area_mm2:6.1f} mm^2"
            )

            exported_parts.append({
                "part_name": part_name,
                "region": acronym,
                "side": side,
                "full_name": full_name,
                "color_hex": color_hex,
                "volume_mm3": round(float(hman.volume()), 2),
                "est_pla_grams_15pct_infill": round(float(hman.volume()) * 0.00033, 1),
                "triangles": int(hman.num_tri()),
                "components": int(n_comps),
                "is_watertight": bool(tm_asm.is_watertight),
                "is_volume": bool(tm_asm.is_volume),
                "assembled_bounds_mm": np.round(tm_asm.bounds, 2).tolist(),
                "flat_bed_extents_mm": [round(float(x), 2) for x in ext],
                "sagittal_bed_contact_mm2": round(bed_area_mm2, 1),
                "stl_assembled": str(asm_path.relative_to(SCRIPT_DIR)),
                "stl_flat_on_bed": str(flat_path.relative_to(SCRIPT_DIR)),
                "mesh_assembled": tm_asm,
            })
            final_manifolds.append((part_name, hman))

    # --- EXACT PAIRWISE COLLISION AUDIT ---
    print("\n=== Running Exact Pairwise 3D Collision Audit ===")
    collisions = []
    n_parts = len(final_manifolds)
    for i in range(n_parts):
        name_i, man_i = final_manifolds[i]
        for j in range(i + 1, n_parts):
            name_j, man_j = final_manifolds[j]
            inter = man_i ^ man_j
            ivol = float(inter.volume())
            if ivol > 1e-4:
                collisions.append((name_i, name_j, ivol))
                print(f"   [COLLISION] {name_i} vs {name_j}: {ivol:.4f} mm^3")
    if not collisions:
        print(f"   PASS: 0 collisions across all {n_parts * (n_parts - 1) // 2} part pairs (0.0000 mm^3 overlap)!")

    # --- EXPORT COLOR-CODED 3MF ---
    print(f"\n=== Exporting Color-Coded 3MF: {OUT_3MF.name} ===")
    export_colored_3mf(exported_parts, OUT_3MF)
    print(f"   3MF size: {OUT_3MF.stat().st_size / (1024 * 1024):.2f} MB")

    # --- SAVE MANIFEST ---
    manifest_parts = [{k: v for k, v in p.items() if k != "mesh_assembled"} for p in exported_parts]
    manifest = {
        "scale_factor": 10.0,
        "clearance_mm": CLEARANCE_MM,
        "midline_allen_z_mm": MIDLINE_ALLEN_Z_MM,
        "total_parts": len(manifest_parts),
        "total_volume_cm3": round(sum(p["volume_mm3"] for p in manifest_parts) / 1000.0, 2),
        "pairwise_collisions": collisions,
        "parts": manifest_parts,
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nDone! Manifest saved to {OUT_MANIFEST.name}")


if __name__ == "__main__":
    main()
