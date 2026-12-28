"""
Step 2: Build the Left-Hemisphere Coronal "Histology Window" splits for MB_left and TH_left,
with crisp 0.90 mm wide x 0.60 mm deep (3-layer) anatomical nucleus outlines:
  - MB_left @ X_allen = 84.00 mm (ix=336): VTA, SNr, PAG, SC (SCs+SCm), RN
  - TH_left @ X_allen = 72.50 mm (ix=290): VPM, VPL, LGd, LP, PO, MD, RT

Outputs (in ./histology_windows/):
  - Monochrome engraved STLs (assembled + coronal-face-down on Z=0)
  - Matching exact non-overlapping 0.60 mm Black PLA inlay STLs (layers 1-3 only!)
  - histology_windows_dual_color.3mf (1-click 2-color Gray + Black plate, 3 swaps total!)
  - histology_slices_meta.json (for labeled key diagram rendering)
"""

from __future__ import annotations

import gzip
import json
import struct
import sys
import zipfile
from pathlib import Path
import xml.etree.ElementTree as ET

SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR = SCRIPT_DIR.parent / "mouse_brain_toy"
PYDEPS = BASE_DIR / ".pydeps"
if PYDEPS.exists() and str(PYDEPS) not in sys.path:
    sys.path.append(str(PYDEPS))

import numpy as np
from scipy.ndimage import gaussian_filter, zoom
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import manifold3d as m3d

RAW_DIR = BASE_DIR / "raw_meshes"
SRC_GROOVED_ASM = SCRIPT_DIR / "stl_assembled"
CACHE_DIR = SCRIPT_DIR / "atlas_cache"
OUT_HIST = SCRIPT_DIR / "histology_windows"

SCALE_UM_TO_MM = 0.01
MIDLINE_ALLEN_Z_MM = 56.875
VOXEL_MM = 0.25

# Line width & depth for face-down 3-layer black inlay (0.20 mm layers -> 3 swaps total!)
INLAY_WIDTH_MM = 0.90
INLAY_DEPTH_MM = 0.60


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
    tris = v[f]
    e1 = tris[:, 1] - tris[:, 0]
    e2 = tris[:, 2] - tris[:, 0]
    fn = np.cross(e1, e2)
    fn = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    dt = np.dtype([("normal", "<f4", (3,)), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    arr = np.zeros(len(f), dtype=dt)
    arr["normal"] = fn.astype(np.float32)
    arr["v"] = tris.astype(np.float32)
    header = b"Allen CCFv3 Coronal Histology Window (10x Scale)".ljust(80, b"\x00")
    with open(path, "wb") as fp:
        fp.write(header)
        fp.write(struct.pack("<I", len(f)))
        fp.write(arr.tobytes())


def vf_to_manifold(v: np.ndarray, f: np.ndarray) -> m3d.Manifold:
    mesh = m3d.Mesh(
        vert_properties=np.ascontiguousarray(v, dtype=np.float32),
        tri_verts=np.ascontiguousarray(f, dtype=np.uint32),
    )
    mesh.merge()
    man = m3d.Manifold(mesh)
    if man.status() != m3d.Error.NoError or man.num_tri() == 0:
        raise RuntimeError(f"Manifold error: {man.status()}")
    return man


def manifold_to_vf(man: m3d.Manifold) -> tuple[np.ndarray, np.ndarray]:
    mesh = man.to_mesh()
    return np.asarray(mesh.vert_properties[:, :3], dtype=np.float64), np.asarray(mesh.tri_verts, dtype=np.int32)


def keep_major(man: m3d.Manifold, min_vol: float = 100.0) -> m3d.Manifold:
    parts = [p for p in man.decompose() if p.volume() >= min_vol]
    if not parts:
        parts = sorted(man.decompose(), key=lambda p: p.volume(), reverse=True)[:1]
    out = parts[0]
    for p in parts[1:]:
        out = out + p
    return out


def compute_global_alignment() -> tuple[float, float]:
    verts = []
    with open(RAW_DIR / "root_997.obj", "r", encoding="utf-8") as fp:
        for line in fp:
            if line.startswith("v "):
                p = line.split()
                verts.append([float(p[1]) * SCALE_UM_TO_MM, float(p[2]) * SCALE_UM_TO_MM])
    arr = np.asarray(verts, dtype=np.float64)
    return float(0.5 * ((-arr[:, 0]).min() + (-arr[:, 0]).max())), float((-arr[:, 1]).min())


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


def extract_smooth_2d_rings(
    vol_slice_2d: np.ndarray,
    acr_to_ids: dict[str, set[int]],
    nuclei_specs: list[tuple[str, list[str]]],
    z_floor_mm: float,
    half_width_mm: float,
) -> tuple[m3d.CrossSection, list[dict]]:
    """
    Extract smooth 2D CrossSection outline rings in (X_slicer, Z_slicer) plane
    for each target nucleus on the left hemisphere (iz < 228).
    """
    # Slice shape: (320, 228) where axis 0 = iy (DV), axis 1 = iz (LR left hemisphere)
    ny, nz = vol_slice_2d.shape
    up = 2  # 0.125 mm upsampled grid for smooth contours

    ring_union: m3d.CrossSection | None = None
    nuclei_meta = []

    fig_tmp, ax_tmp = plt.subplots()
    for label, acrs in nuclei_specs:
        ids = set()
        for a in acrs:
            ids |= acr_to_ids[a]
        mask = np.isin(vol_slice_2d, np.array(sorted(ids), dtype=np.uint32)).astype(np.float64)
        area_mm2 = float(mask.sum()) * (VOXEL_MM ** 2)
        if area_mm2 < 5.0:
            continue

        # Upsample + smooth binary mask for crisp vector-like contour curves
        mask_hi = zoom(mask, up, order=1)
        mask_sm = gaussian_filter(mask_hi, sigma=1.8)

        # Coordinate grids in slicer (X_slicer, Z_slicer) mm
        iz_hi = np.linspace(0, nz - 1, nz * up)
        iy_hi = np.linspace(0, ny - 1, ny * up)
        xs = iz_hi * VOXEL_MM - MIDLINE_ALLEN_Z_MM
        zs = -(iy_hi * VOXEL_MM) - z_floor_mm

        cs_plot = ax_tmp.contour(xs, zs, mask_sm, levels=[0.5])
        polys = []
        for seg in cs_plot.allsegs[0]:
            if len(seg) < 6:
                continue
            # Subsample slightly if huge while keeping ~0.35 mm point spacing
            pts = seg[::2] if len(seg) > 80 else seg
            # Compute signed area to enforce CCW outer orientation
            x, y = pts[:, 0], pts[:, 1]
            s_area = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
            if abs(s_area) < 3.0:
                continue
            if s_area < 0:
                pts = pts[::-1]
            polys.append(pts.tolist())

        if not polys:
            continue

        sec = m3d.CrossSection(polys)
        outer = sec.offset(half_width_mm, m3d.JoinType.Round, quality=16)
        inner = sec.offset(-half_width_mm, m3d.JoinType.Round, quality=16)
        ring = outer - inner
        ring_union = ring if ring_union is None else (ring_union + ring)

        # Centroid in (X_slicer, Z_slicer) for key diagram labeling
        yy, zz = np.nonzero(mask > 0.5)
        cx = float(zz.mean() * VOXEL_MM - MIDLINE_ALLEN_Z_MM)
        cz = float(-(yy.mean() * VOXEL_MM) - z_floor_mm)
        nuclei_meta.append({
            "label": label,
            "area_mm2": round(area_mm2, 1),
            "centroid_xz_mm": [round(cx, 2), round(cz, 2)],
            "contours_xz": [np.round(np.asarray(p), 2).tolist() for p in polys],
        })

    plt.close(fig_tmp)
    if ring_union is None:
        raise RuntimeError("No valid nucleus contours found on slice!")
    return ring_union, nuclei_meta


def extrude_rings_in_coronal_plane(rings_xz: m3d.CrossSection, y_start: float, height: float) -> m3d.Manifold:
    """
    Extrude a 2D CrossSection defined in (X, Z) along +Y from y_start to y_start + height.
    CrossSection lives in (u, v) = (X, Z); extrude(height) puts w in [0, height].
    Transform (u, v, w) -> (u, y_start + w, v):
      Notice det([[1,0,0],[0,0,1],[0,1,0]]) = -1, so use (u, -v, w) -> (u, y_start + w, -v)?
      Simpler: proper rotation around X by -90 deg maps (x, y, z) -> (x, z, -y) [det = +1],
      so mirror input v -> -v BEFORE extruding, then rotate(-90, 0, 0) maps (x, -z, w) -> (x, w, z)!
    """
    # Mirror Y_2d -> -Y_2d via CrossSection.mirror([0, 1]) so after rotate(-90, 0, 0), Z_3d = +Z_slicer!
    mirrored = rings_xz.mirror([0.0, 1.0])
    man = m3d.Manifold.extrude(mirrored, height)
    man = man.rotate([-90.0, 0.0, 0.0]).translate([0.0, y_start, 0.0])
    return man


def orient_coronal_face_on_bed(v: np.ndarray, y_cut: float, half: str) -> np.ndarray:
    """
    Proper SO(3) rotation (det = +1) placing the flat coronal cut face (Y = y_cut) on Z = 0:
      ant  (Y >= y_cut): (x, y, z) -> (x, -z,  y - y_cut)  [det = +1]
      post (Y <= y_cut): (x, y, z) -> (x,  z,  y_cut - y)  [det = +1]
    """
    if half == "ant":
        return np.column_stack([v[:, 0], -v[:, 2], v[:, 1] - y_cut])
    else:
        return np.column_stack([v[:, 0], v[:, 2], y_cut - v[:, 1]])


def export_dual_color_3mf(groups: list[dict], out_path: Path) -> None:
    """
    Export a Bambu Studio / PrusaSlicer / OrcaSlicer compatible multi-part 2-color .3mf
    where each cutaway part is an assembly of Gray body + 3-layer Black inlay (0 overlap!).
    """
    ns_core = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
    ET.register_namespace("", ns_core)
    model = ET.Element(f"{{{ns_core}}}model", {"unit": "millimeter", "xml:lang": "en-US"})
    ET.SubElement(model, f"{{{ns_core}}}metadata", {"name": "Title"}).text = (
        "Allen CCFv3 Coronal Histology Windows - Dual Color Gray + 3-Layer Black Inlay"
    )
    resources = ET.SubElement(model, f"{{{ns_core}}}resources")
    basemats = ET.SubElement(resources, f"{{{ns_core}}}basematerials", {"id": "1"})
    ET.SubElement(basemats, f"{{{ns_core}}}base", {"name": "Gray PLA (Body)", "displaycolor": "#B8BEC6"})
    ET.SubElement(basemats, f"{{{ns_core}}}base", {"name": "Black PLA (3-Layer Inlay)", "displaycolor": "#1E2228"})

    build = ET.SubElement(model, f"{{{ns_core}}}build")
    obj_id = 2

    for grp in groups:
        # Write body mesh object (mat 0 = Gray) and inlay mesh object (mat 1 = Black),
        # grouped cleanly as components inside one parent assembly object!
        child_ids = []
        for sub_name, verts, faces, mat_idx in (
            (f"{grp['name']}_gray_body", grp["body_v"], grp["body_f"], 0),
            (f"{grp['name']}_black_inlay", grp["inlay_v"], grp["inlay_f"], 1),
        ):
            obj = ET.SubElement(resources, f"{{{ns_core}}}object", {
                "id": str(obj_id),
                "name": sub_name,
                "type": "model",
                "pid": "1",
                "pindex": str(mat_idx),
            })
            m_el = ET.SubElement(obj, f"{{{ns_core}}}mesh")
            ve = ET.SubElement(m_el, f"{{{ns_core}}}vertices")
            for x, y, z in verts:
                ET.SubElement(ve, f"{{{ns_core}}}vertex", {"x": f"{x:.4f}", "y": f"{y:.4f}", "z": f"{z:.4f}"})
            te = ET.SubElement(m_el, f"{{{ns_core}}}triangles")
            for a, b, c in faces:
                ET.SubElement(te, f"{{{ns_core}}}triangle", {"v1": str(int(a)), "v2": str(int(b)), "v3": str(int(c))})
            child_ids.append(obj_id)
            obj_id += 1

        # Wrapper component object so slicers keep Gray body & Black inlay locked together on the plate!
        asm_obj = ET.SubElement(resources, f"{{{ns_core}}}object", {
            "id": str(obj_id),
            "name": grp["name"],
            "type": "model",
        })
        comps = ET.SubElement(asm_obj, f"{{{ns_core}}}components")
        for cid in child_ids:
            ET.SubElement(comps, f"{{{ns_core}}}component", {"objectid": str(cid)})
        ET.SubElement(build, f"{{{ns_core}}}item", {"objectid": str(obj_id)})
        obj_id += 1

    xml_bytes = ET.tostring(model, encoding="utf-8", xml_declaration=True)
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
        zf.writestr("3D/3dmodel.model", xml_bytes)


def main() -> None:
    OUT_HIST.mkdir(parents=True, exist_ok=True)
    y_center_mm, z_floor_mm = compute_global_alignment()
    vol, acr_to_ids = load_atlas()

    specs = [
        {
            "part": "MB_left",
            "title": "Left Midbrain Coronal Histology Window (~Bregma -3.0 mm)",
            "ix": 336,
            "nuclei": [
                ("VTA", ["VTA"]),
                ("SNr", ["SNr"]),
                ("PAG", ["PAG"]),
                ("SC",  ["SCs", "SCm"]),
                ("RN",  ["RN"]),
            ],
        },
        {
            "part": "TH_left",
            "title": "Left Thalamus Coronal Histology Window (~Bregma -1.85 mm)",
            "ix": 290,
            "nuclei": [
                ("VPM", ["VPM"]),
                ("VPL", ["VPL"]),
                ("LGd", ["LGd"]),
                ("LP",  ["LP"]),
                ("PO",  ["PO"]),
                ("MD",  ["MD"]),
                ("RT",  ["RT"]),
            ],
        },
    ]

    plate_groups = []
    meta_out = []
    box_size = 300.0

    # Grid offsets for laying out the 4 pieces neatly on one 2-color print plate
    plate_offsets = [(-42.0, -35.0), (42.0, -35.0), (-42.0, 35.0), (42.0, 35.0)]
    p_idx = 0

    for sp in specs:
        part = sp["part"]
        ix = sp["ix"]
        x_allen = ix * VOXEL_MM
        y_cut = -x_allen - y_center_mm
        print(f"\n=== Building Coronal Histology Window for {part} @ ix={ix} (X_allen={x_allen:.2f} mm, Y_slicer={y_cut:.2f} mm) ===")

        v_src, f_src = load_binary_stl(SRC_GROOVED_ASM / f"{part}.stl")
        man = vf_to_manifold(v_src, f_src)

        ant_box = m3d.Manifold.cube([box_size, box_size, box_size], center=True).translate([0.0, y_cut + box_size / 2.0, 0.0])
        post_box = m3d.Manifold.cube([box_size, box_size, box_size], center=True).translate([0.0, y_cut - box_size / 2.0, 0.0])

        man_ant = keep_major(man ^ ant_box, min_vol=100.0)
        man_post = keep_major(man ^ post_box, min_vol=100.0)

        # Build exact smooth 2D nucleus rings on left hemisphere (iz < 228)
        rings_xz, nuclei_meta = extract_smooth_2d_rings(
            vol[ix, :, :228], acr_to_ids, sp["nuclei"], z_floor_mm, INLAY_WIDTH_MM / 2.0
        )

        # Extrude rings into BOTH mating faces (0.60 mm deep = 3 layers at 0.20 mm!)
        rib_ant = extrude_rings_in_coronal_plane(rings_xz, y_cut, INLAY_DEPTH_MM)
        rib_post = extrude_rings_in_coronal_plane(rings_xz, y_cut - INLAY_DEPTH_MM, INLAY_DEPTH_MM)

        # Exact non-overlapping Gray body & Black inlay solids
        inlay_ant = man_ant ^ rib_ant
        body_ant = keep_major(man_ant - inlay_ant, min_vol=100.0)

        inlay_post = man_post ^ rib_post
        body_post = keep_major(man_post - inlay_post, min_vol=100.0)

        # Verify 0.0000 mm^3 overlap between Gray body and Black inlay!
        ov_ant = float((body_ant ^ inlay_ant).volume())
        ov_post = float((body_post ^ inlay_post).volume())
        print(f"   ant : body={body_ant.volume():7.1f} mm^3, black_inlay={inlay_ant.volume():5.1f} mm^3 (~{inlay_ant.volume()*0.00124:.2f} g), overlap={ov_ant:.6f}")
        print(f"   post: body={body_post.volume():7.1f} mm^3, black_inlay={inlay_post.volume():5.1f} mm^3 (~{inlay_post.volume()*0.00124:.2f} g), overlap={ov_post:.6f}")

        # Export assembled + coronal-face-down STLs and add to dual-color plate
        for half, b_man, i_man in (("ant", body_ant, inlay_ant), ("post", body_post, inlay_post)):
            base_name = f"{part}_{half}"
            bv_asm, bf = manifold_to_vf(b_man)
            iv_asm, inf = manifold_to_vf(i_man)

            # Save assembled-coordinate STLs
            save_binary_stl(OUT_HIST / f"{base_name}_assembled.stl", bv_asm, bf)
            save_binary_stl(OUT_HIST / f"{base_name}_black_inlay_assembled.stl", iv_asm, inf)

            # Orient coronal histology face dead flat on Z = 0
            bv_bed = orient_coronal_face_on_bed(bv_asm, y_cut, half)
            iv_bed = orient_coronal_face_on_bed(iv_asm, y_cut, half)
            # Center pair identically in XY, floor exact Z=0
            cx = 0.5 * (bv_bed[:, 0].min() + bv_bed[:, 0].max())
            cy = 0.5 * (bv_bed[:, 1].min() + bv_bed[:, 1].max())
            z0 = min(bv_bed[:, 2].min(), iv_bed[:, 2].min())
            bv_bed[:, 0] -= cx; bv_bed[:, 1] -= cy; bv_bed[:, 2] -= z0
            iv_bed[:, 0] -= cx; iv_bed[:, 1] -= cy; iv_bed[:, 2] -= z0

            save_binary_stl(OUT_HIST / f"{base_name}_coronal_flat.stl", bv_bed, bf)
            save_binary_stl(OUT_HIST / f"{base_name}_black_inlay_coronal_flat.stl", iv_bed, inf)

            # Position on combined dual-color 3MF plate
            ox, oy = plate_offsets[p_idx]
            p_idx += 1
            bv_p = bv_bed.copy(); bv_p[:, 0] += ox; bv_p[:, 1] += oy
            iv_p = iv_bed.copy(); iv_p[:, 0] += ox; iv_p[:, 1] += oy
            plate_groups.append({
                "name": base_name,
                "body_v": bv_p, "body_f": bf,
                "inlay_v": iv_p, "inlay_f": inf,
                "inlay_z_max": round(float(iv_p[:, 2].max()), 3),
                "inlay_grams_100pct": round(float(i_man.volume()) * 0.00124, 2),
                "body_extents_mm": [round(float(x), 1) for x in (bv_bed.max(axis=0) - bv_bed.min(axis=0))],
            })

        meta_out.append({
            "part": part,
            "title": sp["title"],
            "ix": ix,
            "x_allen_mm": x_allen,
            "y_cut_slicer_mm": round(y_cut, 2),
            "nuclei": nuclei_meta,
        })

    out_3mf = SCRIPT_DIR / "histology_windows_dual_color.3mf"
    export_dual_color_3mf(plate_groups, out_3mf)
    total_black_g = sum(g["inlay_grams_100pct"] for g in plate_groups)
    print(f"\nExported {out_3mf.name}: {out_3mf.stat().st_size / 1024:.1f} KB")
    print(f"Total Black PLA for ALL 4 histology inlays (100% solid, 0.60 mm = 3 layers): ~{total_black_g:.2f} g!")
    for g in plate_groups:
        print(f"   {g['name']:14s} | dims={g['body_extents_mm']} mm | black_z_max={g['inlay_z_max']} mm | black={g['inlay_grams_100pct']} g")

    (OUT_HIST / "histology_slices_meta.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
    print("Done building histology windows!")


if __name__ == "__main__":
    main()
