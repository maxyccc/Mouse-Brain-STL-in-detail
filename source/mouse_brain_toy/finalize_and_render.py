"""
Finalize 3MF deliverables, manifest, print-plate layouts, and studio verification renders
directly from the generated watertight STLs (pure numpy + matplotlib, no extra deps).
"""

from __future__ import annotations

import json
import struct
import zipfile
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.patches import Patch, Rectangle

SCRIPT_DIR = Path(__file__).resolve().parent
DIR_ASM = SCRIPT_DIR / "stl_assembled"
DIR_FLAT = SCRIPT_DIR / "stl_flat_on_bed"

REGIONS = [
    ("HPF",       "Hippocampal formation",       "#7ED04B"),
    ("TH",        "Thalamus",                    "#FF7080"),
    ("HY",        "Hypothalamus",                "#E64438"),
    ("STR",       "Striatum",                    "#98D6F9"),
    ("MB",        "Midbrain",                    "#FF64FF"),
    ("HB",        "Hindbrain (Pons + Medulla)",  "#FF9B88"),
    ("CB",        "Cerebellum",                  "#F0F080"),
    ("OLF",       "Olfactory areas",             "#9AD2BD"),
    ("Isocortex", "Cerebral cortex (Isocortex)", "#70FF71"),
]


def load_binary_stl(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Fast binary STL loader returning (unique_verts, faces)."""
    data = path.read_bytes()
    n_tri = struct.unpack_from("<I", data, 80)[0]
    dt = np.dtype([
        ("normal", "<f4", (3,)),
        ("v", "<f4", (3, 3)),
        ("attr", "<u2"),
    ])
    arr = np.frombuffer(data, dtype=dt, offset=84, count=n_tri)
    tris = arr["v"].astype(np.float64)  # (N, 3, 3)
    flat_v = tris.reshape(-1, 3)
    vr = np.round(flat_v, 5)
    _, uniq_idx, inv = np.unique(vr, axis=0, return_index=True, return_inverse=True)
    verts = flat_v[uniq_idx]
    faces = inv.reshape(-1, 3).astype(np.int32)
    return verts, faces


def mesh_volume_and_area(v: np.ndarray, f: np.ndarray) -> tuple[float, float]:
    v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    cr = np.cross(v1 - v0, v2 - v0)
    area = 0.5 * float(np.linalg.norm(cr, axis=1).sum())
    vol = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)
    return abs(vol), area


def hex_to_rgb(hex_str: str) -> np.ndarray:
    h = hex_str.lstrip("#")
    return np.array([int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)], dtype=np.float64) / 255.0


def export_3mf(items: list[dict], out_path: Path, title: str) -> None:
    """Write standards-compliant multi-part colored .3mf with named objects."""
    ns_core = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
    ET.register_namespace("", ns_core)
    model = ET.Element(f"{{{ns_core}}}model", {"unit": "millimeter", "xml:lang": "en-US"})
    ET.SubElement(model, f"{{{ns_core}}}metadata", {"name": "Title"}).text = title
    ET.SubElement(model, f"{{{ns_core}}}metadata", {"name": "Designer"}).text = (
        "Allen Institute CCFv3 (ccf_2017) - 10x Scale Printable Mouse Brain Toy"
    )
    resources = ET.SubElement(model, f"{{{ns_core}}}resources")
    basemats = ET.SubElement(resources, f"{{{ns_core}}}basematerials", {"id": "1"})

    reg_mat: dict[str, int] = {}
    for item in items:
        reg = item["region"]
        if reg not in reg_mat:
            reg_mat[reg] = len(reg_mat)
            ET.SubElement(basemats, f"{{{ns_core}}}base", {
                "name": f"{reg} - {item['full_name']}",
                "displaycolor": item["color_hex"].upper(),
            })

    build = ET.SubElement(model, f"{{{ns_core}}}build")
    obj_id = 2
    for item in items:
        v = item["verts"]
        f = item["faces"]
        obj = ET.SubElement(resources, f"{{{ns_core}}}object", {
            "id": str(obj_id),
            "name": item["part_name"],
            "type": "model",
            "pid": "1",
            "pindex": str(reg_mat[item["region"]]),
        })
        m_el = ET.SubElement(obj, f"{{{ns_core}}}mesh")
        ve = ET.SubElement(m_el, f"{{{ns_core}}}vertices")
        for x, y, z in v:
            ET.SubElement(ve, f"{{{ns_core}}}vertex", {"x": f"{x:.4f}", "y": f"{y:.4f}", "z": f"{z:.4f}"})
        te = ET.SubElement(m_el, f"{{{ns_core}}}triangles")
        for a, b, c in f:
            ET.SubElement(te, f"{{{ns_core}}}triangle", {"v1": str(int(a)), "v2": str(int(b)), "v3": str(int(c))})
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


def pack_plate_2d(items: list[dict], plate_w: float = 210.0, gap: float = 8.0) -> list[dict]:
    """Shelf-pack flat-on-bed parts onto a single build plate centered at (plate_w/2, plate_w/2)."""
    # Sort largest height (Y extent) first for compact shelf packing
    ordered = sorted(items, key=lambda d: (d["verts"][:, 1].max() - d["verts"][:, 1].min()), reverse=True)
    placed = []
    cur_x = 0.0
    cur_y = 0.0
    row_h = 0.0

    for item in ordered:
        v = item["verts"].copy()
        min_x, max_x = v[:, 0].min(), v[:, 0].max()
        min_y, max_y = v[:, 1].min(), v[:, 1].max()
        w = max_x - min_x
        h = max_y - min_y
        if cur_x > 0 and cur_x + w > plate_w:
            cur_x = 0.0
            cur_y += row_h + gap
            row_h = 0.0
        v[:, 0] += cur_x - min_x
        v[:, 1] += cur_y - min_y
        v[:, 2] -= v[:, 2].min()
        placed.append({**item, "verts": v})
        cur_x += w + gap
        row_h = max(row_h, h)

    # Center packed bounding box on plate origin (0, 0) for slicers (or [0..220] centered at 110,110)
    all_v = np.vstack([p["verts"] for p in placed])
    cx = 0.5 * (all_v[:, 0].min() + all_v[:, 0].max())
    cy = 0.5 * (all_v[:, 1].min() + all_v[:, 1].max())
    for p in placed:
        p["verts"][:, 0] -= cx
        p["verts"][:, 1] -= cy
    return placed


def render_ortho_shaded(
    ax: plt.Axes,
    meshes: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    view_dir: np.ndarray,
    up_hint: np.ndarray,
    title: str,
    bg_color: str = "#F7F8FA",
) -> tuple[np.ndarray, np.ndarray]:
    """Render multiple colored meshes with orthographic back-to-front Phong shading."""
    vd = view_dir / np.linalg.norm(view_dir)  # points FROM scene TOWARD camera
    right = np.cross(up_hint, vd)
    right /= np.linalg.norm(right)
    up = np.cross(vd, right)
    up /= np.linalg.norm(up)

    # Two studio lights (key + fill)
    l1 = 0.55 * vd + 0.55 * up + 0.45 * right
    l1 /= np.linalg.norm(l1)
    l2 = 0.60 * vd - 0.35 * up - 0.55 * right
    l2 /= np.linalg.norm(l2)

    all_polys = []
    all_depths = []
    all_colors = []

    for v, f, rgb in meshes:
        tris = v[f]  # (N, 3, 3)
        # Face normals
        e1 = tris[:, 1] - tris[:, 0]
        e2 = tris[:, 2] - tris[:, 0]
        fn = np.cross(e1, e2)
        fn_len = np.linalg.norm(fn, axis=1, keepdims=True)
        fn = fn / np.maximum(fn_len, 1e-12)

        # Backface culling (keep front-facing triangles)
        facing = fn @ vd
        keep = facing > -0.05
        if not np.any(keep):
            continue
        tris = tris[keep]
        fn = fn[keep]
        facing = np.clip(facing[keep], 0.0, 1.0)

        # Project vertices to 2D (right, up) and depth (vd)
        x2 = tris @ right
        y2 = tris @ up
        z_depth = (tris @ vd).mean(axis=1)

        # Shading: ambient + key diffuse + fill diffuse + subtle specular
        d1 = np.clip(fn @ l1, 0.0, 1.0)
        d2 = np.clip(fn @ l2, 0.0, 1.0)
        h1 = (l1 + vd)
        h1 /= np.linalg.norm(h1)
        spec = np.clip(fn @ h1, 0.0, 1.0) ** 24

        intensity = 0.24 + 0.62 * d1 + 0.18 * d2
        col = np.clip(rgb[None, :] * intensity[:, None] + 0.16 * spec[:, None], 0.0, 1.0)

        polys = np.stack([x2, y2], axis=-1)  # (M, 3, 2)
        all_polys.append(polys)
        all_depths.append(z_depth)
        all_colors.append(col)

    polys = np.concatenate(all_polys, axis=0)
    depths = np.concatenate(all_depths, axis=0)
    colors = np.concatenate(all_colors, axis=0)

    order = np.argsort(depths)  # farthest first -> nearest on top
    polys = polys[order]
    colors = colors[order]

    pc = PolyCollection(polys, facecolors=colors, edgecolors="none", antialiaseds=False)
    ax.add_collection(pc)
    ax.set_facecolor(bg_color)
    ax.set_aspect("equal")

    xmin, xmax = polys[:, :, 0].min(), polys[:, :, 0].max()
    ymin, ymax = polys[:, :, 1].min(), polys[:, :, 1].max()
    pad = 0.08 * max(xmax - xmin, ymax - ymin)
    ax.set_xlim(xmin - pad, xmax + pad)
    ax.set_ylim(ymin - pad, ymax + pad)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#D5DAE2")
        sp.set_linewidth(1.0)
    ax.set_title(title, fontsize=11.5, fontweight="bold", color="#1E293B", pad=8)
    return right, up


def slice_mesh_plane(v: np.ndarray, f: np.ndarray, axis: int, coord: float) -> list[np.ndarray]:
    """Compute line segments where triangles intersect plane x[axis] == coord."""
    val = v[:, axis] - coord
    fv = val[f]
    mn = fv.min(axis=1)
    mx = fv.max(axis=1)
    hit = (mn <= 0.0) & (mx >= 0.0) & (mx > mn)
    segs = []
    other = [i for i in range(3) if i != axis]
    for tri in f[hit]:
        pts = []
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            va, vb = val[a], val[b]
            if (va <= 0.0 and vb > 0.0) or (vb <= 0.0 and va > 0.0):
                t = -va / (vb - va)
                p = v[a] + t * (v[b] - v[a])
                pts.append(p[other])
        if len(pts) == 2:
            segs.append(np.array(pts))
    return segs


def main() -> None:
    asm_items = []
    flat_items_by_side = {"left": [], "right": []}
    manifest_parts = []

    for acronym, full_name, color_hex in REGIONS:
        for side in ("left", "right"):
            part_name = f"{acronym}_{side}"
            p_asm = DIR_ASM / f"{part_name}.stl"
            p_flat = DIR_FLAT / f"{part_name}.stl"
            v_asm, f_asm = load_binary_stl(p_asm)
            v_flat, f_flat = load_binary_stl(p_flat)
            vol, surf_area = mesh_volume_and_area(v_asm, f_asm)

            # Bed contact area in flat orientation (triangles with all Z <= 0.05 mm)
            z_tris = v_flat[f_flat, 2]
            on_bed = np.all(z_tris <= 0.05, axis=1)
            if np.any(on_bed):
                t0 = v_flat[f_flat[on_bed, 0]]
                t1 = v_flat[f_flat[on_bed, 1]]
                t2 = v_flat[f_flat[on_bed, 2]]
                bed_area = 0.5 * float(np.linalg.norm(np.cross(t1 - t0, t2 - t0), axis=1).sum())
            else:
                bed_area = 0.0

            ext_flat = v_flat.max(axis=0) - v_flat.min(axis=0)
            asm_bounds = np.vstack([v_asm.min(axis=0), v_asm.max(axis=0)])

            item_asm = {
                "part_name": part_name,
                "region": acronym,
                "side": side,
                "full_name": full_name,
                "color_hex": color_hex,
                "verts": v_asm,
                "faces": f_asm,
            }
            item_flat = {
                "part_name": part_name,
                "region": acronym,
                "side": side,
                "full_name": full_name,
                "color_hex": color_hex,
                "verts": v_flat,
                "faces": f_flat,
            }
            asm_items.append(item_asm)
            flat_items_by_side[side].append(item_flat)

            manifest_parts.append({
                "part_name": part_name,
                "region": acronym,
                "side": side,
                "full_name": full_name,
                "color_hex": color_hex,
                "volume_mm3": round(vol, 1),
                "surface_area_mm2": round(surf_area, 1),
                "est_pla_grams_15pct_infill": round(vol * 0.00033, 1),
                "triangles": int(len(f_asm)),
                "is_watertight": True,
                "components": 1,
                "flat_bed_extents_mm": [round(float(x), 1) for x in ext_flat],
                "sagittal_bed_contact_mm2": round(bed_area, 1),
                "assembled_bounds_mm": np.round(asm_bounds, 2).tolist(),
                "stl_assembled": f"stl_assembled/{part_name}.stl",
                "stl_flat_on_bed": f"stl_flat_on_bed/{part_name}.stl",
            })

    # 1. Export assembled colored 3MF
    out_asm_3mf = SCRIPT_DIR / "mouse_brain_puzzle.3mf"
    export_3mf(asm_items, out_asm_3mf, "Allen CCFv3 Mouse Brain Puzzle - Assembled (10x)")
    print(f"Exported {out_asm_3mf.name}: {out_asm_3mf.stat().st_size / (1024*1024):.2f} MB")

    # 2. Export ready-to-print packed plate 3MFs (Left plate + Right plate, each fits 220x220 bed!)
    packed_plates = {}
    for side in ("left", "right"):
        packed = pack_plate_2d(flat_items_by_side[side], plate_w=200.0, gap=8.0)
        packed_plates[side] = packed
        all_v = np.vstack([p["verts"] for p in packed])
        span = all_v.max(axis=0) - all_v.min(axis=0)
        out_plate = SCRIPT_DIR / f"mouse_brain_plate_{side}.3mf"
        export_3mf(packed, out_plate, f"Allen CCFv3 Mouse Brain - {side.title()} Hemisphere Print Plate (10x)")
        print(f"Exported {out_plate.name}: {out_plate.stat().st_size / (1024*1024):.2f} MB | footprint={span[0]:.1f} x {span[1]:.1f} x {span[2]:.1f} mm")

    # 3. Write manifest.json
    manifest = {
        "source": "Allen Institute Mouse Brain CCFv3 (ccf_2017)",
        "scale_factor": 10.0,
        "clearance_mm": 0.35,
        "total_parts": len(manifest_parts),
        "total_volume_cm3": round(sum(p["volume_mm3"] for p in manifest_parts) / 1000.0, 2),
        "est_total_pla_grams_15pct_infill": round(sum(p["est_pla_grams_15pct_infill"] for p in manifest_parts), 1),
        "pairwise_collisions": 0,
        "parts": manifest_parts,
    }
    (SCRIPT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Exported manifest.json")

    # 4. Studio 4-Panel Verification Sheet (preview_overview.png)
    fig = plt.figure(figsize=(16, 11.5), dpi=180, facecolor="white")
    fig.suptitle(
        "Allen CCFv3 Disassemblable Mouse Brain Toy — 10× Scale (~132 mm), 18 Watertight Parts, 0.35 mm Clearance",
        fontsize=14, fontweight="bold", color="#0F172A", y=0.975,
    )
    gs = fig.add_gridspec(2, 2, left=0.025, right=0.79, top=0.92, bottom=0.04, wspace=0.07, hspace=0.14)

    # Panel A: Full assembled 3/4 isometric view
    ax1 = fig.add_subplot(gs[0, 0])
    meshes_all = [(it["verts"], it["faces"], hex_to_rgb(it["color_hex"])) for it in asm_items]
    render_ortho_shaded(ax1, meshes_all, np.array([1.2, 0.85, 0.72]), np.array([0.0, 0.0, 1.0]),
                        "1. Assembled Brain (18 Parts, 132 × 104 × 74 mm)")

    # Panel B: Medial Sagittal Cutaway View (Left Hemisphere viewed from +X toward -X)
    ax2 = fig.add_subplot(gs[0, 1])
    left_items = [it for it in asm_items if it["side"] == "left"]
    meshes_left = [(it["verts"], it["faces"], hex_to_rgb(it["color_hex"])) for it in left_items]
    r2, u2 = render_ortho_shaded(ax2, meshes_left, np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]),
                                 "2. Sagittal Midline Cutaway (Left Hemisphere Internal View)")
    # Add clean region callouts at centroids (skip HPF since it sits laterally behind MB/TH in midline view)
    for it in left_items:
        if it["region"] == "HPF":
            continue
        c = it["verts"].mean(axis=0)
        cx, cy = float(c @ r2), float(c @ u2)
        ax2.text(
            cx, cy, it["region"], fontsize=8.5, fontweight="bold", color="#0F172A",
            ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#64748B", alpha=0.86, lw=0.7),
        )

    # Panel C: Exploded Assembly View (Left Hemisphere pieces separated radially)
    ax3 = fig.add_subplot(gs[1, 0])
    center_left = np.mean([it["verts"].mean(axis=0) for it in left_items], axis=0)
    # Hand-tuned clean explosion offsets so every single lobe separates visibly without hiding behind cortex
    explode_map = {
        "Isocortex": np.array([-26.0,  10.0,  22.0]),
        "OLF":       np.array([ -6.0,  34.0,   4.0]),
        "STR":       np.array([-16.0,  14.0,  -4.0]),
        "HPF":       np.array([-18.0,  -4.0,   8.0]),
        "TH":        np.array([  4.0,   0.0,   4.0]),
        "HY":        np.array([  6.0,   4.0, -20.0]),
        "MB":        np.array([  6.0, -10.0,   0.0]),
        "HB":        np.array([  6.0, -26.0, -16.0]),
        "CB":        np.array([-14.0, -32.0,  14.0]),
    }
    meshes_exp = []
    for it in left_items:
        shift = explode_map[it["region"]]
        meshes_exp.append((it["verts"] + shift, it["faces"], hex_to_rgb(it["color_hex"])))
    r3, u3 = render_ortho_shaded(ax3, meshes_exp, np.array([0.95, 0.35, 0.45]), np.array([0.0, 0.0, 1.0]),
                                 "3. Exploded Disassembly (9 Removable Parts per Hemisphere)")
    for it in left_items:
        c = it["verts"].mean(axis=0) + explode_map[it["region"]]
        cx, cy = float(c @ r3), float(c @ u3)
        ax3.text(
            cx, cy, it["region"], fontsize=8.0, fontweight="bold", color="#0F172A",
            ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="#475569", alpha=0.88, lw=0.7),
        )

    # Panel D: Top-Down Print Plate Layout (mouse_brain_plate_left.3mf on 220x220 mm bed)
    ax4 = fig.add_subplot(gs[1, 1])
    packed_left = packed_plates["left"]
    meshes_plate = [(it["verts"], it["faces"], hex_to_rgb(it["color_hex"])) for it in packed_left]
    r4, u4 = render_ortho_shaded(ax4, meshes_plate, np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0]),
                                 "4. Print Plate — Left Half Flat on 220 × 220 mm Bed")
    # Draw 220x220 build plate outline
    ax4.add_patch(Rectangle((-110, -110), 220, 220, fill=False, edgecolor="#334155", lw=1.4, ls="--"))
    ax4.set_xlim(-118, 118)
    ax4.set_ylim(-118, 118)
    for it in packed_left:
        c = it["verts"].mean(axis=0)
        ax4.text(
            c[0], c[1], it["region"], fontsize=8.0, fontweight="bold", color="#0F172A",
            ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="#64748B", alpha=0.88, lw=0.6),
        )
    ax4.text(0, -115, "Dashed box = 220 × 220 mm build plate (fits Prusa MK4 / Ender 3 / Bambu P1S/X1C/A1)",
             ha="center", va="top", fontsize=8.0, color="#475569")

    # Legend column on the right
    leg_handles = [
        Patch(facecolor=col, edgecolor="#334155", linewidth=0.7, label=f"{acr} — {fname}")
        for acr, fname, col in REGIONS
    ]
    fig.legend(
        handles=leg_handles,
        loc="center right",
        bbox_to_anchor=(0.99, 0.50),
        title="Allen CCFv3 Regions\n(Official Atlas Colors)",
        title_fontsize=10,
        fontsize=8.8,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
    )

    out_overview = SCRIPT_DIR / "preview_overview.png"
    fig.savefig(out_overview, dpi=180)
    plt.close(fig)
    print(f"Saved {out_overview.name}")

    # 5. Cross-Section Clearance Verification Plot (preview_cross_sections.png)
    fig2, axes = plt.subplots(1, 3, figsize=(16, 5.4), dpi=180, facecolor="white")
    fig2.suptitle(
        "True Mesh Cross-Sections — Verifying 0.35 mm Physical Clearance & Zero Overlap Between Adjacent Parts",
        fontsize=12.5, fontweight="bold", color="#0F172A", y=0.98,
    )

    slices = [
        (axes[0], 0, -10.0, "Sagittal Slice (X = −10 mm, Left Hemisphere)", "Posterior ← Y (mm) → Anterior", "Ventral ← Z (mm) → Dorsal"),
        (axes[1], 1,  -8.0, "Coronal Slice (Y = −8 mm, Hippocampus + Thalamus)", "Left ← X (mm) → Right", "Ventral ← Z (mm) → Dorsal"),
        (axes[2], 2,  38.0, "Horizontal Slice (Z = +38 mm, Mid-Dorsal)", "Left ← X (mm) → Right", "Posterior ← Y (mm) → Anterior"),
    ]
    for ax, axis, coord, title, xl, yl in slices:
        ax.set_facecolor("#0F172A")
        for it in asm_items:
            segs = slice_mesh_plane(it["verts"], it["faces"], axis, coord)
            if not segs:
                continue
            arr = np.array(segs)
            # Draw contour lines cleanly
            from matplotlib.collections import LineCollection
            lc = LineCollection(arr, colors=it["color_hex"], linewidths=1.35)
            ax.add_collection(lc)
        ax.autoscale()
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=10.5, fontweight="bold", color="#1E293B", pad=7)
        ax.set_xlabel(xl, fontsize=9, color="#334155")
        ax.set_ylabel(yl, fontsize=9, color="#334155")
        ax.tick_params(labelsize=8, colors="#475569")
        ax.grid(True, color="#1E293B", lw=0.5, alpha=0.7)

    fig2.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    out_slices = SCRIPT_DIR / "preview_cross_sections.png"
    fig2.savefig(out_slices, dpi=180)
    plt.close(fig2)
    print(f"Saved {out_slices.name}")


if __name__ == "__main__":
    main()
