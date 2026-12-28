"""
Step 3: Package all grooved STLs, Gray+Black 3MF print plates, studio previews,
labeled cortical & coronal histology reference keys, and ZIP bundle.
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
from matplotlib.patches import Rectangle

SCRIPT_DIR = Path(__file__).resolve().parent
DIR_ASM = SCRIPT_DIR / "stl_assembled"
DIR_FLAT = SCRIPT_DIR / "stl_flat_on_bed"
DIR_HIST = SCRIPT_DIR / "histology_windows"

ALL_REGIONS = ["HPF", "TH", "HY", "STR", "MB", "HB", "CB", "OLF", "Isocortex"]

GRAY_HEX = "#B8BEC6"
BLACK_HEX = "#23272E"
GRAY_RGB = np.array([0.74, 0.76, 0.79])
BLACK_RGB = np.array([0.16, 0.18, 0.21])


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


def pack_2d(items: list[dict], plate_w: float = 205.0, gap: float = 8.0) -> list[dict]:
    ordered = sorted(items, key=lambda d: (d["verts"][:, 1].max() - d["verts"][:, 1].min()), reverse=True)
    placed = []
    cur_x, cur_y, row_h = 0.0, 0.0, 0.0
    for it in ordered:
        v = it["verts"].copy()
        min_x, max_x = v[:, 0].min(), v[:, 0].max()
        min_y, max_y = v[:, 1].min(), v[:, 1].max()
        w, h = max_x - min_x, max_y - min_y
        if cur_x > 0 and cur_x + w > plate_w:
            cur_x = 0.0
            cur_y += row_h + gap
            row_h = 0.0
        v[:, 0] += cur_x - min_x
        v[:, 1] += cur_y - min_y
        v[:, 2] -= v[:, 2].min()
        placed.append({**it, "verts": v})
        cur_x += w + gap
        row_h = max(row_h, h)

    all_v = np.vstack([p["verts"] for p in placed])
    cx = 0.5 * (all_v[:, 0].min() + all_v[:, 0].max())
    cy = 0.5 * (all_v[:, 1].min() + all_v[:, 1].max())
    for p in placed:
        p["verts"][:, 0] -= cx
        p["verts"][:, 1] -= cy
    return placed


def export_gray_black_3mf(items: list[dict], out_path: Path, title: str) -> None:
    ns_core = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
    ET.register_namespace("", ns_core)
    model = ET.Element(f"{{{ns_core}}}model", {"unit": "millimeter", "xml:lang": "en-US"})
    ET.SubElement(model, f"{{{ns_core}}}metadata", {"name": "Title"}).text = title
    resources = ET.SubElement(model, f"{{{ns_core}}}resources")
    basemats = ET.SubElement(resources, f"{{{ns_core}}}basematerials", {"id": "1"})
    ET.SubElement(basemats, f"{{{ns_core}}}base", {"name": "Gray PLA", "displaycolor": GRAY_HEX})
    ET.SubElement(basemats, f"{{{ns_core}}}base", {"name": "Black PLA", "displaycolor": BLACK_HEX})

    build = ET.SubElement(model, f"{{{ns_core}}}build")
    obj_id = 2
    for it in items:
        mat_idx = 1 if it.get("color", "gray") == "black" else 0
        obj = ET.SubElement(resources, f"{{{ns_core}}}object", {
            "id": str(obj_id),
            "name": it["name"],
            "type": "model",
            "pid": "1",
            "pindex": str(mat_idx),
        })
        m_el = ET.SubElement(obj, f"{{{ns_core}}}mesh")
        ve = ET.SubElement(m_el, f"{{{ns_core}}}vertices")
        for x, y, z in it["verts"]:
            ET.SubElement(ve, f"{{{ns_core}}}vertex", {"x": f"{x:.4f}", "y": f"{y:.4f}", "z": f"{z:.4f}"})
        te = ET.SubElement(m_el, f"{{{ns_core}}}triangles")
        for a, b, c in it["faces"]:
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


def render_ortho(
    ax: plt.Axes,
    meshes: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    vd: np.ndarray,
    up_hint: np.ndarray,
    title: str,
    bg: str = "#F4F6F9",
) -> tuple[np.ndarray, np.ndarray]:
    vd = vd / np.linalg.norm(vd)
    rt = np.cross(up_hint, vd)
    rt /= np.linalg.norm(rt)
    up = np.cross(vd, rt)
    up /= np.linalg.norm(up)

    l1 = 0.50 * vd + 0.65 * up + 0.45 * rt
    l1 /= np.linalg.norm(l1)
    l2 = 0.55 * vd - 0.35 * up - 0.55 * rt
    l2 /= np.linalg.norm(l2)

    polys, depths, cols = [], [], []
    for v, f, rgb in meshes:
        tris = v[f]
        fn = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
        keep = (fn @ vd) > -0.05
        if not np.any(keep):
            continue
        tris, fn = tris[keep], fn[keep]
        x2 = tris @ rt
        y2 = tris @ up
        zd = (tris @ vd).mean(axis=1)
        d1 = np.clip(fn @ l1, 0.0, 1.0)
        d2 = np.clip(fn @ l2, 0.0, 1.0)
        h1 = l1 + vd
        h1 /= np.linalg.norm(h1)
        sp = np.clip(fn @ h1, 0.0, 1.0) ** 22
        inten = 0.22 + 0.66 * d1 + 0.16 * d2
        col = np.clip(rgb[None, :] * inten[:, None] + 0.14 * sp[:, None], 0.0, 1.0)
        polys.append(np.stack([x2, y2], axis=-1))
        depths.append(zd)
        cols.append(col)

    polys = np.concatenate(polys)
    depths = np.concatenate(depths)
    cols = np.concatenate(cols)
    o = np.argsort(depths)
    ax.add_collection(PolyCollection(polys[o], facecolors=cols[o], edgecolors="none", antialiaseds=False))
    ax.set_aspect("equal")
    ax.set_facecolor(bg)
    mnx, mxx = polys[:, :, 0].min(), polys[:, :, 0].max()
    mny, mxy = polys[:, :, 1].min(), polys[:, :, 1].max()
    pad = 0.08 * max(mxx - mnx, mxy - mny)
    ax.set_xlim(mnx - pad, mxx + pad)
    ax.set_ylim(mny - pad, mxy + pad)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#CBD5E1")
        sp.set_linewidth(1.0)
    ax.set_title(title, fontsize=11, fontweight="bold", color="#0F172A", pad=7)
    return rt, up


def main() -> None:
    # Load all 18 grooved parts + 4 coronal histology pairs
    asm_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    flat_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for reg in ALL_REGIONS:
        for side in ("left", "right"):
            pn = f"{reg}_{side}"
            asm_map[pn] = load_binary_stl(DIR_ASM / f"{pn}.stl")
            flat_map[pn] = load_binary_stl(DIR_FLAT / f"{pn}.stl")

    hist_asm: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    hist_bed: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for base in ("MB_left_ant", "MB_left_post", "TH_left_ant", "TH_left_post"):
        hist_asm[base] = load_binary_stl(DIR_HIST / f"{base}_assembled.stl")
        hist_asm[f"{base}_inlay"] = load_binary_stl(DIR_HIST / f"{base}_black_inlay_assembled.stl")
        hist_bed[base] = load_binary_stl(DIR_HIST / f"{base}_coronal_flat.stl")
        hist_bed[f"{base}_inlay"] = load_binary_stl(DIR_HIST / f"{base}_black_inlay_coronal_flat.stl")

    # 1. Full assembled 3MF (with split MB_left & TH_left + black inlays + black HPF hero!)
    asm_3mf_items = []
    for reg in ALL_REGIONS:
        for side in ("left", "right"):
            pn = f"{reg}_{side}"
            if pn in ("MB_left", "TH_left"):
                for half in ("ant", "post"):
                    bn = f"{pn}_{half}"
                    v, f = hist_asm[bn]
                    asm_3mf_items.append({"name": bn, "verts": v, "faces": f, "color": "gray"})
                    vi, fi = hist_asm[f"{bn}_inlay"]
                    asm_3mf_items.append({"name": f"{bn}_black_inlay", "verts": vi, "faces": fi, "color": "black"})
            else:
                v, f = asm_map[pn]
                asm_3mf_items.append({
                    "name": pn, "verts": v, "faces": f,
                    "color": "black" if reg == "HPF" else "gray",
                })
    out_asm_3mf = SCRIPT_DIR / "mouse_brain_grooved_assembled.3mf"
    export_gray_black_3mf(asm_3mf_items, out_asm_3mf, "Allen CCFv3 Grooved Mouse Brain + Coronal Histology Windows (10x)")
    print(f"Exported {out_asm_3mf.name}: {out_asm_3mf.stat().st_size / (1024*1024):.2f} MB")

    # 2. Plate 1: Right Hemisphere (all 9 grooved parts, flat on Z=0, Gray + optional Black HPF)
    right_items = []
    for reg in ALL_REGIONS:
        pn = f"{reg}_right"
        v, f = flat_map[pn]
        right_items.append({"name": pn, "verts": v, "faces": f, "color": "black" if reg == "HPF" else "gray"})
    packed_right = pack_2d(right_items)
    out_pr = SCRIPT_DIR / "plate_right_grooved.3mf"
    export_gray_black_3mf(packed_right, out_pr, "Right Hemisphere Grooved Plate (Flat on Z=0, 0 Layer Swaps)")
    rv = np.vstack([p["verts"] for p in packed_right])
    rspan = rv.max(axis=0) - rv.min(axis=0)
    print(f"Exported {out_pr.name}: {out_pr.stat().st_size / (1024*1024):.2f} MB | footprint={rspan[0]:.1f} x {rspan[1]:.1f} mm")

    # 3. Plate 2: Left Hemisphere Main (7 non-cutaway parts flat on Z=0, Gray + optional Black HPF)
    left_main_items = []
    for reg in ALL_REGIONS:
        if reg in ("MB", "TH"):
            continue
        pn = f"{reg}_left"
        v, f = flat_map[pn]
        left_main_items.append({"name": pn, "verts": v, "faces": f, "color": "black" if reg == "HPF" else "gray"})
    packed_left_main = pack_2d(left_main_items)
    out_plm = SCRIPT_DIR / "plate_left_grooved_main.3mf"
    export_gray_black_3mf(packed_left_main, out_plm, "Left Hemisphere Main Grooved Plate (Excl. Coronal Windows, 0 Layer Swaps)")
    lv = np.vstack([p["verts"] for p in packed_left_main])
    lspan = lv.max(axis=0) - lv.min(axis=0)
    print(f"Exported {out_plm.name}: {out_plm.stat().st_size / (1024*1024):.2f} MB | footprint={lspan[0]:.1f} x {lspan[1]:.1f} mm")

    # 4. Bonus Monochrome Plate: All Left Hemisphere including monochrome-engraved coronal windows on 1 plate
    left_mono_items = list(left_main_items)
    for bn in ("MB_left_ant", "MB_left_post", "TH_left_ant", "TH_left_post"):
        v, f = hist_bed[bn]
        left_mono_items.append({"name": bn, "verts": v, "faces": f, "color": "gray"})
    packed_left_mono = pack_2d(left_mono_items, plate_w=215.0, gap=6.0)
    out_pl_mono = SCRIPT_DIR / "plate_left_all_monochrome.3mf"
    export_gray_black_3mf(packed_left_mono, out_pl_mono, "Left Hemisphere All-in-One Monochrome Engraved Plate (0 Swaps)")
    mv = np.vstack([p["verts"] for p in packed_left_mono])
    mspan = mv.max(axis=0) - mv.min(axis=0)
    print(f"Exported {out_pl_mono.name}: {out_pl_mono.stat().st_size / (1024*1024):.2f} MB | footprint={mspan[0]:.1f} x {mspan[1]:.1f} mm")

    # 5. Studio 4-Panel Overview Render (grooved_overview.png)
    fig, axes = plt.subplots(2, 2, figsize=(16, 12), dpi=180, facecolor="white")
    fig.suptitle(
        "Allen CCFv3 Grooved Mouse Brain Toy — Matte Gray PLA + Black Hero HPF + 3-Layer Black Coronal Histology Windows",
        fontsize=13.5, fontweight="bold", color="#0F172A", y=0.975,
    )

    # Panel 1: Dorsal Cortex View with key labels
    dorsal_meshes = [
        (*asm_map[pn], GRAY_RGB)
        for pn in ("Isocortex_left", "Isocortex_right", "OLF_left", "OLF_right", "CB_left", "CB_right")
    ]
    r1, u1 = render_ortho(axes[0, 0], dorsal_meshes, np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0]),
                          "1. Dorsal Surface Grooves (wS1, VISp, MOp, MOs, RSP, MOB, VERM)")
    # Label key cortical regions cleanly on Left & Right hemispheres (verified on dorsal mesh)
    dorsal_labels = [
        (-13,  56, "MOB"),
        (-11,  26, "MOs"),
        (-25,  17, "MOp (M1)"),
        (-27,  -2, "SSp-body"),
        (-41,  -8, "wS1\n(SSp-bfd)"),
        (-10, -20, "RSP"),
        (-29, -28, "VISp (V1)"),
        (  0, -53, "VERM"),
        ( 31, -53, "HEM"),
    ]
    for lx, ly, txt in dorsal_labels:
        axes[0, 0].text(
            lx, ly, txt, fontsize=8.0, fontweight="bold", color="#0F172A", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="#475569", alpha=0.88, lw=0.7),
        )

    # Panel 2: Lateral View (Left Hemisphere)
    lat_meshes = [
        (*asm_map["Isocortex_left"], GRAY_RGB),
        (*asm_map["OLF_left"], GRAY_RGB),
        (*asm_map["CB_left"], GRAY_RGB),
        (*asm_map["HB_left"], GRAY_RGB),
    ]
    r2, u2 = render_ortho(axes[0, 1], lat_meshes, np.array([-1.0, 0.12, 0.30]), np.array([0.0, 0.0, 1.0]),
                          "2. Lateral Grooves (wS1 Barrel Field, AUDp, VISp, MOp, PIR)")
    # Project exact 3D patch anchors to Panel 2 (r2, u2)
    lat_anchors = [
        (np.array([-33,  16, 56]), "MOp"),
        (np.array([-44,  -8, 52]), "wS1\n(SSp-bfd)"),
        (np.array([-49,  -8, 39]), "SSs"),
        (np.array([-47, -23, 44]), "AUDp"),
        (np.array([-30, -28, 63]), "VISp"),
        (np.array([-22,  52, 34]), "MOB"),
        (np.array([-34, -52, 38]), "CB"),
    ]
    for pt3, txt in lat_anchors:
        axes[0, 1].text(
            float(pt3 @ r2), float(pt3 @ u2), txt, fontsize=8.0, fontweight="bold", color="#0F172A",
            ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="#475569", alpha=0.88, lw=0.7),
        )

    # Panel 3: Sagittal Midline Cutaway (Left Hemisphere: Gray + Black HPF + Cut Plane markers!)
    sag_meshes = [
        (*asm_map["Isocortex_left"], GRAY_RGB),
        (*asm_map["OLF_left"], GRAY_RGB),
        (*asm_map["STR_left"], GRAY_RGB),
        (*asm_map["HY_left"], GRAY_RGB),
        (*asm_map["HB_left"], GRAY_RGB),
        (*asm_map["CB_left"], GRAY_RGB),
        (*asm_map["HPF_left"], BLACK_RGB),
        (*hist_asm["MB_left_ant"], GRAY_RGB),
        (*hist_asm["MB_left_post"], GRAY_RGB),
        (*hist_asm["TH_left_ant"], GRAY_RGB),
        (*hist_asm["TH_left_post"], GRAY_RGB),
    ]
    r3, u3 = render_ortho(axes[1, 0], sag_meshes, np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]),
                          "3. Left Midline Cutaway — P/MY & PAG Grooves + Coronal Cut Planes")
    # Draw dashed coronal cut plane lines on Panel 3!
    # r3 = [0, 1, 0] (+Y), u3 = [0, 0, 1] (+Z)
    meta = json.loads((DIR_HIST / "histology_slices_meta.json").read_text(encoding="utf-8"))
    for m, col, lbl, dx, align in zip(
        meta,
        ("#DC2626", "#2563EB"),
        ("MB Cut\n(VTA/SNr/PAG)", "TH Cut\n(VPM/LGd/MD)"),
        (-1.8, 1.8),
        ("right", "left"),
    ):
        yc = m["y_cut_slicer_mm"]
        axes[1, 0].axvline(yc, color=col, lw=1.8, ls="--", alpha=0.9)
        axes[1, 0].text(
            yc + dx, 77.5, lbl, fontsize=7.8, fontweight="bold", color=col, ha=align, va="top",
            bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor=col, alpha=0.94, lw=0.8),
        )
    # Also label P / MY / PAG on midline
    for y_p, z_p, txt in [(-31, 15, "Pons (P)"), (-53, 15, "Medulla (MY)"), (-31, 47, "PAG"), (-18, 52, "SC")]:
        axes[1, 0].text(
            y_p, z_p, txt, fontsize=7.6, fontweight="bold", color="#0F172A", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="#64748B", alpha=0.86, lw=0.6),
        )

    # Panel 4: Face-on 3D render of the 4 Dual-Color Coronal Histology Pieces (bottom Z=0 face!)
    # View from Z = -1 (looking directly at the flat face-down histology diagram on the build plate!)
    plate_offsets = [(-38.0, -32.0), (38.0, -32.0), (-38.0, 32.0), (38.0, 32.0)]
    names_4 = ["MB_left_ant", "MB_left_post", "TH_left_ant", "TH_left_post"]
    hist_meshes_4 = []
    for bn, (ox, oy) in zip(names_4, plate_offsets):
        bv, bf = hist_bed[bn]
        iv, inf = hist_bed[f"{bn}_inlay"]
        bv2 = bv.copy(); bv2[:, 0] += ox; bv2[:, 1] += oy
        iv2 = iv.copy(); iv2[:, 0] += ox; iv2[:, 1] += oy
        # Tiny -0.02 mm Z lift toward camera on inlay purely for crisp painter z-ordering in preview
        iv2[:, 2] -= 0.03
        hist_meshes_4.append((bv2, bf, GRAY_RGB))
        hist_meshes_4.append((iv2, inf, BLACK_RGB))
    r4, u4 = render_ortho(axes[1, 1], hist_meshes_4, np.array([0.0, 0.0, -1.0]), np.array([0.0, 1.0, 0.0]),
                          "4. Dual-Color Coronal Histology Plate (Face-Down Z=0, Only 0.41 g Black!)")
    for bn, (ox, oy) in zip(names_4, plate_offsets):
        # Viewing from -Z maps X -> -X in right-handed (rt = [-1, 0, 0], up = [0, 1, 0])
        axes[1, 1].text(
            -ox, oy - 24.5, bn, fontsize=8.5, fontweight="bold", color="#0F172A", ha="center", va="top",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="#475569", alpha=0.9, lw=0.7),
        )

    fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.945])
    out_ov = SCRIPT_DIR / "grooved_overview.png"
    fig.savefig(out_ov, dpi=180)
    plt.close(fig)
    print(f"Saved {out_ov.name}")

    # 6. Dedicated Labeled Coronal Histology Reference Key (histology_windows_key.png)
    fig2, axk = plt.subplots(1, 2, figsize=(14, 6.2), dpi=180, facecolor="white")
    fig2.suptitle(
        "Coronal Histology Window Reference Key — Deep Nuclei Outlined in 3-Layer Black PLA (0.60 mm = 3 Swaps)",
        fontsize=12.5, fontweight="bold", color="#0F172A", y=0.975,
    )
    for ax, m, part_key in zip(axk, meta, ("MB_left_post", "TH_left_post")):
        # Render the actual assembled posterior coronal face looking from +Y toward -Y (so X goes Left->Right, Z goes Up!)
        bv, bf = hist_asm[part_key]
        iv, inf = hist_asm[f"{part_key}_inlay"]
        iv2 = iv.copy()
        iv2[:, 1] += 0.05  # ensure inlay draws cleanly on top of coplanar face in painter sort
        render_ortho(ax, [(bv, bf, GRAY_RGB), (iv2, inf, BLACK_RGB)],
                     np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]), m["title"], bg="#F8FAFC")
        # Note: viewing from +Y with up=+Z gives rt = cross([0,0,1],[0,1,0]) = [-1,0,0]!
        # So screen_x = -X_slicer, screen_y = Z_slicer
        for nuc in m["nuclei"]:
            cx, cz = nuc["centroid_xz_mm"]
            ax.text(
                -cx, cz, nuc["label"], fontsize=9.0, fontweight="bold", color="#B91C1C",
                ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#DC2626", alpha=0.88, lw=0.9),
            )
        ax.text(0.5, 0.02, "Left hemisphere coronal face (Midline X=0 at left edge, Dorsal at top)",
                transform=ax.transAxes, ha="center", va="bottom", fontsize=8.3, color="#475569")

    fig2.tight_layout(rect=[0.01, 0.01, 0.99, 0.935])
    out_key = SCRIPT_DIR / "histology_windows_key.png"
    fig2.savefig(out_key, dpi=180)
    plt.close(fig2)
    print(f"Saved {out_key.name}")

    # 7. Bundle complete grooved pack into ZIP
    out_zip = SCRIPT_DIR / "mouse_brain_grooved_pack.zip"
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in [
            "mouse_brain_grooved_assembled.3mf",
            "plate_left_grooved_main.3mf",
            "plate_right_grooved.3mf",
            "plate_left_all_monochrome.3mf",
            "histology_windows_dual_color.3mf",
            "grooved_surface_summary.json",
            "grooved_overview.png",
            "histology_windows_key.png",
        ]:
            zf.write(SCRIPT_DIR / rel, arcname=rel)
        for folder in ("stl_assembled", "stl_flat_on_bed", "histology_windows"):
            for p in sorted((SCRIPT_DIR / folder).glob("*.stl")):
                zf.write(p, arcname=f"{folder}/{p.name}")
    print(f"Created {out_zip.name}: {out_zip.stat().st_size / (1024*1024):.2f} MB")


if __name__ == "__main__":
    main()
