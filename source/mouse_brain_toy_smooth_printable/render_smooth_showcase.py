"""
Step 3: Render final studio overview of the Print-Optimized Smooth Edition
(showing dorsal/lateral smooth grooved cortex, framed 3-layer black sagittal atlas,
and compact 161 x 188 mm print plate bottom view) and package the complete ZIP bundle.
"""

from __future__ import annotations

import struct
import zipfile
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.patches import Rectangle

SCRIPT_DIR = Path(__file__).resolve().parent
DIR_ASM = SCRIPT_DIR / "stl_assembled"
DIR_FLAT = SCRIPT_DIR / "stl_flat_on_bed"
DIR_HIST = SCRIPT_DIR / "stl_histology_windows"

ALL_REGIONS = ["HPF", "TH", "HY", "STR", "MB", "HB", "CB", "OLF", "Isocortex"]
MIDLINE_REGIONS = ["TH", "HY", "STR", "MB", "HB", "CB", "OLF", "Isocortex"]

GRAY_RGB = np.array([0.75, 0.77, 0.80])
BLACK_RGB = np.array([0.11, 0.13, 0.16])
HPF_RGB = np.array([0.20, 0.22, 0.26])


def load_stl(path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = path.read_bytes()
    n_tri = struct.unpack_from("<I", data, 80)[0]
    dt = np.dtype([("normal", "<f4", (3,)), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    arr = np.frombuffer(data, dtype=dt, offset=84, count=n_tri)
    tris = arr["v"].astype(np.float64)
    flat_v = tris.reshape(-1, 3)
    vr = np.round(flat_v, 5)
    _, uniq_idx, inv = np.unique(vr, axis=0, return_index=True, return_inverse=True)
    return flat_v[uniq_idx], inv.reshape(-1, 3).astype(np.int32)


def render_ortho(
    ax: plt.Axes,
    meshes: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    vd: np.ndarray,
    up_hint: np.ndarray,
    title: str,
    bg: str = "#F4F6F9",
    pad_frac: float = 0.06,
) -> None:
    vd = vd / np.linalg.norm(vd)
    rt = np.cross(up_hint, vd); rt /= np.linalg.norm(rt)
    up = np.cross(vd, rt); up /= np.linalg.norm(up)
    l1 = 0.55 * vd + 0.55 * up + 0.45 * rt; l1 /= np.linalg.norm(l1)
    l2 = 0.60 * vd - 0.35 * up - 0.50 * rt; l2 /= np.linalg.norm(l2)

    polys, depths, cols = [], [], []
    for v, f, rgb in meshes:
        if len(f) == 0:
            continue
        tris = v[f]
        fn = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
        keep = (fn @ vd) > -0.05
        if not np.any(keep):
            continue
        tris, fn = tris[keep], fn[keep]
        x2, y2 = tris @ rt, tris @ up
        zd = (tris @ vd).mean(axis=1)
        d1 = np.clip(fn @ l1, 0, 1); d2 = np.clip(fn @ l2, 0, 1)
        h1 = l1 + vd; h1 /= np.linalg.norm(h1)
        sp = np.clip(fn @ h1, 0, 1) ** 22
        inten = 0.25 + 0.63 * d1 + 0.16 * d2
        col = np.clip(rgb[None, :] * inten[:, None] + 0.12 * sp[:, None], 0, 1)
        polys.append(np.stack([x2, y2], axis=-1))
        depths.append(zd)
        cols.append(col)

    polys = np.concatenate(polys); depths = np.concatenate(depths); cols = np.concatenate(cols)
    o = np.argsort(depths)
    ax.add_collection(PolyCollection(polys[o], facecolors=cols[o], edgecolors="none", antialiaseds=False))
    ax.set_aspect("equal"); ax.set_facecolor(bg)
    mnx, mxx = polys[:, :, 0].min(), polys[:, :, 0].max()
    mny, mxy = polys[:, :, 1].min(), polys[:, :, 1].max()
    pad = pad_frac * max(mxx - mnx, mxy - mny)
    ax.set_xlim(mnx - pad, mxx + pad); ax.set_ylim(mny - pad, mxy + pad)
    ax.set_xticks([]); ax.set_yticks([])
    for spn in ax.spines.values():
        spn.set_color("#CBD5E1"); spn.set_linewidth(1.0)
    ax.set_title(title, fontsize=11, fontweight="bold", color="#0F172A", pad=7)


def pack_2d_preview(items: list[dict], plate_w: float = 205.0, gap: float = 8.0) -> list[dict]:
    ordered = sorted(items, key=lambda a: (a["bv"][:, 1].max() - a["bv"][:, 1].min()), reverse=True)
    placed = []
    cur_x, cur_y, row_h = 0.0, 0.0, 0.0
    for it in ordered:
        bv = it["bv"].copy()
        iv = it["iv"].copy() if it["iv"] is not None else None
        all_p = np.vstack([bv, iv]) if iv is not None else bv
        mnx, mxx = all_p[:, 0].min(), all_p[:, 0].max()
        mny, mxy = all_p[:, 1].min(), all_p[:, 1].max()
        mnz = all_p[:, 2].min()
        w, h = mxx - mnx, mxy - mny
        if cur_x > 0 and cur_x + w > plate_w:
            cur_x = 0.0; cur_y += row_h + gap; row_h = 0.0
        dx, dy, dz = cur_x - mnx, cur_y - mny, -mnz
        bv[:, 0] += dx; bv[:, 1] += dy; bv[:, 2] += dz
        if iv is not None:
            iv[:, 0] += dx; iv[:, 1] += dy; iv[:, 2] += dz
        placed.append({**it, "bv": bv, "iv": iv})
        cur_x += w + gap; row_h = max(row_h, h)
    all_v = np.vstack([p["bv"] for p in placed])
    cx = 0.5 * (all_v[:, 0].min() + all_v[:, 0].max())
    cy = 0.5 * (all_v[:, 1].min() + all_v[:, 1].max())
    for p in placed:
        p["bv"][:, 0] -= cx; p["bv"][:, 1] -= cy
        if p["iv"] is not None:
            p["iv"][:, 0] -= cx; p["iv"][:, 1] -= cy
    return placed


def main() -> None:
    right_sag = []
    dorsal = []
    lateral = []

    for reg in ALL_REGIONS:
        for side in ("left", "right"):
            pn = f"{reg}_{side}"
            if reg in MIDLINE_REGIONS:
                bv, bf = load_stl(DIR_ASM / f"{pn}_gray_body.stl")
                iv, inf = load_stl(DIR_ASM / f"{pn}_black_inlay.stl")
            else:
                bv, bf = load_stl(DIR_ASM / f"{pn}.stl")
                iv, inf = None, None

            if side == "right":
                right_sag.append((bv, bf, GRAY_RGB if reg in MIDLINE_REGIONS else HPF_RGB))
                if iv is not None:
                    iv_s = iv.copy(); iv_s[:, 0] -= 0.04
                    right_sag.append((iv_s, inf, BLACK_RGB))
            if reg in ("Isocortex", "OLF", "CB"):
                dorsal.append((bv, bf, GRAY_RGB))
            if side == "left" and reg in ("Isocortex", "OLF", "CB", "HB"):
                lateral.append((bv, bf, GRAY_RGB))

    fig, axes = plt.subplots(2, 2, figsize=(16, 12), dpi=180, facecolor="white")
    fig.suptitle(
        "Print-Optimized Smooth Edition — Spike/Skirt-Free Toy Bodies + Crisp Grooves + Framed 3-Layer Black Atlas",
        fontsize=13.5, fontweight="bold", color="#0F172A", y=0.975,
    )

    render_ortho(axes[0, 0], dorsal, np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0]),
                 "1. Smooth Outer Dorsal Cortex (Crisp wS1, VISp, MOp, MOs, RSP, CB)")
    render_ortho(axes[0, 1], lateral, np.array([-1.0, 0.12, 0.30]), np.array([0.0, 0.0, 1.0]),
                 "2. Smooth Lateral Silhouette (Zero Hanging Stalks or Fragile Fins)")
    render_ortho(axes[1, 0], right_sag, np.array([-1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]),
                 "3. Framed 3-Layer Black Sagittal Atlas (3 Swaps, ~1.29 g Black!)")

    # Panel 4: Right print plate bottom face
    plate_items = []
    for reg in ALL_REGIONS:
        pn = f"{reg}_right"
        if reg in MIDLINE_REGIONS:
            bv, bf = load_stl(DIR_FLAT / f"{pn}_gray_body.stl")
            iv, inf = load_stl(DIR_FLAT / f"{pn}_black_inlay.stl")
            plate_items.append({"bv": bv, "bf": bf, "iv": iv, "inf": inf, "rgb": GRAY_RGB})
        else:
            bv, bf = load_stl(DIR_FLAT / f"{pn}.stl")
            plate_items.append({"bv": bv, "bf": bf, "iv": None, "inf": None, "rgb": HPF_RGB})
    packed = pack_2d_preview(plate_items)
    pmeshes = []
    for p in packed:
        pmeshes.append((p["bv"], p["bf"], p["rgb"]))
        if p["iv"] is not None:
            iv2 = p["iv"].copy(); iv2[:, 2] -= 0.05
            pmeshes.append((iv2, p["inf"], BLACK_RGB))
    render_ortho(axes[1, 1], pmeshes, np.array([0.0, 0.0, -1.0]), np.array([0.0, 1.0, 0.0]),
                 "4. Compact Print Plate Bottom (161 × 188 mm on 220 × 220 mm Bed)")
    axes[1, 1].add_patch(Rectangle((-110, -110), 220, 220, fill=False, edgecolor="#334155", lw=1.4, ls="--"))
    axes[1, 1].set_xlim(-118, 118); axes[1, 1].set_ylim(-118, 118)

    fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.945])
    out_ov = SCRIPT_DIR / "smooth_edition_overview.png"
    fig.savefig(out_ov, dpi=180)
    plt.close(fig)
    print(f"Saved {out_ov.name}")

    # Bundle complete ZIP archive
    out_zip = SCRIPT_DIR / "mouse_brain_smooth_printable_pack.zip"
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in [
            "plate_right_smooth_atlas.3mf",
            "plate_left_main_smooth_atlas.3mf",
            "plate_left_histology_3swap.3mf",
            "plate_left_histology_dual_face_black.3mf",
            "mouse_brain_smooth_assembled.3mf",
            "smooth_edition_meta.json",
            "before_vs_after_smoothing.png",
            "smooth_edition_overview.png",
        ]:
            zf.write(SCRIPT_DIR / rel, arcname=rel)
        for folder in ("stl_assembled", "stl_flat_on_bed", "stl_histology_windows"):
            for p in sorted((SCRIPT_DIR / folder).glob("*.stl")):
                zf.write(p, arcname=f"{folder}/{p.name}")
    print(f"Created {out_zip.name}: {out_zip.stat().st_size / (1024*1024):.2f} MB")


if __name__ == "__main__":
    main()
