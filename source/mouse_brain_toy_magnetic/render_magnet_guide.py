"""
Step 3: Render a 4-panel Visual Magnet Map, Slicer Pause-Layer Cross-Section Verification
(Z = 2.40 mm), and Actual Cut-Pocket Close-Up, plus bundle mouse_brain_magnetic_pack.zip.
"""

from __future__ import annotations

import json
import struct
import zipfile
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.patches import Circle, Rectangle

SCRIPT_DIR = Path(__file__).resolve().parent
DIR_ASM = SCRIPT_DIR / "stl_assembled"
DIR_FLAT = SCRIPT_DIR / "stl_flat_on_bed"
DIR_HIST = SCRIPT_DIR / "stl_histology_windows"

ALL_REGIONS = ["HPF", "TH", "HY", "STR", "MB", "HB", "CB", "OLF", "Isocortex"]
MIDLINE_REGIONS = {"TH", "HY", "STR", "MB", "HB", "CB", "OLF", "Isocortex"}

GRAY_RGB = np.array([0.75, 0.77, 0.80])
BLACK_RGB = np.array([0.11, 0.13, 0.16])
HPF_RGB = np.array([0.24, 0.27, 0.32])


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
    pad_frac: float = 0.08,
) -> tuple[np.ndarray, np.ndarray]:
    vd = vd / np.linalg.norm(vd)
    rt = np.cross(up_hint, vd); rt /= np.linalg.norm(rt)
    up = np.cross(vd, rt); up /= np.linalg.norm(up)
    l1 = 0.52 * vd + 0.58 * up + 0.45 * rt; l1 /= np.linalg.norm(l1)
    l2 = 0.58 * vd - 0.35 * up - 0.52 * rt; l2 /= np.linalg.norm(l2)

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
        inten = 0.24 + 0.64 * d1 + 0.16 * d2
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
    ax.set_title(title, fontsize=10.8, fontweight="bold", color="#0F172A", pad=7)
    return rt, up


def slice_z_plane(v: np.ndarray, f: np.ndarray, z_val: float) -> list[np.ndarray]:
    val = v[:, 2] - z_val
    fv = val[f]
    hit = (fv.min(axis=1) <= 0.0) & (fv.max(axis=1) >= 0.0) & (fv.max(axis=1) > fv.min(axis=1))
    segs = []
    for tri in f[hit]:
        pts = []
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            va, vb = val[a], val[b]
            if (va <= 0.0 and vb > 0.0) or (vb <= 0.0 and va > 0.0):
                t = -va / (vb - va)
                p = v[a] + t * (v[b] - v[a])
                pts.append(p[:2])
        if len(pts) == 2:
            segs.append(np.array(pts))
    return segs


def pack_flat_right() -> list[dict]:
    items = []
    for reg in ALL_REGIONS:
        pn = f"{reg}_right"
        fname = f"{pn}_gray_body.stl" if reg in MIDLINE_REGIONS else f"{pn}.stl"
        v, f = load_stl(DIR_FLAT / fname)
        items.append({"name": reg, "v": v, "f": f})
    ordered = sorted(items, key=lambda a: (a["v"][:, 1].max() - a["v"][:, 1].min()), reverse=True)
    placed = []
    cur_x, cur_y, row_h = 0.0, 0.0, 0.0
    for it in ordered:
        v = it["v"].copy()
        mnx, mxx = v[:, 0].min(), v[:, 0].max()
        mny, mxy = v[:, 1].min(), v[:, 1].max()
        w, h = mxx - mnx, mxy - mny
        if cur_x > 0 and cur_x + w > 205.0:
            cur_x = 0.0; cur_y += row_h + 8.0; row_h = 0.0
        v[:, 0] += cur_x - mnx; v[:, 1] += cur_y - mny; v[:, 2] -= v[:, 2].min()
        placed.append({**it, "v": v})
        cur_x += w + 8.0; row_h = max(row_h, h)
    all_v = np.vstack([p["v"] for p in placed])
    cx = 0.5 * (all_v[:, 0].min() + all_v[:, 0].max())
    cy = 0.5 * (all_v[:, 1].min() + all_v[:, 1].max())
    for p in placed:
        p["v"][:, 0] -= cx; p["v"][:, 1] -= cy
    return placed


def main() -> None:
    plan = json.loads((SCRIPT_DIR / "magnet_plan.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(16, 12), dpi=180, facecolor="white")
    fig.suptitle(
        "Magnetic Edition (42 × 6×3 mm Neodymium Magnets) — Hidden Pause Cavities + Coaxial Inter-Lobe Pockets",
        fontsize=13.5, fontweight="bold", color="#0F172A", y=0.975,
    )

    # Panel 1: Sagittal Midline View showing exact positions of the 3 Hidden Tripod + 2 Hidden Coronal Pause Magnets
    right_sag = []
    for reg in ALL_REGIONS:
        pn = f"{reg}_right"
        if reg in MIDLINE_REGIONS:
            bv, bf = load_stl(DIR_ASM / f"{pn}_gray_body.stl")
            iv, inf = load_stl(DIR_ASM / f"{pn}_black_inlay.stl")
            iv_s = iv.copy(); iv_s[:, 0] -= 0.04
            right_sag.append((bv, bf, GRAY_RGB))
            right_sag.append((iv_s, inf, BLACK_RGB))
        else:
            bv, bf = load_stl(DIR_ASM / f"{pn}.stl")
            right_sag.append((bv, bf, HPF_RGB))
    r1, u1 = render_ortho(
        axes[0, 0], right_sag, np.array([-1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]),
        "1. Hidden Print-Pause Magnets (Behind Z = 0.80 mm — Zero Visible Holes!)",
    )
    for i, m in enumerate(plan["midline_hidden"], start=1):
        p = np.array(m["pos"])
        sx, sy = float(p @ r1), float(p @ u1)
        axes[0, 0].add_patch(Circle((sx, sy), radius=3.18, facecolor="#DC2626", edgecolor="white", lw=1.6, alpha=0.88, zorder=10))
        axes[0, 0].text(sx, sy - 6.0, f"M{i}: {m['region']}\n(Pause Z=4.0)", fontsize=7.8, fontweight="bold",
                        color="#991B1B", ha="center", va="top", zorder=11,
                        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="#DC2626", alpha=0.92, lw=0.8))
    for i, m in enumerate(plan["coronal_hidden"], start=1):
        p = np.array(m["pos"])
        sx, sy = float(p @ r1), float(p @ u1)
        axes[0, 0].add_patch(Circle((sx, sy), radius=3.18, facecolor="#2563EB", edgecolor="white", lw=1.6, alpha=0.88, zorder=10))
        axes[0, 0].text(sx, sy + 5.8, f"C{i}: {m['region']}_L\ncoronal", fontsize=7.6, fontweight="bold",
                        color="#1E40AF", ha="center", va="bottom", zorder=11,
                        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="#2563EB", alpha=0.92, lw=0.8))

    # Panel 2: Actual 3D Cut Curved Pockets Inside Isocortex_right & HPF_right & TH_right & MB_right!
    # Lay out 4 cut parts side-by-side angled directly toward their actual cut magnet holes!
    v_iso, f_iso = load_stl(DIR_ASM / "Isocortex_right_gray_body.stl")
    v_hpf, f_hpf = load_stl(DIR_ASM / "HPF_right.stl")
    v_th, f_th = load_stl(DIR_ASM / "TH_right_gray_body.stl")
    v_mb, f_mb = load_stl(DIR_ASM / "MB_right_gray_body.stl")

    # Exploded Right Hemisphere showing ALL 8 curved inter-lobe glue-in pockets cleanly!
    explode = {
        "Isocortex": np.array([28.0,  10.0,  22.0]),
        "OLF":       np.array([ 8.0,  34.0,   4.0]),
        "STR":       np.array([18.0,  16.0,  -8.0]),
        "HPF":       np.array([18.0,  -4.0,   8.0]),
        "TH":        np.array([-4.0,   2.0,   4.0]),
        "HY":        np.array([-6.0,   6.0, -20.0]),
        "MB":        np.array([-6.0, -10.0,   0.0]),
        "HB":        np.array([-6.0, -26.0, -18.0]),
        "CB":        np.array([14.0, -34.0,  14.0]),
    }
    exp_meshes = []
    for reg in ALL_REGIONS:
        pn = f"{reg}_right"
        fname = f"{pn}_gray_body.stl" if reg in MIDLINE_REGIONS else f"{pn}.stl"
        v, f = load_stl(DIR_ASM / fname)
        exp_meshes.append((v + explode[reg], f, HPF_RGB if reg == "HPF" else GRAY_RGB))
    r2, u2 = render_ortho(
        axes[0, 1], exp_meshes, np.array([-0.90, 0.35, 0.42]), np.array([0.0, 0.0, 1.0]),
        "2. 8 Curved Inter-Lobe Glue-In Pairs per Hemisphere (6.25 × 3.25 mm)",
    )
    for i, m in enumerate(plan["right_curved"], start=1):
        ra = m["part_a"].split("_")[0]
        rb = m["part_b"].split("_")[0]
        pa = np.array(m["pos_a"]) + explode[ra]
        pb = np.array(m["pos_b"]) + explode[rb]
        x1, y1 = float(pa @ r2), float(pa @ u2)
        x2, y2 = float(pb @ r2), float(pb @ u2)
        axes[0, 1].plot([x1, x2], [y1, y2], color="#EA580C", lw=1.6, ls="--", zorder=9)
        axes[0, 1].scatter([x1, x2], [y1, y2], s=32, color="#EA580C", edgecolor="white", lw=0.8, zorder=10)
        axes[0, 1].text(0.5 * (x1 + x2), 0.5 * (y1 + y2), f"{i}", fontsize=7.5, fontweight="bold",
                        color="white", ha="center", va="center", zorder=11,
                        bbox=dict(boxstyle="circle,pad=0.16", facecolor="#C2410C", edgecolor="white", lw=0.7))

    # Panel 3: Close-Up of Actual Cut 6.25 mm Holes Inside Isocortex_right & TH_right & MB_right!
    # Look directly into the medial/ventral cavity of Isocortex_right + dorsal TH_right + MB_right
    c1 = v_iso - v_iso.mean(axis=0) + np.array([0.0, -34.0, 0.0])
    c2 = v_th - v_th.mean(axis=0) + np.array([0.0,  22.0,  16.0])
    c3 = v_mb - v_mb.mean(axis=0) + np.array([0.0,  28.0, -18.0])
    render_ortho(
        axes[1, 0], [(c1, f_iso, GRAY_RGB), (c2, f_th, GRAY_RGB), (c3, f_mb, GRAY_RGB)],
        np.array([-0.85, 0.25, -0.45]), np.array([0.0, 0.0, 1.0]),
        "3. Close-Up of Actual Cut 6.25 mm Pockets (Isocortex Cavity, TH, MB)",
        pad_frac=0.06,
    )

    # Panel 4: Slicer Layer Cross-Section at Z = 2.40 mm on plate_right_magnetic.3mf!
    ax4 = axes[1, 1]
    ax4.set_facecolor("#0F172A")
    packed = pack_flat_right()
    for p in packed:
        segs = slice_z_plane(p["v"], p["f"], 2.40)
        if not segs:
            continue
        col = "#38BDF8" if p["name"] in ("Isocortex", "CB", "HB") else "#94A3B8"
        lc = LineCollection(np.array(segs), colors=col, linewidths=1.35)
        ax4.add_collection(lc)
        c = p["v"].mean(axis=0)
        tag = f"{p['name']}\n(DROP MAGNET)" if p["name"] in ("Isocortex", "CB", "HB") else p["name"]
        ax4.text(c[0], c[1], tag, fontsize=7.6, fontweight="bold",
                 color="#F8FAFC" if p["name"] in ("Isocortex", "CB", "HB") else "#CBD5E1",
                 ha="center", va="center",
                 bbox=dict(boxstyle="round,pad=0.14", facecolor="#1E293B", edgecolor=col, alpha=0.85, lw=0.7))
    ax4.add_patch(Rectangle((-110, -110), 220, 220, fill=False, edgecolor="#475569", lw=1.2, ls="--"))
    ax4.set_xlim(-115, 115); ax4.set_ylim(-115, 115)
    ax4.set_aspect("equal"); ax4.set_xticks([]); ax4.set_yticks([])
    ax4.set_title("4. Slicer Verification at Z = 2.40 mm (3 Clean 6.35 mm Pause Cavities!)",
                  fontsize=10.8, fontweight="bold", color="#0F172A", pad=7)

    fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.945])
    out_img = SCRIPT_DIR / "magnet_assembly_guide.png"
    fig.savefig(out_img, dpi=180)
    plt.close(fig)
    print(f"Saved {out_img.name}")

    # Bundle complete magnetic ZIP pack
    out_zip = SCRIPT_DIR / "mouse_brain_magnetic_pack.zip"
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in [
            "plate_right_magnetic.3mf",
            "plate_left_main_magnetic.3mf",
            "plate_left_histology_3swap_magnetic.3mf",
            "plate_left_histology_dual_face_magnetic.3mf",
            "mouse_brain_magnetic_assembled.3mf",
            "magnet_plan.json",
            "magnet_assembly_guide.png",
        ]:
            zf.write(SCRIPT_DIR / rel, arcname=rel)
        for folder in ("stl_assembled", "stl_flat_on_bed", "stl_histology_windows"):
            for p in sorted((SCRIPT_DIR / folder).glob("*.stl")):
                zf.write(p, arcname=f"{folder}/{p.name}")
    print(f"Created {out_zip.name}: {out_zip.stat().st_size / (1024*1024):.2f} MB")


if __name__ == "__main__":
    main()
