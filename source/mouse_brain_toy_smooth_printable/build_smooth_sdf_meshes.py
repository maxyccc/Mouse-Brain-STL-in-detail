"""
Step 1: Build print-optimized, spike-free, skirt-free watertight 3D mouse brain solids
via 3D Euclidean Morphological Closing + Opening + Post-Boolean Skirt Cleanup + SDF Polish.

- Uses official Allen CCFv3 25 um annotation volume block-pooled cleanly to 0.50 mm (10x scale)
  with exact midline preservation at 56.875 mm.
- Eliminates fragile hanging stalks (CB flocculus/paraflocculus, HY spikes, HB nerve roots)
  and razor-thin boolean clearance skirts (< 2.0 mm) while preserving 94-99% anatomical volume.
- Outputs watertight whole-brain region STLs into ./_smooth_bases/ and a Before-vs-After
  comparison render (before_vs_after_smoothing.png).
"""

from __future__ import annotations

import gzip
import json
import struct
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_fill_holes, distance_transform_edt, gaussian_filter, label
from skimage.measure import marching_cubes
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection

SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR = SCRIPT_DIR.parent / "mouse_brain_toy"
GROOVED_DIR = SCRIPT_DIR.parent / "mouse_brain_toy_grooved"
RAW_DIR = BASE_DIR / "raw_meshes"
CACHE_DIR = GROOVED_DIR / "atlas_cache"
OUT_BASES = SCRIPT_DIR / "_smooth_bases"

SCALE_UM_TO_MM = 0.01
MIDLINE_ALLEN_Z_MM = 56.875
VOX_MM = 0.50  # 2x block-pooled from 0.25 mm -> 0.50 mm at 10x scale
CLEARANCE_MM = 0.40  # 0.35 mm target + 0.05 mm smooth surface margin

# Regions in exact inner -> outer order:
# (acronym, extra_fill_acronyms, r_close_mm, r_open_mm, r_skirt_mm, expected_cores, sigma_mm)
REGION_SPECS = [
    ("HPF",       [],      0.8, 1.00, 0.85, 2, 0.65),
    ("TH",        [],      1.0, 1.40, 1.00, 1, 0.70),
    ("HY",        [],      1.0, 1.40, 1.00, 1, 0.70),
    ("STR",       [],      1.0, 1.40, 1.00, 1, 0.70),
    ("MB",        [],      1.0, 1.40, 1.00, 1, 0.70),
    ("HB",        [],      1.0, 1.40, 1.00, 1, 0.70),
    ("CB",        ["arb"], 1.1, 1.45, 1.00, 1, 0.70),
    ("OLF",       [],      1.0, 1.35, 0.95, 2, 0.65),
    ("Isocortex", [],      0.8, 1.00, 0.90, 2, 0.65),
]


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


def block_pool_mask(mask_25: np.ndarray, min_votes: int = 4) -> np.ndarray:
    """Block-pool (528, 320, 456) boolean mask to (264, 160, 228) preserving exact symmetry."""
    s = mask_25.reshape(264, 2, 160, 2, 228, 2).sum(axis=(1, 3, 5))
    return s >= min_votes


def keep_top_cores(mask: np.ndarray, k: int, min_ratio: float = 0.25) -> np.ndarray:
    """Keep up to k largest connected components (discarding any smaller than min_ratio * largest)."""
    lbl, n = label(mask)
    if n == 0:
        return mask
    counts = np.bincount(lbl.ravel())[1:]
    order = np.argsort(counts)[::-1]
    largest = counts[order[0]]
    keep_ids = []
    for idx in order[:k]:
        if counts[idx] >= largest * min_ratio:
            keep_ids.append(idx + 1)
    return np.isin(lbl, keep_ids)


def morph_close(mask: np.ndarray, r_mm: float) -> np.ndarray:
    if r_mm <= 0:
        return mask
    pad = int(np.ceil(r_mm / VOX_MM)) + 2
    mp = np.pad(mask, pad, mode="constant", constant_values=False)
    dil = (distance_transform_edt(~mp) * VOX_MM) <= r_mm
    clo = (distance_transform_edt(dil) * VOX_MM) >= r_mm
    return clo[pad:-pad, pad:-pad, pad:-pad]


def morph_open_cores(mask: np.ndarray, r_mm: float, k_cores: int) -> np.ndarray:
    if r_mm <= 0 or not np.any(mask):
        return mask
    d_in = distance_transform_edt(mask) * VOX_MM
    eroded = d_in >= r_mm
    if not np.any(eroded):
        return mask
    core = keep_top_cores(eroded, k_cores)
    opened = (distance_transform_edt(~core) * VOX_MM) <= r_mm
    return opened


def save_binary_stl(path: Path, v: np.ndarray, f: np.ndarray) -> None:
    tris = v[f]
    fn = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    dt = np.dtype([("normal", "<f4", (3,)), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    arr = np.zeros(len(f), dtype=dt)
    arr["normal"] = fn.astype(np.float32)
    arr["v"] = tris.astype(np.float32)
    header = b"Allen CCFv3 Smooth Print-Optimized Mouse Brain (10x)".ljust(80, b"\x00")
    with open(path, "wb") as fp:
        fp.write(header)
        fp.write(struct.pack("<I", len(f)))
        fp.write(arr.tobytes())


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


def verify_watertight(v: np.ndarray, f: np.ndarray) -> tuple[bool, float]:
    dc: dict[tuple[int, int], int] = defaultdict(int)
    for a, b, c in f:
        ai, bi, ci = int(a), int(b), int(c)
        dc[(ai, bi)] += 1
        dc[(bi, ci)] += 1
        dc[(ci, ai)] += 1
    same = sum(1 for c in dc.values() if c > 1)
    bnd = sum(1 for (u, w) in dc if dc.get((w, u), 0) == 0)
    v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    vol = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)
    return (same == 0 and bnd == 0 and vol > 0), vol


def taubin_smooth(v: np.ndarray, f: np.ndarray, iters: int = 6, lam: float = 0.50, mu: float = -0.53) -> np.ndarray:
    """Volume-preserving Taubin surface smoothing to eliminate marching-cubes voxel ripples."""
    v = v.copy()
    edges = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    edges = np.vstack([edges, edges[:, ::-1]])
    deg = np.maximum(np.bincount(edges[:, 0], minlength=len(v)).astype(np.float64), 1.0)
    src = edges[:, 0]
    dst = edges[:, 1]
    for _ in range(iters):
        for w in (lam, mu):
            acc = np.zeros_like(v)
            np.add.at(acc, src, v[dst])
            avg = acc / deg[:, None]
            v = v + w * (avg - v)
    return v


def mask_to_smooth_mesh(mask: np.ndarray, sigma_mm: float, y_center_mm: float, z_floor_mm: float) -> tuple[np.ndarray, np.ndarray]:
    """Compute smooth Gaussian-polished SDF on tight bbox and extract watertight mesh in Z-up slicer coords."""
    nz = np.nonzero(mask)
    pad = 8
    x0, x1 = max(0, int(nz[0].min()) - pad), min(mask.shape[0], int(nz[0].max()) + pad + 1)
    y0, y1 = max(0, int(nz[1].min()) - pad), min(mask.shape[1], int(nz[1].max()) + pad + 1)
    z0, z1 = max(0, int(nz[2].min()) - pad), min(mask.shape[2], int(nz[2].max()) + pad + 1)

    sub = mask[x0:x1, y0:y1, z0:z1]
    # Add outer 2-voxel False frame so marching cubes always closes cleanly
    sub_p = np.pad(sub, 2, mode="constant", constant_values=False)
    sdf = distance_transform_edt(sub_p) * VOX_MM - distance_transform_edt(~sub_p) * VOX_MM
    sdf_sm = gaussian_filter(sdf, sigma=sigma_mm / VOX_MM)
    # Enforce negative border so surface never opens at bbox
    sdf_sm[0, :, :] = -2.0; sdf_sm[-1, :, :] = -2.0
    sdf_sm[:, 0, :] = -2.0; sdf_sm[:, -1, :] = -2.0
    sdf_sm[:, :, 0] = -2.0; sdf_sm[:, :, -1] = -2.0

    verts_ijk, faces, _, _ = marching_cubes(sdf_sm, level=0.0, spacing=(VOX_MM, VOX_MM, VOX_MM))
    # Map local padded coords -> exact Allen mm (block center of index i is 0.50*i + 0.125 mm!)
    x_allen = (x0 - 2) * VOX_MM + verts_ijk[:, 0] + 0.125
    y_allen = (y0 - 2) * VOX_MM + verts_ijk[:, 1] + 0.125
    z_allen = (z0 - 2) * VOX_MM + verts_ijk[:, 2] + 0.125

    # Proper SO(3) rotation (det=+1) to Z-up slicer coordinates
    v = np.column_stack([
        z_allen - MIDLINE_ALLEN_Z_MM,
        -x_allen - y_center_mm,
        -y_allen - z_floor_mm,
    ])
    faces = faces.astype(np.int32)
    # Volume-preserving Taubin polish to remove subtle marching-cubes ripples
    v = taubin_smooth(v, faces, iters=6, lam=0.50, mu=-0.53)
    # Ensure positive outward signed volume
    v0, v1, v2 = v[faces[:, 0]], v[faces[:, 1]], v[faces[:, 2]]
    vol = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)
    if vol < 0:
        faces = faces[:, [0, 2, 1]].copy()
    return v, faces


def render_pair(ax: plt.Axes, v: np.ndarray, f: np.ndarray, vd: np.ndarray, title: str) -> None:
    vd = vd / np.linalg.norm(vd)
    up_h = np.array([0.0, 0.0, 1.0])
    rt = np.cross(up_h, vd); rt /= np.linalg.norm(rt)
    up = np.cross(vd, rt); up /= np.linalg.norm(up)
    l1 = 0.50 * vd + 0.65 * up + 0.45 * rt; l1 /= np.linalg.norm(l1)
    l2 = 0.55 * vd - 0.35 * up - 0.55 * rt; l2 /= np.linalg.norm(l2)
    tris = v[f]
    fn = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    keep = (fn @ vd) > -0.05
    tris, fn = tris[keep], fn[keep]
    x2, y2 = tris @ rt, tris @ up
    zd = (tris @ vd).mean(axis=1)
    d1 = np.clip(fn @ l1, 0, 1); d2 = np.clip(fn @ l2, 0, 1)
    h1 = l1 + vd; h1 /= np.linalg.norm(h1)
    sp = np.clip(fn @ h1, 0, 1) ** 22
    rgb = np.array([0.74, 0.77, 0.80])
    inten = 0.24 + 0.64 * d1 + 0.16 * d2
    col = np.clip(rgb[None, :] * inten[:, None] + 0.14 * sp[:, None], 0, 1)
    polys = np.stack([x2, y2], axis=-1)
    o = np.argsort(zd)
    ax.add_collection(PolyCollection(polys[o], facecolors=col[o], edgecolors="none", antialiaseds=False))
    ax.set_aspect("equal"); ax.set_facecolor("#F4F6F9")
    mnx, mxx = polys[:, :, 0].min(), polys[:, :, 0].max()
    mny, mxy = polys[:, :, 1].min(), polys[:, :, 1].max()
    pad = 0.10 * max(mxx - mnx, mxy - mny)
    ax.set_xlim(mnx - pad, mxx + pad); ax.set_ylim(mny - pad, mxy + pad)
    ax.set_xticks([]); ax.set_yticks([])
    for spn in ax.spines.values(): spn.set_color("#CBD5E1")
    ax.set_title(title, fontsize=10, fontweight="bold", color="#0F172A", pad=6)


def main() -> None:
    OUT_BASES.mkdir(parents=True, exist_ok=True)
    y_center_mm, z_floor_mm = compute_global_alignment()
    vol, acr_to_ids = load_atlas()

    occupied_dilated = np.zeros((264, 160, 228), dtype=bool)
    smooth_meshes = {}

    print("=== Generating Print-Optimized Morphologically Opened & SDF-Smoothed Base Solids ===")
    for reg, extra_acrs, r_close, r_open, r_skirt, k_cores, sigma_mm in REGION_SPECS:
        ids = set(acr_to_ids[reg])
        for ea in extra_acrs:
            ids |= acr_to_ids[ea]
        m25 = np.isin(vol, np.array(sorted(ids), dtype=np.uint32))
        m = block_pool_mask(m25, min_votes=4)
        # Enforce exact left-right symmetry on the voxel grid
        m = m | m[:, :, ::-1]
        raw_vox = int(m.sum())

        # 1. Fill internal voids & light closing to bridge tiny clefts
        m = binary_fill_holes(m)
        m = morph_close(m, r_close)

        # 2. Morphological opening + core retention -> removes fragile stalks, spikes & ears!
        m_open = morph_open_cores(m, r_open, k_cores)

        # 3. Subtract already-placed inner regions (with clearance) + post-cut skirt cleanup!
        m_cut = m_open & (~occupied_dilated)
        m_reopen = morph_open_cores(m_cut, r_skirt, k_cores)
        m_clean = m_reopen & m_cut
        # Re-enforce exact symmetry
        m_clean = m_clean | m_clean[:, :, ::-1]

        # Record dilated mask for outer shells
        occupied_dilated |= ((distance_transform_edt(~m_clean) * VOX_MM) <= CLEARANCE_MM)

        # 4. Extract silky-smooth watertight mesh via Gaussian-polished SDF + Marching Cubes
        v, f = mask_to_smooth_mesh(m_clean, sigma_mm, y_center_mm, z_floor_mm)
        ok, vol_mm3 = verify_watertight(v, f)
        if not ok:
            raise RuntimeError(f"Watertight check failed on smooth {reg}!")

        save_binary_stl(OUT_BASES / f"{reg}_smooth.stl", v, f)
        smooth_meshes[reg] = (v, f)
        pct = 100.0 * m_clean.sum() / max(raw_vox, 1)
        print(f"   {reg:10s} | kept={pct:5.1f}% vox | tris={len(f):6d} | vol={vol_mm3:8.1f} mm^3 | wt={ok}")

    # Render Before vs After comparison for the 4 trickiest print parts: CB, HY, MB, HB (Right hemisphere view)
    fig, axes = plt.subplots(2, 4, figsize=(16, 8.2), dpi=175, facecolor="white")
    fig.suptitle(
        "Before vs. After Print-Optimization (3D Morphological Opening + Skirt Removal + SDF Polish)",
        fontsize=13, fontweight="bold", color="#0F172A", y=0.975,
    )
    show = [
        ("CB", np.array([1.0, -0.5, 0.4])),
        ("HY", np.array([1.0,  0.4, 0.3])),
        ("MB", np.array([1.0,  0.3, 0.3])),
        ("HB", np.array([1.0, -0.3, 0.35])),
    ]
    for col_i, (reg, vd) in enumerate(show):
        v_old, f_old = load_binary_stl(BASE_DIR / "stl_assembled" / f"{reg}_right.stl")
        # Quick clip smooth mesh to X >= 0 for fair visual comparison
        v_new, f_new = smooth_meshes[reg]
        keep_f = (v_new[f_new, 0].mean(axis=1)) >= 0.0
        render_pair(axes[0, col_i], v_old, f_old, vd, f"BEFORE: Raw {reg} (Hanging Stalks/Fins)")
        render_pair(axes[1, col_i], v_new, f_new[keep_f], vd, f"AFTER: Smooth {reg} (Chunky & Printable)")

    fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.94])
    out_cmp = SCRIPT_DIR / "before_vs_after_smoothing.png"
    fig.savefig(out_cmp, dpi=175)
    plt.close(fig)
    print(f"\nSaved comparison preview: {out_cmp.name}")


if __name__ == "__main__":
    main()
