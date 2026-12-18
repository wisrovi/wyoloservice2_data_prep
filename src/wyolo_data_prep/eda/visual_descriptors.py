"""Parallel 16-D spectral/spatial descriptors, FFT motion-blur, OOD Mahalanobis, and PCA/t-SNE."""

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from PIL import Image


def _fft_high_freq_ratio(luma: np.ndarray) -> float:
    """Compute high-frequency energy ratio via 2D FFT to distinguish motion blur from smooth surfaces."""
    fshift = np.fft.fftshift(np.fft.fft2(luma - luma.mean()))
    mag = np.abs(fshift)
    h, w = luma.shape
    cy, cx = h // 2, w // 2
    r = max(4, min(h, w) // 6)
    yy, xx = np.ogrid[:h, :w]
    low_mask = (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r
    total_energy = max(1e-9, float(mag.sum()))
    high_energy = float(mag[~low_mask].sum())
    return high_energy / total_energy


def _extract_features(args: Tuple[str, Path]) -> Optional[Tuple[Dict[str, Any], np.ndarray]]:
    """Compute 16-D spectral/spatial feature vector including FFT sharpness and border cues."""
    split, img_path = args
    try:
        with Image.open(img_path) as im:
            rgb_im = im.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR)
            hsv_arr = np.asarray(rgb_im.convert("HSV"), dtype=np.float64)
        arr = np.asarray(rgb_im, dtype=np.float64)
        luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

        lap = (
            -4.0 * luma[1:-1, 1:-1]
            + luma[:-2, 1:-1]
            + luma[2:, 1:-1]
            + luma[1:-1, :-2]
            + luma[1:-1, 2:]
        )
        luminance = float(luma.mean())
        contrast = float(luma.std())
        sharpness = float(lap.var())
        fft_ratio = _fft_high_freq_ratio(luma)

        # 4-quadrant luminance + HSV saturation/value + border luminance
        q1, q2 = float(luma[:32, :32].mean()), float(luma[:32, 32:].mean())
        q3, q4 = float(luma[32:, :32].mean()), float(luma[32:, 32:].mean())
        sat_mean, val_mean = float(hsv_arr[:, :, 1].mean()), float(hsv_arr[:, :, 2].mean())
        border_luma = float(np.concatenate([luma[:6, :].ravel(), luma[-6:, :].ravel()]).mean())

        means = arr.mean(axis=(0, 1))
        stds = arr.std(axis=(0, 1))
        vec = np.array(
            [
                means[0], means[1], means[2], stds[0], stds[1], stds[2],
                sat_mean, val_mean, q1, q2, q3, q4,
                luminance, contrast, sharpness, fft_ratio,
            ],
            dtype=np.float64,
        )
        rec = {
            "split": split,
            "path": str(img_path),
            "name": img_path.name,
            "luminance": round(luminance, 2),
            "contrast": round(contrast, 2),
            "sharpness": round(sharpness, 2),
            "fft_sharpness": round(fft_ratio, 4),
            "border_luma": round(border_luma, 2),
        }
        return rec, vec
    except Exception:
        return None


def _project_pca(features: np.ndarray) -> np.ndarray:
    """Project N x D matrix onto top 2 principal components using NumPy SVD."""
    if len(features) < 2:
        return np.zeros((len(features), 2), dtype=np.float64)
    centered = features - features.mean(axis=0, keepdims=True)
    stds = centered.std(axis=0, keepdims=True)
    stds[stds < 1e-8] = 1.0
    normed = centered / stds
    _, _, vt = np.linalg.svd(normed, full_matrices=False)
    coords = normed @ vt[:2].T
    if coords.shape[1] < 2:
        coords = np.pad(coords, ((0, 0), (0, 2 - coords.shape[1])))
    return coords


def _project_tsne(features: np.ndarray, seed: int, steps: int = 160) -> np.ndarray:
    """Lightweight pure-NumPy 2D t-SNE over standardized visual descriptors."""
    n = len(features)
    if n < 6:
        return _project_pca(features)
    centered = features - features.mean(axis=0, keepdims=True)
    stds = centered.std(axis=0, keepdims=True)
    stds[stds < 1e-8] = 1.0
    x = centered / stds

    sq = np.sum(x**2, axis=1, keepdims=True) + np.sum(x**2, axis=1) - 2.0 * (x @ x.T)
    sq = np.maximum(sq, 0.0)
    sigma2 = max(1e-4, float(np.median(sq[sq > 0])) if np.any(sq > 0) else 1.0)
    p = np.exp(-sq / (2.0 * sigma2))
    np.fill_diagonal(p, 0.0)
    p = (p + p.T) / max(1e-12, 2.0 * p.sum())
    p = np.maximum(p, 1e-12)

    rng = np.random.default_rng(seed)
    y = rng.normal(0.0, 1e-4, size=(n, 2))
    vel = np.zeros_like(y)
    for step in range(steps):
        dist = np.sum(y**2, axis=1, keepdims=True) + np.sum(y**2, axis=1) - 2.0 * (y @ y.T)
        inv = 1.0 / (1.0 + np.maximum(dist, 0.0))
        np.fill_diagonal(inv, 0.0)
        q = np.maximum(inv / max(1e-12, inv.sum()), 1e-12)
        pq = (p - q) * inv
        grad = 4.0 * ((pq.sum(axis=1, keepdims=True) * y) - (pq @ y))
        momentum = 0.5 if step < 80 else 0.8
        vel = momentum * vel - 40.0 * grad
        y += vel
        y -= y.mean(axis=0, keepdims=True)
    return y


def _compute_domain_shift(records: List[Dict[str, Any]], mat: np.ndarray) -> Dict[str, Any]:
    """Measure standardized centroid distance between train and val visual feature spaces."""
    train_idx = [i for i, r in enumerate(records) if r["split"] == "train"]
    val_idx = [i for i, r in enumerate(records) if r["split"] == "val"]
    if not train_idx or not val_idx:
        return {"score": None, "status": "N/A"}
    stds = mat.std(axis=0)
    stds[stds < 1e-8] = 1.0
    normed = (mat - mat.mean(axis=0)) / stds
    dist = float(np.linalg.norm(normed[train_idx].mean(axis=0) - normed[val_idx].mean(axis=0)))
    status = "LOW" if dist < 0.8 else ("MODERATE" if dist < 1.6 else "HIGH")
    return {"score": round(dist, 3), "status": status}


def _compute_ood_outliers(records: List[Dict[str, Any]], mat: np.ndarray) -> List[Dict[str, Any]]:
    """Rank val/test images by regularized Mahalanobis distance from the train distribution."""
    train_idx = [i for i, r in enumerate(records) if r["split"] == "train"]
    eval_idx = [i for i, r in enumerate(records) if r["split"] in {"val", "test"}]
    if len(train_idx) < 3 or not eval_idx:
        return []
    stds = mat[train_idx].std(axis=0)
    stds[stds < 1e-8] = 1.0
    train_norm = (mat[train_idx] - mat[train_idx].mean(axis=0)) / stds
    eval_norm = (mat[eval_idx] - mat[train_idx].mean(axis=0)) / stds
    cov = np.cov(train_norm, rowvar=False) + 1e-2 * np.eye(train_norm.shape[1])
    inv_cov = np.linalg.pinv(cov)
    mu = train_norm.mean(axis=0)

    outliers: List[Dict[str, Any]] = []
    for pos, r_idx in enumerate(eval_idx):
        diff = eval_norm[pos] - mu
        mdist = float(np.sqrt(max(0.0, diff @ inv_cov @ diff.T)))
        outliers.append({
            "name": records[r_idx]["name"],
            "split": records[r_idx]["split"],
            "path": records[r_idx]["path"],
            "mahalanobis": round(mdist, 3),
        })
    return sorted(outliers, key=lambda item: -item["mahalanobis"])[:10]


def _compute_shortcut_bias(records: List[Dict[str, Any]], task_type: str) -> Dict[str, Any]:
    """Estimate background-shortcut risk by comparing border-luminance spread across classes."""
    if task_type != "classify":
        return {"risk": "N/A", "border_spread": 0.0}
    by_cls: Dict[str, List[float]] = {}
    for rec in records:
        by_cls.setdefault(Path(rec["path"]).parent.name, []).append(float(rec["border_luma"]))
    if len(by_cls) < 2:
        return {"risk": "LOW", "border_spread": 0.0}
    cls_means = [float(np.mean(vals)) for vals in by_cls.values()]
    spread = round(float(max(cls_means) - min(cls_means)), 2)
    risk = "HIGH" if spread >= 40.0 else ("MODERATE" if spread >= 20.0 else "LOW")
    return {"risk": risk, "border_spread": spread}


def _compute_class_similarity(records: List[Dict[str, Any]], mat: np.ndarray, task_type: str) -> List[Dict[str, Any]]:
    """Compute top cosine-similar class pairs based on visual centroids (classification)."""
    if task_type != "classify":
        return []
    by_cls: Dict[str, List[int]] = {}
    for idx, rec in enumerate(records):
        by_cls.setdefault(Path(rec["path"]).parent.name, []).append(idx)
    if len(by_cls) < 2:
        return []
    centroids = {c: mat[idxs].mean(axis=0) for c, idxs in by_cls.items()}
    names = sorted(centroids)[:10]
    pairs: List[Dict[str, Any]] = []
    for i, ca in enumerate(names):
        for cb in names[i + 1:]:
            va, vb = centroids[ca], centroids[cb]
            denom = max(1e-9, float(np.linalg.norm(va) * np.linalg.norm(vb)))
            pairs.append({"pair": f"{ca} vs {cb}", "cosine_similarity": round(float(np.dot(va, vb) / denom), 4)})
    return sorted(pairs, key=lambda p: -p["cosine_similarity"])[:5]


def analyze_visual_descriptors(
    images_by_split: Dict[str, List[Path]],
    sample_limit: int = 120,
    seed: int = 42,
    task_type: str = "detect",
) -> Dict[str, Any]:
    """Sample images deterministically in parallel and compute 16-D visual, OOD, and drift metrics."""
    rng = random.Random(seed)
    active_splits = [s for s, paths in images_by_split.items() if paths]
    if not active_splits:
        return {
            "sampled_count": 0, "records": [], "pca": [], "tsne": [],
            "sharpest": [], "blurriest": [], "darkest": [], "brightest": [],
            "domain_shift": {"score": None, "status": "N/A"},
            "ood_outliers": [], "shortcut_bias": {"risk": "N/A", "border_spread": 0.0},
            "class_similarity": [],
        }

    per_split = max(1, sample_limit // len(active_splits))
    sampled: List[Tuple[str, Path]] = []
    for split in active_splits:
        pool = list(images_by_split[split])
        rng.shuffle(pool)
        sampled.extend((split, p) for p in pool[:per_split])

    workers = min(8, os.cpu_count() or 4)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        extracted = [item for item in pool.map(_extract_features, sampled) if item is not None]

    if not extracted:
        return {
            "sampled_count": 0, "records": [], "pca": [], "tsne": [],
            "sharpest": [], "blurriest": [], "darkest": [], "brightest": [],
            "domain_shift": {"score": None, "status": "N/A"},
            "ood_outliers": [], "shortcut_bias": {"risk": "N/A", "border_spread": 0.0},
            "class_similarity": [],
        }

    records = [item[0] for item in extracted]
    mat = np.vstack([item[1] for item in extracted])
    pca_coords = _project_pca(mat)
    tsne_coords = _project_tsne(mat, seed=seed)

    pca_points = [{"split": rec["split"], "x": float(pca_coords[i, 0]), "y": float(pca_coords[i, 1]), "name": rec["name"]} for i, rec in enumerate(records)]
    tsne_points = [{"split": rec["split"], "x": float(tsne_coords[i, 0]), "y": float(tsne_coords[i, 1]), "name": rec["name"]} for i, rec in enumerate(records)]

    ordered_sharp = sorted(records, key=lambda r: r["sharpness"])
    ordered_luma = sorted(records, key=lambda r: r["luminance"])
    return {
        "sampled_count": len(records),
        "mean_luminance": round(float(np.mean([r["luminance"] for r in records])), 2),
        "mean_contrast": round(float(np.mean([r["contrast"] for r in records])), 2),
        "mean_sharpness": round(float(np.mean([r["sharpness"] for r in records])), 2),
        "mean_fft_sharpness": round(float(np.mean([r["fft_sharpness"] for r in records])), 4),
        "records": records,
        "pca": pca_points,
        "tsne": tsne_points,
        "blurriest": ordered_sharp[:3],
        "sharpest": ordered_sharp[-3:][::-1],
        "darkest": ordered_luma[:3],
        "brightest": ordered_luma[-3:][::-1],
        "domain_shift": _compute_domain_shift(records, mat),
        "ood_outliers": _compute_ood_outliers(records, mat),
        "shortcut_bias": _compute_shortcut_bias(records, task_type),
        "class_similarity": _compute_class_similarity(records, mat, task_type),
        "mosaic_paths": [r["path"] for r in records[:15]],
    }
