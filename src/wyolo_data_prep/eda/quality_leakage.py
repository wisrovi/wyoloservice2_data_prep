"""Parallel image integrity validation, EXIF/color checks, SHA-1 & dHash leakage detection."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
from PIL import Image


def _compute_dhash(im: Image.Image) -> int | None:
    """Compute a 64-bit difference hash (dHash), returning None for flat uniform images."""
    gray = np.asarray(im.convert("L").resize((9, 8), Image.Resampling.BILINEAR), dtype=np.int16)
    if float(gray.std()) < 1.0:
        return None
    diff = gray[:, 1:] > gray[:, :-1]
    bits = 0
    for val in diff.flatten():
        bits = (bits << 1) | int(bool(val))
    return bits


def _hamming_distance(a: int, b: int) -> int:
    """Return Hamming distance between two 64-bit integer hashes."""
    return (a ^ b).bit_count()


def _inspect_single_image(args: Tuple[str, Path, int]) -> Dict[str, Any]:
    """Inspect one image for corruption, resolution, EXIF orientation, color mode, and hashes."""
    split, img_path, min_dim = args
    try:
        raw_bytes = img_path.read_bytes()
        sha1 = hashlib.sha1(raw_bytes).hexdigest()
        with Image.open(img_path) as im:
            im.verify()
        with Image.open(img_path) as im:
            width, height = im.size
            mode = im.mode
            exif = im.getexif()
            orientation = int(exif.get(274, 1)) if exif else 1
            has_gps = bool(exif.get(34853)) if exif else False
            has_camera = bool(exif.get(271) or exif.get(272)) if exif else False
            dhash = _compute_dhash(im)
        return {
            "ok": True,
            "split": split,
            "path": str(img_path),
            "name": img_path.name,
            "width": width,
            "height": height,
            "small": min(width, height) < min_dim,
            "exif_rotated": orientation != 1,
            "has_gps": has_gps,
            "has_camera_meta": has_camera,
            "non_rgb": mode != "RGB",
            "sha1": sha1,
            "dhash": dhash,
        }
    except Exception:
        return {"ok": False, "split": split, "path": str(img_path), "name": img_path.name}


def audit_quality_and_leakage(
    images_by_split: Dict[str, List[Path]],
    min_dimension: int = 64,
    phash_threshold: int = 4,
) -> Dict[str, Any]:
    """Audit image readability, EXIF/color anomalies, and exact + perceptual cross-split leakage."""
    tasks = [(split, p, min_dimension) for split, paths in images_by_split.items() for p in paths]
    workers = min(8, os.cpu_count() or 4)
    results: List[Dict[str, Any]] = []
    if tasks:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_inspect_single_image, tasks))

    corrupt_files: List[str] = []
    small_files: List[Dict[str, Any]] = []
    exif_rotated = 0
    exif_gps_count = 0
    exif_camera_count = 0
    non_rgb_count = 0
    manifest_rows: List[str] = []
    seen_sha1: Dict[str, Tuple[str, str]] = {}
    seen_dhash: List[Tuple[int, str, str]] = []
    duplicates: List[Dict[str, str]] = []
    cross_split_leaks: List[Dict[str, str]] = []
    near_duplicate_leaks: List[Dict[str, Any]] = []

    for item in results:
        if not item["ok"]:
            corrupt_files.append(item["path"])
            continue
        if item["small"]:
            small_files.append(
                {"file": item["name"], "split": item["split"], "width": item["width"], "height": item["height"]}
            )
        if item["exif_rotated"]:
            exif_rotated += 1
        if item["has_gps"]:
            exif_gps_count += 1
        if item["has_camera_meta"]:
            exif_camera_count += 1
        if item["non_rgb"]:
            non_rgb_count += 1
        manifest_rows.append(f"{item['split']}/{item['name']}:{item['sha1']}")

        sha1 = item["sha1"]
        split = item["split"]
        if sha1 in seen_sha1:
            prev_name, prev_split = seen_sha1[sha1]
            rec = {"img1": item["name"], "split1": split, "img2": prev_name, "split2": prev_split}
            duplicates.append(rec)
            if prev_split != split:
                cross_split_leaks.append(rec)
        else:
            seen_sha1[sha1] = (item["name"], split)
            # Check perceptual dHash against previously seen images in other splits (bounded for O(N))
            dhash = item["dhash"]
            if dhash is not None:
                if len(seen_dhash) <= 2500:
                    for prev_dh, prev_n, prev_sp in seen_dhash:
                        if prev_sp != split and _hamming_distance(dhash, prev_dh) <= phash_threshold:
                            near_duplicate_leaks.append(
                                {"img1": item["name"], "split1": split, "img2": prev_n, "split2": prev_sp}
                            )
                            break
                seen_dhash.append((dhash, item["name"], split))

    fingerprint = hashlib.sha256("\n".join(sorted(manifest_rows)).encode("utf-8")).hexdigest()
    return {
        "corrupt_count": len(corrupt_files),
        "small_count": len(small_files),
        "duplicate_count": len(duplicates),
        "cross_split_leak_count": len(cross_split_leaks),
        "near_duplicate_leak_count": len(near_duplicate_leaks),
        "exif_rotated_count": exif_rotated,
        "exif_gps_count": exif_gps_count,
        "exif_camera_count": exif_camera_count,
        "non_rgb_count": non_rgb_count,
        "dataset_fingerprint": fingerprint,
        "corrupt_samples": corrupt_files[:20],
        "small_samples": small_files[:20],
        "duplicate_samples": duplicates[:20],
        "leak_samples": cross_split_leaks[:20],
        "near_leak_samples": near_duplicate_leaks[:20],
    }
