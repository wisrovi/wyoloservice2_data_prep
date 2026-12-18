"""Core dataset discovery, split/class statistics, Shannon entropy, COCO scale, and label geometry."""

import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import yaml
from PIL import Image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "val", "test")
GRID_SIZE = 8


def _resolve_split_dir(base_dir: Path, root_prefix: Any, split_spec: Any) -> Optional[Path]:
    """Resolve a YAML split entry into an existing filesystem directory."""
    if not split_spec:
        return None
    raw = str(split_spec)
    candidates = [Path(raw)] if Path(raw).is_absolute() else []
    if root_prefix:
        prefix = Path(str(root_prefix))
        if not prefix.is_absolute():
            prefix = base_dir / prefix
        candidates.append(prefix / raw)
    candidates.append(base_dir / raw)
    for cand in candidates:
        if cand.exists() and cand.is_dir():
            return cand
    return None


def discover_dataset_layout(dataset_path: str, task_type: str) -> Dict[str, Any]:
    """Discover split image directories, label directories, and class names."""
    path_obj = Path(dataset_path)
    split_dirs: Dict[str, Path] = {}
    class_names: Dict[int, str] = {}

    if task_type == "classify" or path_obj.is_dir():
        root = path_obj if path_obj.is_dir() else path_obj.parent
        for split in SPLITS:
            aliases = ("val", "valid") if split == "val" else (split,)
            for alias in aliases:
                cand = root / alias
                if cand.is_dir():
                    split_dirs[split] = cand
                    break
        if "train" in split_dirs:
            classes = sorted(p.name for p in split_dirs["train"].iterdir() if p.is_dir())
            class_names = {idx: name for idx, name in enumerate(classes)}
        return {
            "dataset_name": root.name,
            "root_dir": root,
            "task_type": task_type,
            "split_dirs": split_dirs,
            "class_names": class_names,
        }

    with open(path_obj, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}

    base_dir = path_obj.parent
    root_prefix = cfg.get("path")
    for split in SPLITS:
        spec = cfg.get(split) or (cfg.get("valid") if split == "val" else None)
        resolved = _resolve_split_dir(base_dir, root_prefix, spec)
        if resolved is not None:
            split_dirs[split] = resolved

    raw_names = cfg.get("names", {})
    if isinstance(raw_names, list):
        class_names = {idx: str(name) for idx, name in enumerate(raw_names)}
    elif isinstance(raw_names, dict):
        class_names = {int(k): str(v) for k, v in raw_names.items()}

    return {
        "dataset_name": path_obj.stem if path_obj.stem not in {"data", "dataset"} else base_dir.name,
        "root_dir": base_dir,
        "task_type": task_type,
        "split_dirs": split_dirs,
        "class_names": class_names,
    }


def _iter_images(directory: Path) -> List[Path]:
    """Return sorted image files inside a directory tree."""
    return sorted(
        p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def label_path_for_image(img_path: Path) -> Optional[Path]:
    """Resolve the YOLO .txt label path corresponding to an image path."""
    parts = list(img_path.parts)
    if "images" in parts:
        idx = len(parts) - 1 - parts[::-1].index("images")
        parts[idx] = "labels"
        cand = Path(*parts).with_suffix(".txt")
        if cand.is_file():
            return cand
    cand = img_path.with_suffix(".txt")
    return cand if cand.is_file() else None


def _box_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    """Compute IoU between two normalized (cx, cy, w, h) boxes."""
    ax1, ay1, ax2, ay2 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1, bx2, by2 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = max(1e-9, (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter)
    return inter / union


def parse_yolo_line(line: str, task_type: str) -> Optional[Tuple[int, float, float, float, float]]:
    """Parse a YOLO annotation line into (class_id, cx, cy, w, h)."""
    tokens = line.strip().split()
    if len(tokens) < 5:
        return None
    try:
        cls_id = int(float(tokens[0]))
        coords = [float(v) for v in tokens[1:]]
    except ValueError:
        return None

    if task_type == "segment" and len(coords) >= 6:
        xs, ys = coords[0::2], coords[1::2]
        return cls_id, (min(xs) + max(xs)) / 2.0, (min(ys) + max(ys)) / 2.0, max(xs) - min(xs), max(ys) - min(ys)
    if task_type == "obb" and len(coords) >= 8:
        xs, ys = coords[0::2][:4], coords[1::2][:4]
        return cls_id, (min(xs) + max(xs)) / 2.0, (min(ys) + max(ys)) / 2.0, max(xs) - min(xs), max(ys) - min(ys)
    return cls_id, coords[0], coords[1], coords[2], coords[3]


def compute_class_balance(counts: Dict[str, int]) -> Dict[str, Any]:
    """Compute imbalance ratio and normalized Shannon entropy across positive classes."""
    positive = [(name, c) for name, c in counts.items() if c > 0]
    if not positive:
        return {"imbalance_ratio": None, "entropy_pct": 0.0, "majority": None, "minority": None}
    ordered = sorted(positive, key=lambda item: (-item[1], item[0]))
    majority, minority = ordered[0], ordered[-1]
    ratio = round(majority[1] / minority[1], 2)
    total = sum(c for _, c in positive)
    if len(positive) == 1:
        entropy_pct = 100.0
    else:
        entropy = -sum((c / total) * math.log(c / total) for _, c in positive)
        entropy_pct = round(100.0 * entropy / math.log(len(positive)), 2)
    return {
        "imbalance_ratio": ratio,
        "entropy_pct": entropy_pct,
        "majority": {"name": majority[0], "count": majority[1]},
        "minority": {"name": minority[0], "count": minority[1]},
    }


def collect_dataset_metrics(layout: Dict[str, Any]) -> Dict[str, Any]:
    """Collect image, split, class, storage, COCO scale, and label geometry metrics."""
    task_type: str = layout["task_type"]
    split_dirs: Dict[str, Path] = layout["split_dirs"]
    class_names: Dict[int, str] = dict(layout["class_names"])

    images_by_split: Dict[str, List[Path]] = {}
    split_image_counts: Dict[str, int] = {s: 0 for s in SPLITS}
    split_bytes: Dict[str, int] = {s: 0 for s in SPLITS}
    class_by_split: Dict[str, Dict[str, int]] = {s: defaultdict(int) for s in SPLITS}
    widths: List[int] = []
    heights: List[int] = []
    aspect_ratios: List[float] = []

    bbox_areas: List[float] = []
    bbox_aspect_ratios: List[float] = []
    center_grid = [[0 for _ in range(GRID_SIZE)] for _ in range(GRID_SIZE)]
    background_images: Dict[str, int] = {s: 0 for s in SPLITS}
    invalid_boxes = 0
    invalid_polygons = 0
    invalid_keypoints = 0
    high_iou_pairs = 0
    inconsistent_class_pairs = 0
    edge_truncated_boxes = 0
    extreme_aspect_boxes = 0
    coco_scales = {"small": 0, "medium": 0, "large": 0}
    objects_per_image: List[int] = []
    fg_ratios: List[float] = []
    hard_samples: List[Dict[str, Any]] = []
    cooccurrence: Counter[Tuple[str, str]] = Counter()

    for split, s_dir in split_dirs.items():
        imgs = _iter_images(s_dir)
        images_by_split[split] = imgs
        split_image_counts[split] = len(imgs)

        for img_path in imgs:
            img_w, img_h = 640, 640
            try:
                split_bytes[split] += img_path.stat().st_size
                with Image.open(img_path) as im:
                    img_w, img_h = im.size
                    widths.append(img_w)
                    heights.append(img_h)
                    if img_h > 0:
                        aspect_ratios.append(round(img_w / img_h, 4))
            except OSError:
                pass

            if task_type == "classify":
                cls_label = img_path.parent.name
                class_by_split[split][cls_label] += 1
                continue

            lbl_path = label_path_for_image(img_path)
            if lbl_path is None:
                background_images[split] += 1
                objects_per_image.append(0)
                continue

            try:
                lines = lbl_path.read_text(encoding="utf-8").splitlines()
            except OSError:
                background_images[split] += 1
                objects_per_image.append(0)
                continue

            parsed_boxes: List[Tuple[int, float, float, float, float]] = []
            img_classes: set[str] = set()
            img_fg_area = 0.0
            img_small_cnt = 0
            img_edge_cnt = 0
            for raw_line in lines:
                if not raw_line.strip():
                    continue
                tokens = raw_line.strip().split()
                if task_type == "segment" and (len(tokens) < 7 or (len(tokens) - 1) % 2 != 0):
                    invalid_polygons += 1
                elif task_type == "pose" and len(tokens) > 5:
                    kpt_vals = tokens[5:]
                    if len(kpt_vals) % 3 != 0:
                        invalid_keypoints += 1
                parsed = parse_yolo_line(raw_line, task_type)
                if parsed is None:
                    invalid_boxes += 1
                    continue
                cls_id, cx, cy, bw, bh = parsed
                if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
                    invalid_boxes += 1
                    continue
                cls_label = class_names.get(cls_id, f"class_{cls_id}")
                class_names.setdefault(cls_id, cls_label)
                class_by_split[split][cls_label] += 1
                img_classes.add(cls_label)
                box_area = bw * bh
                img_fg_area += box_area
                bbox_areas.append(round(box_area, 6))
                if bh > 0:
                    ar = bw / bh
                    bbox_aspect_ratios.append(round(ar, 4))
                    if ar > 6.0 or ar < 0.16:
                        extreme_aspect_boxes += 1

                # COCO scale classification based on pixel area
                px_area = (bw * img_w) * (bh * img_h)
                if px_area < 32 * 32:
                    coco_scales["small"] += 1
                    img_small_cnt += 1
                elif px_area <= 96 * 96:
                    coco_scales["medium"] += 1
                else:
                    coco_scales["large"] += 1

                # Edge-truncated bounding box check
                if (cx - bw / 2.0) <= 0.01 or (cy - bh / 2.0) <= 0.01 or (cx + bw / 2.0) >= 0.99 or (cy + bh / 2.0) >= 0.99:
                    edge_truncated_boxes += 1
                    img_edge_cnt += 1

                gx = min(GRID_SIZE - 1, max(0, int(cx * GRID_SIZE)))
                gy = min(GRID_SIZE - 1, max(0, int(cy * GRID_SIZE)))
                center_grid[gy][gx] += 1
                parsed_boxes.append(parsed)

            objects_per_image.append(len(parsed_boxes))
            fg_ratios.append(min(1.0, img_fg_area))
            if not parsed_boxes:
                background_images[split] += 1

            img_iou_hits = 0
            for idx_a in range(len(parsed_boxes)):
                for idx_b in range(idx_a + 1, len(parsed_boxes)):
                    if _box_iou(parsed_boxes[idx_a][1:], parsed_boxes[idx_b][1:]) >= 0.85:
                        high_iou_pairs += 1
                        img_iou_hits += 1
                        if parsed_boxes[idx_a][0] != parsed_boxes[idx_b][0]:
                            inconsistent_class_pairs += 1
            hard_score = img_small_cnt * 2 + img_edge_cnt + img_iou_hits * 3 + (1 if len(parsed_boxes) >= 10 else 0)
            if hard_score > 0:
                hard_samples.append({"name": img_path.name, "split": split, "score": hard_score, "boxes": len(parsed_boxes)})

            sorted_cls = sorted(img_classes)
            for idx_a, ca in enumerate(sorted_cls):
                for cb in sorted_cls[idx_a:]:
                    cooccurrence[(ca, cb)] += 1

    total_class_counts: Dict[str, int] = defaultdict(int)
    for split in SPLITS:
        for cls_name, cnt in class_by_split[split].items():
            total_class_counts[cls_name] += cnt

    total_images = sum(split_image_counts.values())
    split_percentages = {
        s: round(100.0 * split_image_counts[s] / total_images, 2) if total_images else 0.0
        for s in SPLITS
    }

    dvc_files = list(layout["root_dir"].glob("*.dvc")) + list(layout["root_dir"].glob("dvc.lock"))
    mean_fg_ratio = round(100.0 * sum(fg_ratios) / len(fg_ratios), 2) if fg_ratios else 0.0
    return {
        "dataset_name": layout["dataset_name"],
        "root_dir": str(layout["root_dir"]),
        "task_type": task_type,
        "dvc_tracked": len(dvc_files) > 0,
        "dvc_files": [p.name for p in dvc_files[:5]],
        "class_names": [class_names[k] for k in sorted(class_names)] if class_names else sorted(total_class_counts),
        "images_by_split": images_by_split,
        "split_image_counts": split_image_counts,
        "split_percentages": split_percentages,
        "split_bytes": split_bytes,
        "total_images": total_images,
        "total_bytes": sum(split_bytes.values()),
        "class_by_split": {s: dict(class_by_split[s]) for s in SPLITS},
        "total_class_counts": dict(total_class_counts),
        "balance": compute_class_balance(dict(total_class_counts)),
        "widths": widths,
        "heights": heights,
        "aspect_ratios": aspect_ratios,
        "geometry": {
            "total_annotations": sum(total_class_counts.values()) if task_type != "classify" else 0,
            "bbox_areas": bbox_areas,
            "bbox_aspect_ratios": bbox_aspect_ratios,
            "center_grid": center_grid,
            "background_images": background_images,
            "invalid_boxes": invalid_boxes,
            "invalid_polygons": invalid_polygons,
            "invalid_keypoints": invalid_keypoints,
            "high_iou_pairs": high_iou_pairs,
            "inconsistent_class_pairs": inconsistent_class_pairs,
            "edge_truncated_boxes": edge_truncated_boxes,
            "extreme_aspect_boxes": extreme_aspect_boxes,
            "mean_foreground_pct": mean_fg_ratio,
            "coco_scales": coco_scales,
            "objects_per_image": objects_per_image,
            "hardest_samples": sorted(hard_samples, key=lambda s: -s["score"])[:5],
            "top_cooccurrence": [
                {"pair": f"{a} + {b}", "count": cnt}
                for (a, b), cnt in cooccurrence.most_common(10)
                if a != b
            ],
        },
    }
