"""Deterministic image augmentation utilities preserving YOLO annotations."""

from pathlib import Path
import shutil
from typing import List
from PIL import Image, ImageEnhance, ImageOps

SUPPORTED_IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
    ".tif",
    ".tiff",
}


def _flip_yolo_annotation_line(line: str) -> str:
    """Mirror normalized X coordinates horizontally for a single YOLO label line.

    Supports standard 5-column bounding boxes (`cls xc yc w h`) as well as
    polygon segmentation or OBB coordinate pairs (`cls x1 y1 x2 y2 ...`).

    Args:
        line (str): Raw whitespace-delimited YOLO annotation line.

    Returns:
        str: Transformed YOLO annotation line with mirrored horizontal coordinates.
    """
    stripped = line.strip()
    if not stripped:
        return ""
    tokens = stripped.split()
    if len(tokens) < 5:
        return stripped

    cls_id = tokens[0]
    coords = [float(v) for v in tokens[1:]]

    if len(coords) == 4:
        xc, yc, width, height = coords
        flipped_xc = max(0.0, min(1.0, 1.0 - xc))
        return f"{cls_id} {flipped_xc:.6f} {yc:.6f} {width:.6f} {height:.6f}"

    if len(coords) % 2 == 0:
        mirrored: List[str] = [cls_id]
        for idx in range(0, len(coords), 2):
            fx = max(0.0, min(1.0, 1.0 - coords[idx]))
            fy = coords[idx + 1]
            mirrored.append(f"{fx:.6f}")
            mirrored.append(f"{fy:.6f}")
        return " ".join(mirrored)

    # Pose format (cls xc yc w h kp1_x kp1_y kp1_v ...): mirror xc and each keypoint x
    xc, yc, width, height = coords[:4]
    mirrored_pose: List[str] = [
        cls_id,
        f"{max(0.0, min(1.0, 1.0 - xc)):.6f}",
        f"{yc:.6f}",
        f"{width:.6f}",
        f"{height:.6f}",
    ]
    kp = coords[4:]
    step_size = 3 if len(kp) % 3 == 0 else 2
    for idx in range(0, len(kp), step_size):
        kx = kp[idx]
        ky = kp[idx + 1]
        if step_size == 3:
            kv = kp[idx + 2]
            new_kx = max(0.0, min(1.0, 1.0 - kx)) if kv > 0 else 0.0
            mirrored_pose.extend([f"{new_kx:.6f}", f"{ky:.6f}", f"{kv:.0f}"])
        else:
            mirrored_pose.extend([f"{max(0.0, min(1.0, 1.0 - kx)):.6f}", f"{ky:.6f}"])
    return " ".join(mirrored_pose)


def _locate_label_file(img_path: Path) -> Path | None:
    """Locate an accompanying YOLO `.txt` annotation file for an image if present.

    Checks both adjacent `<stem>.txt` and sibling `labels/<split>/<stem>.txt` layouts.

    Args:
        img_path (Path): Source image file path.

    Returns:
        Path | None: Existing label file path or None if unannotated.
    """
    adjacent = img_path.with_suffix(".txt")
    if adjacent.is_file():
        return adjacent

    parts = list(img_path.parts)
    if "images" in parts:
        idx = len(parts) - 1 - parts[::-1].index("images")
        parts[idx] = "labels"
        candidate = Path(*parts).with_suffix(".txt")
        if candidate.is_file():
            return candidate
    return None


def augment_dataset(image_dir: str, output_dir: str) -> List[str]:
    """Generate deterministic horizontal-flip and brightness-adjusted image augmentations.

    Preserves companion YOLO `.txt` label files (mirroring normalized X coordinates
    for horizontal flips and copying verbatim for photometric brightness transforms).

    Args:
        image_dir (str): Source directory containing input images (and optional `.txt` labels).
        output_dir (str): Target directory where augmented images and labels are written.

    Returns:
        List[str]: Sorted list of generated augmented image file paths.
    """
    src_path = Path(image_dir)
    dst_path = Path(output_dir)
    dst_path.mkdir(parents=True, exist_ok=True)

    if not src_path.exists() or not src_path.is_dir():
        return []

    generated_files: List[str] = []
    image_files = sorted(
        p
        for p in src_path.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    )

    for img_path in image_files:
        stem = img_path.stem
        suffix = img_path.suffix
        flip_img_out = dst_path / f"aug_flip_{stem}{suffix}"
        bright_img_out = dst_path / f"aug_bright_{stem}{suffix}"

        with Image.open(img_path) as img:
            rgb_or_mode = img.convert("RGB") if img.mode not in ("RGB", "RGBA", "L") else img.copy()
            flipped = ImageOps.mirror(rgb_or_mode)
            flipped.save(flip_img_out)

            brightened = ImageEnhance.Brightness(rgb_or_mode).enhance(1.15)
            brightened.save(bright_img_out)

        generated_files.extend([str(flip_img_out), str(bright_img_out)])

        label_src = _locate_label_file(img_path)
        if label_src is not None:
            raw_lines = label_src.read_text(encoding="utf-8").splitlines()
            flipped_lines = [_flip_yolo_annotation_line(line) for line in raw_lines if line.strip()]
            (dst_path / f"aug_flip_{stem}.txt").write_text(
                "\n".join(flipped_lines) + ("\n" if flipped_lines else ""),
                encoding="utf-8",
            )
            shutil.copyfile(label_src, dst_path / f"aug_bright_{stem}.txt")

    return sorted(generated_files)
