"""Corporate Matplotlib chart renderers for NeuralForge AI EDA reports."""

from pathlib import Path
from typing import Any, Dict, List
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageOps

from wyolo_data_prep.eda.metrics import label_path_for_image, parse_yolo_line

NAVY = "#0F172A"
BLUE = "#3B82F6"
TEAL = "#0A847D"
AMBER = "#D97706"
CRIMSON = "#DC2626"
SLATE = "#334155"

SPLIT_COLORS = {"train": BLUE, "val": TEAL, "test": AMBER}


def _save_fig(fig: plt.Figure, out_path: Path) -> str:
    """Save figure cleanly at 160 DPI and close resources."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=160, facecolor="white")
    plt.close(fig)
    return str(out_path)


def render_class_distribution_chart(metrics: Dict[str, Any], out_path: Path) -> str:
    """Render stacked horizontal bar chart of class counts across splits."""
    class_names: List[str] = metrics.get("class_names", [])[:20]
    if not class_names:
        return ""
    class_by_split = metrics.get("class_by_split", {})
    y = np.arange(len(class_names))
    fig, ax = plt.subplots(figsize=(8.2, max(3.4, 0.36 * len(class_names) + 1.2)))
    left = np.zeros(len(class_names))

    for split in ("train", "val", "test"):
        vals = np.array([class_by_split.get(split, {}).get(c, 0) for c in class_names], dtype=float)
        if vals.sum() > 0:
            ax.barh(y, vals, left=left, label=split.upper(), color=SPLIT_COLORS[split], height=0.62)
            left += vals

    ax.set_yticks(y)
    ax.set_yticklabels(class_names, fontsize=9, color=NAVY)
    ax.invert_yaxis()
    ax.set_xlabel("Instancias / Imagenes", fontsize=9.5, color=SLATE)
    ax.set_title("Distribucion de Clases por Particion", fontsize=11.5, fontweight="bold", color=NAVY)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(frameon=False, loc="lower right")
    return _save_fig(fig, out_path)


def render_quality_leakage_chart(quality: Dict[str, Any], out_path: Path) -> str:
    """Render bar chart summarizing image integrity and exact + perceptual leakage counts."""
    labels = ["Corruptas", "<64px", "Duplicados", "Fugas SHA-1", "Fugas pHash"]
    values = [
        int(quality.get("corrupt_count", 0)),
        int(quality.get("small_count", 0)),
        int(quality.get("duplicate_count", 0)),
        int(quality.get("cross_split_leak_count", 0)),
        int(quality.get("near_duplicate_leak_count", 0)),
    ]
    colors = [CRIMSON if v > 0 else TEAL for v in values]
    fig, ax = plt.subplots(figsize=(7.6, 3.3))
    bars = ax.bar(labels, values, color=colors, width=0.52)
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(0.05, max(values) * 0.03),
            str(val), ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=NAVY,
        )
    ax.set_ylabel("Cantidad", fontsize=9.5, color=SLATE)
    ax.set_title("Auditoria de Integridad y Fugas (SHA-1 + pHash)", fontsize=11.5, fontweight="bold", color=NAVY)
    ax.set_ylim(0, max(1, max(values) * 1.22))
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return _save_fig(fig, out_path)


def render_spatial_heatmap_chart(metrics: Dict[str, Any], out_path: Path) -> str:
    """Render 8x8 spatial heatmap of normalized bounding box centers."""
    geom = metrics.get("geometry", {})
    if int(geom.get("total_annotations", 0)) == 0:
        return ""
    grid = np.asarray(geom.get("center_grid", []), dtype=float)
    if grid.size == 0 or grid.sum() == 0:
        return ""
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    im = ax.imshow(grid, cmap="YlGnBu", aspect="equal")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Anotaciones")
    ax.set_title("Mapa Espacial 8x8 de Centros de Etiquetas", fontsize=11.5, fontweight="bold", color=NAVY)
    ax.set_xlabel("Cuadrante Horizontal (X)", fontsize=9, color=SLATE)
    ax.set_ylabel("Cuadrante Vertical (Y)", fontsize=9, color=SLATE)
    return _save_fig(fig, out_path)


def render_density_coco_chart(metrics: Dict[str, Any], out_path: Path) -> str:
    """Render 2-panel chart: Objects-per-Image Density Histogram and COCO Object Scale Breakdown."""
    geom = metrics.get("geometry", {})
    objs = geom.get("objects_per_image", [])
    scales = geom.get("coco_scales", {})
    if not objs and not sum(scales.values()):
        return ""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.5))
    if objs:
        max_o = max(objs)
        bins = range(0, min(max_o + 2, 22))
        ax1.hist(objs, bins=bins, color=BLUE, edgecolor="white", align="left")
        ax1.set_title("Densidad de Objetos por Imagen", fontsize=10.5, fontweight="bold", color=NAVY)
        ax1.set_xlabel("Objetos / Imagen", fontsize=9, color=SLATE)
        ax1.set_ylabel("Imagenes", fontsize=9, color=SLATE)
        ax1.grid(axis="y", linestyle="--", alpha=0.3)
    s_labels = ["Small (<32^2)", "Medium (32-96^2)", "Large (>96^2)"]
    s_vals = [int(scales.get("small", 0)), int(scales.get("medium", 0)), int(scales.get("large", 0))]
    bars = ax2.bar(s_labels, s_vals, color=[AMBER, BLUE, TEAL], width=0.52)
    for bar, val in zip(bars, s_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 0.1, str(val), ha="center", va="bottom", fontsize=9, fontweight="bold", color=NAVY)
    ax2.set_title("Escala de Objetos (Criterio COCO)", fontsize=10.5, fontweight="bold", color=NAVY)
    ax2.set_ylim(0, max(1, max(s_vals) * 1.22))
    ax2.grid(axis="y", linestyle="--", alpha=0.3)
    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    return _save_fig(fig, out_path)


def render_visual_scatter_chart(visual: Dict[str, Any], metrics: Dict[str, Any], out_path: Path) -> str:
    """Render 2-panel scatter: Resolution (W vs H) and Luminance vs Sharpness."""
    records = visual.get("records", [])
    widths, heights = metrics.get("widths", []), metrics.get("heights", [])
    if not records and not widths:
        return ""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.8))
    if widths and heights:
        ax1.scatter(widths[:600], heights[:600], alpha=0.55, s=18, color=BLUE, edgecolors="none")
        ax1.set_title("Distribucion de Resolucion (px)", fontsize=10.5, fontweight="bold", color=NAVY)
        ax1.set_xlabel("Ancho (px)", fontsize=9, color=SLATE)
        ax1.set_ylabel("Alto (px)", fontsize=9, color=SLATE)
        ax1.grid(True, linestyle="--", alpha=0.3)
    else:
        ax1.set_visible(False)

    if records:
        for split in ("train", "val", "test"):
            pts = [r for r in records if r["split"] == split]
            if pts:
                ax2.scatter([p["luminance"] for p in pts], [p["sharpness"] for p in pts], alpha=0.72, s=24, color=SPLIT_COLORS[split], label=split.upper())
        ax2.set_title("Luminancia vs. Nitidez (Laplaciano)", fontsize=10.5, fontweight="bold", color=NAVY)
        ax2.set_xlabel("Luminancia (0-255)", fontsize=9, color=SLATE)
        ax2.set_ylabel("Nitidez (Varianza Laplaciano)", fontsize=9, color=SLATE)
        ax2.grid(True, linestyle="--", alpha=0.3)
        if ax2.get_legend_handles_labels()[0]:
            ax2.legend(frameon=False, fontsize=8)
    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    return _save_fig(fig, out_path)


def render_projection_chart(visual: Dict[str, Any], out_path: Path) -> str:
    """Render 2-panel PCA and t-SNE visual projection colored by dataset split."""
    pca_pts, tsne_pts = visual.get("pca", []), visual.get("tsne", [])
    if len(pca_pts) < 3:
        return ""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.8))
    for ax, pts, title in ((ax1, pca_pts, "Proyeccion PCA (2D)"), (ax2, tsne_pts, "Proyeccion t-SNE (2D)")):
        for split in ("train", "val", "test"):
            sub = [p for p in pts if p["split"] == split]
            if sub:
                ax.scatter([p["x"] for p in sub], [p["y"] for p in sub], alpha=0.75, s=26, color=SPLIT_COLORS[split], label=split.upper())
        ax.set_title(title, fontsize=10.5, fontweight="bold", color=NAVY)
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(frameon=False, fontsize=8)
    return _save_fig(fig, out_path)


def _draw_gt_overlay(im: Image.Image, img_path: Path, task_type: str) -> Image.Image:
    """Draw normalized YOLO bounding boxes on a resized thumbnail for visual verification."""
    thumb = im.convert("RGB").resize((192, 192))
    if task_type == "classify":
        return thumb
    lbl_path = label_path_for_image(img_path)
    if lbl_path is None:
        return thumb
    draw = ImageDraw.Draw(thumb)
    try:
        for raw_line in lbl_path.read_text(encoding="utf-8").splitlines():
            parsed = parse_yolo_line(raw_line, task_type)
            if not parsed:
                continue
            _, cx, cy, bw, bh = parsed
            x1, y1 = int((cx - bw / 2.0) * 192), int((cy - bh / 2.0) * 192)
            x2, y2 = int((cx + bw / 2.0) * 192), int((cy + bh / 2.0) * 192)
            draw.rectangle([x1, y1, x2, y2], outline=(59, 130, 246), width=2)
    except OSError:
        pass
    return thumb


def render_mosaic_chart(visual: Dict[str, Any], out_path: Path, task_type: str = "detect") -> str:
    """Render a 5x3 representative image mosaic with Ground Truth bounding boxes."""
    paths: List[str] = visual.get("mosaic_paths", [])[:15]
    if not paths:
        return ""
    cols = 5
    rows = max(1, (len(paths) + cols - 1) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(9.0, 1.85 * rows))
    axes_arr = np.atleast_2d(axes)
    for idx in range(rows * cols):
        ax = axes_arr[idx // cols, idx % cols]
        ax.axis("off")
        if idx < len(paths):
            try:
                p = Path(paths[idx])
                with Image.open(p) as im:
                    ax.imshow(_draw_gt_overlay(im, p, task_type))
                    ax.set_title(p.name[:16], fontsize=7, color=SLATE)
            except OSError:
                pass
    fig.suptitle("Mosaico Representativo con Ground Truth", fontsize=11.5, fontweight="bold", color=NAVY)
    return _save_fig(fig, out_path)


def render_extremes_chart(visual: Dict[str, Any], out_path: Path) -> str:
    """Render side-by-side comparison of 3 blurriest vs 3 sharpest images."""
    blur = visual.get("blurriest", [])[:3]
    sharp = visual.get("sharpest", [])[:3]
    if not blur and not sharp:
        return ""
    fig, axes = plt.subplots(2, 3, figsize=(8.4, 4.4))
    for r_idx, (items, prefix, col) in enumerate(((blur, "Baja Nitidez", CRIMSON), (sharp, "Alta Nitidez", TEAL))):
        for c_idx in range(3):
            ax = axes[r_idx, c_idx]
            ax.axis("off")
            if c_idx < len(items):
                try:
                    with Image.open(items[c_idx]["path"]) as im:
                        ax.imshow(im.convert("RGB").resize((180, 140)))
                        ax.set_title(f"{prefix}: {items[c_idx]['sharpness']:.1f}", fontsize=8, color=col, fontweight="bold")
                except OSError:
                    pass
    fig.suptitle("Extremos de Nitidez (Varianza Laplaciano)", fontsize=11.5, fontweight="bold", color=NAVY)
    return _save_fig(fig, out_path)


def render_augmentation_preview_chart(visual: Dict[str, Any], out_path: Path) -> str:
    """Render a 2x4 before/after augmentation preview (Original vs Flip + Brightness)."""
    paths: List[str] = visual.get("mosaic_paths", [])[:4]
    if not paths:
        return ""
    fig, axes = plt.subplots(2, len(paths), figsize=(2.3 * len(paths), 4.2))
    axes_arr = np.atleast_2d(axes)
    if axes_arr.shape[0] == 1:
        axes_arr = axes_arr.T
    for idx, p in enumerate(paths):
        for r in (0, 1):
            axes_arr[r, idx].axis("off")
        try:
            with Image.open(p) as im:
                orig = im.convert("RGB").resize((180, 140))
                aug = ImageEnhance.Brightness(ImageOps.mirror(orig)).enhance(1.18)
                axes_arr[0, idx].imshow(orig)
                axes_arr[0, idx].set_title(f"Original: {Path(p).name[:12]}", fontsize=7.5, color=SLATE)
                axes_arr[1, idx].imshow(aug)
                axes_arr[1, idx].set_title("Aug: Flip + Brillo", fontsize=7.5, color=TEAL)
        except OSError:
            pass
    fig.suptitle("Vista Previa de Aumentacion Sugerida", fontsize=11.5, fontweight="bold", color=NAVY)
    return _save_fig(fig, out_path)
