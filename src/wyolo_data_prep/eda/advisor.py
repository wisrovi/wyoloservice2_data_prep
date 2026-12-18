"""Pre-train remediation checklist and suggested YOLO config_eda.yaml generator."""

from pathlib import Path
from typing import Any, Dict, List, Tuple
import yaml


def build_remediation_checklist(
    metrics: Dict[str, Any],
    quality: Dict[str, Any],
    visual: Dict[str, Any],
) -> List[Dict[str, str]]:
    """Generate the Top-5 prioritized pre-train remediation actions."""
    actions: List[Dict[str, str]] = []
    if quality.get("cross_split_leak_count", 0) > 0 or quality.get("near_duplicate_leak_count", 0) > 0:
        actions.append({
            "priority": "P0 (Critico)",
            "action": "Eliminar fugas entre train y val/test",
            "rationale": f"{quality.get('cross_split_leak_count', 0)} exactas (SHA-1) y {quality.get('near_duplicate_leak_count', 0)} casi-duplicadas (pHash).",
        })
    if quality.get("corrupt_count", 0) > 0:
        actions.append({
            "priority": "P0 (Critico)",
            "action": "Purgar o re-codificar imagenes corruptas",
            "rationale": f"{quality['corrupt_count']} archivos ilegibles abortaran el DataLoader.",
        })
    geom = metrics.get("geometry", {})
    coco = geom.get("coco_scales", {})
    total_ann = max(1, int(geom.get("total_annotations", 0)))
    small_pct = 100.0 * int(coco.get("small", 0)) / total_ann if total_ann else 0.0
    if small_pct >= 25.0:
        actions.append({
            "priority": "P1 (Alto)",
            "action": "Incrementar imgsz a 1280 o aplicar tiling",
            "rationale": f"{small_pct:.1f}% de las anotaciones son Small (<32x32 px).",
        })
    if geom.get("edge_truncated_boxes", 0) > 0:
        actions.append({
            "priority": "P2 (Medio)",
            "action": "Reducir mosaic / crop agresivo",
            "rationale": f"{geom['edge_truncated_boxes']} cajas tocan el borde de la imagen.",
        })
    ratio = metrics.get("balance", {}).get("imbalance_ratio")
    if ratio is not None and ratio > 5.0:
        actions.append({
            "priority": "P2 (Medio)",
            "action": "Activar copy_paste / oversampling de clases minoritarias",
            "rationale": f"Ratio de desbalanceo={ratio}:1.",
        })
    shift = visual.get("domain_shift", {})
    if shift.get("status") in {"MODERATE", "HIGH"}:
        actions.append({
            "priority": "P2 (Medio)",
            "action": "Revisar domain shift entre train y val",
            "rationale": f"Distancia visual train-val={shift.get('score')} ({shift.get('status')}).",
        })
    if not actions:
        actions.append({
            "priority": "OK",
            "action": "Dataset listo para entrenamiento directo",
            "rationale": "Todas las compuertas de integridad, fugas y balanceo son optimas.",
        })
    return actions[:5]


def export_suggested_train_yaml(
    metrics: Dict[str, Any],
    quality: Dict[str, Any],
    out_path: Path,
) -> Tuple[str, List[Dict[str, str]]]:
    """Generate eda_suggested_config.yaml and parameter rationale rows."""
    geom = metrics.get("geometry", {})
    coco = geom.get("coco_scales", {})
    total_ann = max(1, int(geom.get("total_annotations", 0)))
    small_pct = 100.0 * int(coco.get("small", 0)) / total_ann if total_ann else 0.0
    ratio = metrics.get("balance", {}).get("imbalance_ratio") or 1.0
    truncated = int(geom.get("edge_truncated_boxes", 0))

    imgsz = 1280 if small_pct >= 25.0 else 640
    mosaic = 0.5 if truncated > 0 else 1.0
    copy_paste = 0.3 if ratio > 5.0 and metrics.get("task_type") == "segment" else 0.0
    mixup = 0.15 if ratio > 5.0 else 0.0
    batch = 8 if imgsz >= 1280 else 16

    cfg = {
        "task": metrics.get("task_type", "detect"),
        "imgsz": imgsz,
        "batch": batch,
        "mosaic": mosaic,
        "mixup": mixup,
        "copy_paste": copy_paste,
        "close_mosaic": 10,
        "auto_augment": "randaugment" if metrics.get("task_type") == "classify" else None,
    }
    clean_cfg = {k: v for k, v in cfg.items() if v is not None}
    out_path.write_text(yaml.safe_dump(clean_cfg, sort_keys=False), encoding="utf-8")

    rows = [
        {"param": "imgsz", "value": str(imgsz), "why": f"Small objects={small_pct:.1f}%"},
        {"param": "batch", "value": str(batch), "why": f"Ajustado a VRAM para imgsz={imgsz}"},
        {"param": "mosaic", "value": str(mosaic), "why": f"Cajas en borde={truncated}"},
        {"param": "mixup", "value": str(mixup), "why": f"Ratio de desbalanceo={ratio}:1"},
    ]
    return str(out_path), rows


def estimate_compute_profile(metrics: Dict[str, Any], imgsz: int = 640, batch: int = 16) -> Dict[str, Any]:
    """Estimate VRAM usage (GB) and per-epoch training time across standard GPUs."""
    train_imgs = max(1, int(metrics.get("split_image_counts", {}).get("train", 0)))
    scale = (imgsz / 640.0) ** 2
    vram_gb = round(2.2 + 0.22 * batch * scale, 2)
    sec_t4 = round(train_imgs * 0.035 * scale, 1)
    sec_3090 = round(train_imgs * 0.012 * scale, 1)
    sec_a100 = round(train_imgs * 0.007 * scale, 1)
    return {
        "imgsz": imgsz,
        "batch": batch,
        "estimated_vram_gb": vram_gb,
        "epoch_sec_t4": sec_t4,
        "epoch_sec_rtx3090": sec_3090,
        "epoch_sec_a100": sec_a100,
    }


def export_clean_dataset_script(quality: Dict[str, Any], out_path: Path) -> str:
    """Write a safe dry-run-by-default Python script to purge corrupt files."""
    corrupts = quality.get("corrupt_samples", [])
    script = (
        '"""Auto-generated dataset cleanup script (dry-run by default; pass --apply to delete)."""\n'
        "import argparse\nfrom pathlib import Path\n\n"
        f"CORRUPT_FILES = {corrupts!r}\n\n"
        "def main() -> None:\n"
        "    parser = argparse.ArgumentParser()\n"
        "    parser.add_argument('--apply', action='store_true', help='Delete listed corrupt files')\n"
        "    args = parser.parse_args()\n"
        "    for raw in CORRUPT_FILES:\n"
        "        p = Path(raw)\n"
        "        if args.apply and p.is_file():\n"
        "            p.unlink()\n"
        "            print(f'Deleted: {p}')\n"
        "        else:\n"
        "            print(f'[DRY-RUN] Would delete: {p}')\n\n"
        "if __name__ == '__main__':\n"
        "    main()\n"
    )
    out_path.write_text(script, encoding="utf-8")
    return str(out_path)
