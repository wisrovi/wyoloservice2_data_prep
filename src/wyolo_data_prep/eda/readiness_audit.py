"""Executive readiness scorecard and deterministic quality gates for datasets."""

from typing import Any, Dict, List


def evaluate_dataset_readiness(
    metrics: Dict[str, Any],
    quality: Dict[str, Any],
) -> Dict[str, Any]:
    """Evaluate 5 readiness gates and produce an executive verdict.

    Args:
        metrics: Dataset split/class/geometry metrics from collect_dataset_metrics.
        quality: Image integrity and leakage audit from audit_quality_and_leakage.

    Returns:
        Scorecard dictionary with verdict, status tone, and gate rows.
    """
    gates: List[Dict[str, str]] = []
    splits = metrics.get("split_image_counts", {})
    val_count = int(splits.get("val", 0))
    total_images = int(metrics.get("total_images", 0))

    # Gate 1: Integrity
    corrupt = int(quality.get("corrupt_count", 0))
    small = int(quality.get("small_count", 0))
    if corrupt > 0:
        gates.append({
            "gate": "Integridad de Imagen",
            "status": "CRITICAL",
            "metric": f"{corrupt} corruptas / {small} <64px",
            "detail": "Existen archivos ilegibles que pueden abortar el DataLoader.",
        })
    elif small > 0:
        gates.append({
            "gate": "Integridad de Imagen",
            "status": "ATTENTION",
            "metric": f"0 corruptas / {small} <64px",
            "detail": "Imagenes de baja resolucion detectadas; verificar imgsz.",
        })
    else:
        gates.append({
            "gate": "Integridad de Imagen",
            "status": "OPTIMAL",
            "metric": f"{total_images} imagenes validas",
            "detail": "Cero archivos corruptos o por debajo de 64px.",
        })

    # Gate 2: Cross-split leakage (SHA-1 + perceptual dHash)
    leaks = int(quality.get("cross_split_leak_count", 0))
    near_leaks = int(quality.get("near_duplicate_leak_count", 0))
    dups = int(quality.get("duplicate_count", 0))
    if leaks > 0 or near_leaks > 0:
        gates.append({
            "gate": "Aislamiento de Particiones",
            "status": "CRITICAL",
            "metric": f"{leaks} SHA-1 / {near_leaks} pHash",
            "detail": "Imagenes identicas o casi-duplicadas entre train y val/test invalidan la metrica.",
        })
    elif dups > 0:
        gates.append({
            "gate": "Aislamiento de Particiones",
            "status": "ATTENTION",
            "metric": f"{dups} duplicados intra-split",
            "detail": "Duplicados dentro de la misma particion; considerar deduplicacion.",
        })
    else:
        gates.append({
            "gate": "Aislamiento de Particiones",
            "status": "OPTIMAL",
            "metric": "0 fugas / 0 duplicados",
            "detail": "Particiones aisladas por hash SHA-1 sin solapamiento.",
        })

    # Gate 3: Evaluation Coverage
    class_by_split = metrics.get("class_by_split", {})
    all_classes = set(metrics.get("total_class_counts", {}).keys())
    val_classes = {c for c, v in class_by_split.get("val", {}).items() if v > 0}
    missing_val = sorted(all_classes - val_classes)
    if val_count == 0:
        gates.append({
            "gate": "Cobertura de Validacion",
            "status": "CRITICAL",
            "metric": "0 imagenes en val",
            "detail": "Sin particion de validacion no es posible medir generalizacion.",
        })
    elif missing_val:
        gates.append({
            "gate": "Cobertura de Validacion",
            "status": "ATTENTION",
            "metric": f"{len(missing_val)} clases ausentes en val",
            "detail": f"Clases sin soporte en val: {', '.join(missing_val[:4])}.",
        })
    else:
        gates.append({
            "gate": "Cobertura de Validacion",
            "status": "OPTIMAL",
            "metric": f"{len(all_classes)}/{len(all_classes)} clases cubiertas",
            "detail": f"Todas las clases cuentan con soporte en train y val ({val_count} imgs).",
        })

    # Gate 4: Class Balance
    balance = metrics.get("balance", {})
    ratio = balance.get("imbalance_ratio")
    entropy = float(balance.get("entropy_pct", 0.0))
    if ratio is not None and ratio > 10.0:
        gates.append({
            "gate": "Equilibrio de Clases",
            "status": "ATTENTION",
            "metric": f"Ratio {ratio}:1 | Entropia {entropy:.1f}%",
            "detail": "Desbalanceo elevado; se recomienda oversampling o focal/class weights.",
        })
    else:
        ratio_txt = f"{ratio}:1" if ratio is not None else "N/A"
        gates.append({
            "gate": "Equilibrio de Clases",
            "status": "OPTIMAL",
            "metric": f"Ratio {ratio_txt} | Entropia {entropy:.1f}%",
            "detail": "Distribucion de clases equilibrada para entrenamiento estable.",
        })

    # Gate 5: Label Geometry
    geom = metrics.get("geometry", {})
    invalid_boxes = int(geom.get("invalid_boxes", 0))
    high_iou = int(geom.get("high_iou_pairs", 0))
    if invalid_boxes > 0:
        gates.append({
            "gate": "Geometria de Etiquetas",
            "status": "ATTENTION",
            "metric": f"{invalid_boxes} cajas invalidas / {high_iou} IoU>=0.85",
            "detail": "Se detectaron coordenadas fuera de rango [0,1] o cajas degeneradas.",
        })
    else:
        gates.append({
            "gate": "Geometria de Etiquetas",
            "status": "OPTIMAL",
            "metric": f"0 invalidas | {high_iou} IoU>=0.85",
            "detail": "Anotaciones normalizadas dentro de limites validos.",
        })

    statuses = [g["status"] for g in gates]
    if "CRITICAL" in statuses:
        verdict = "NO APTO / CRÍTICO"
        tone = "CRITICAL"
    elif "ATTENTION" in statuses:
        verdict = "APTO CON OBSERVACIONES"
        tone = "ATTENTION"
    else:
        verdict = "APTO PARA ENTRENAMIENTO"
        tone = "OPTIMAL"

    return {"verdict": verdict, "tone": tone, "gates": gates}
