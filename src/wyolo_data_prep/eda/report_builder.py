"""Corporate EDA report orchestrator producing eda.docx, eda.pdf, eda.html, eda.json, and eda_suggested_config.yaml."""

import base64
from datetime import datetime
from html import escape
import json
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional

from wyolo_data_prep.eda.advisor import (
    build_remediation_checklist,
    estimate_compute_profile,
    export_clean_dataset_script,
    export_suggested_train_yaml,
)
from wyolo_data_prep.eda.charts import (
    render_augmentation_preview_chart,
    render_class_distribution_chart,
    render_density_coco_chart,
    render_extremes_chart,
    render_mosaic_chart,
    render_projection_chart,
    render_quality_leakage_chart,
    render_spatial_heatmap_chart,
    render_visual_scatter_chart,
)
from wyolo_data_prep.eda.docx_helpers import (
    add_cover_page,
    add_figure_block,
    add_insight_box,
    add_kpi_cards,
    add_section_heading,
    add_styled_table,
    apply_header_footer,
    convert_docx_to_pdf,
    create_corporate_document,
    extract_pdf_pages_text,
    insert_index_tables,
    populate_index_page_numbers,
)
from wyolo_data_prep.eda.i18n import get_eda_strings
from wyolo_data_prep.eda.latex_exporter import export_eda_latex_appendix
from wyolo_data_prep.eda.llm_explainer import describe_chart_with_vlm, summarize_eda_with_llm
from wyolo_data_prep.eda.metrics import collect_dataset_metrics, discover_dataset_layout
from wyolo_data_prep.eda.models import EdaConfig
from wyolo_data_prep.eda.qr_helper import generate_qr_png
from wyolo_data_prep.eda.quality_leakage import audit_quality_and_leakage
from wyolo_data_prep.eda.readiness_audit import evaluate_dataset_readiness
from wyolo_data_prep.eda.visual_descriptors import analyze_visual_descriptors

VERSION = "0.6.0"


def _human_bytes(num_bytes: int) -> str:
    """Format byte count into human-readable MB/GB string."""
    if num_bytes >= 1024**3:
        return f"{num_bytes / (1024**3):.2f} GB"
    return f"{num_bytes / (1024**2):.2f} MB"


def _img_to_data_uri(img_path: str) -> str:
    """Convert PNG image to inline HTML base64 data URI."""
    if not img_path or not Path(img_path).is_file():
        return ""
    b64 = base64.b64encode(Path(img_path).read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _load_previous_delta(
    report_dir: Path,
    previous_eda_path: Optional[str],
    metrics: Dict[str, Any],
    quality: Dict[str, Any],
) -> List[List[str]]:
    """Compare current EDA metrics against a prior eda.json if available."""
    cand = Path(previous_eda_path) if previous_eda_path else (report_dir / "eda.json")
    if not cand.is_file():
        return []
    try:
        prev = json.loads(cand.read_text(encoding="utf-8"))
    except Exception:
        return []
    prev_imgs = int(prev.get("total_images", 0))
    prev_leaks = int(prev.get("data_quality", {}).get("cross_split_leak_count", 0))
    prev_corr = int(prev.get("data_quality", {}).get("corrupt_count", 0))
    prev_ent = float(prev.get("balance", {}).get("entropy_pct", 0.0))
    cur_ent = float(metrics.get("balance", {}).get("entropy_pct", 0.0))
    return [
        ["Imagenes Totales", str(prev_imgs), str(metrics["total_images"]), f"{metrics['total_images'] - prev_imgs:+d}"],
        ["Fugas SHA-1", str(prev_leaks), str(quality["cross_split_leak_count"]), f"{quality['cross_split_leak_count'] - prev_leaks:+d}"],
        ["Corruptas", str(prev_corr), str(quality["corrupt_count"]), f"{quality['corrupt_count'] - prev_corr:+d}"],
        ["Entropia Clases (%)", f"{prev_ent:.1f}%", f"{cur_ent:.1f}%", f"{cur_ent - prev_ent:+.1f}%"],
    ]


def _build_html_report(
    out_html: Path,
    summary: Dict[str, Any],
    exec_text: str,
    chart_blocks: List[Dict[str, str]],
    pca_points: List[Dict[str, Any]],
) -> str:
    """Render a self-contained interactive corporate HTML EDA report."""
    verdict = summary["readiness"]["verdict"]
    gates_rows = "".join(
        f"<tr><td>{escape(g['gate'])}</td><td><b>{escape(g['status'])}</b></td>"
        f"<td>{escape(g['metric'])}</td><td>{escape(g['detail'])}</td></tr>"
        for g in summary["readiness"]["gates"]
    )
    charts_html = "".join(
        f"<section class='card'><h3>{escape(b['title'])}</h3>"
        f"<img src='{b['uri']}' alt='{escape(b['title'])}'/>"
        f"<p class='insight'>{escape(b['insight'])}</p></section>"
        for b in chart_blocks
        if b["uri"]
    )
    pca_json = json.dumps(pca_points[:300])
    html = (
        "<!DOCTYPE html><html lang='es'><head><meta charset='utf-8'/>"
        f"<title>EDA Corporativo - {escape(summary['dataset_name'])}</title>"
        "<style>body{font-family:Segoe UI,Calibri,sans-serif;background:#F8FAFC;color:#0F172A;"
        "max-width:1080px;margin:0 auto;padding:28px;}header{background:#0F172A;color:#fff;"
        "padding:24px;border-radius:10px;}h1{margin:0 0 6px;}table{width:100%;border-collapse:collapse;"
        "margin:16px 0;background:#fff;}th{background:#0F172A;color:#fff;padding:10px;text-align:left;}"
        "td{padding:9px;border-bottom:1px solid #E2E8F0;}.card{background:#fff;padding:18px;"
        "border-radius:10px;margin:18px 0;box-shadow:0 1px 3px rgba(0,0,0,.08);}img{max-width:100%;}"
        ".insight{background:#F1F5F9;padding:12px;border-left:4px solid #3B82F6;}"
        "input,select{padding:6px 10px;border:1px solid #CBD5E1;border-radius:6px;margin-right:8px;}</style></head><body>"
        f"<header><h1>NeuralForge AI — EDA Corporativo: {escape(summary['dataset_name'])}</h1>"
        f"<p>Tarea: {escape(summary['task_type'].upper())} | Dictamen: <b>{escape(verdict)}</b> | "
        f"SHA-256: <code>{escape(summary['data_quality'].get('dataset_fingerprint', '')[:16])}...</code></p></header>"
        f"<section class='card'><h2>Resumen Ejecutivo</h2><p>{escape(exec_text)}</p>"
        "<input id='gateFilter' placeholder='Filtrar compuerta...' oninput='filterGates()'/>"
        f"<table id='gatesTbl'><thead><tr><th>Compuerta</th><th>Estado</th><th>Metrica</th><th>Detalle</th></tr></thead>"
        f"<tbody>{gates_rows}</tbody></table></section>"
        "<section class='card'><h3>Explorador Interactivo PCA (Offline)</h3>"
        "<select id='splitSel' onchange='drawPca()'><option value='all'>Todos</option>"
        "<option value='train'>TRAIN</option><option value='val'>VAL</option><option value='test'>TEST</option></select>"
        "<canvas id='pcaCanvas' width='640' height='260' style='border:1px solid #E2E8F0;border-radius:6px;display:block;margin-top:10px;'></canvas>"
        f"</section>{charts_html}<script>"
        f"const PCA={pca_json};"
        "function filterGates(){const q=document.getElementById('gateFilter').value.toLowerCase();"
        "for(const r of document.querySelectorAll('#gatesTbl tbody tr')){r.style.display=r.innerText.toLowerCase().includes(q)?'':'none';}}"
        "function drawPca(){const c=document.getElementById('pcaCanvas');if(!c||!PCA.length)return;const ctx=c.getContext('2d');"
        "ctx.clearRect(0,0,c.width,c.height);const sp=document.getElementById('splitSel').value;"
        "const pts=sp==='all'?PCA:PCA.filter(p=>p.split===sp);if(!pts.length)return;"
        "const xs=PCA.map(p=>p.x),ys=PCA.map(p=>p.y),minX=Math.min(...xs),maxX=Math.max(...xs)+1e-6,minY=Math.min(...ys),maxY=Math.max(...ys)+1e-6;"
        "const col={train:'#3B82F6',val:'#0A847D',test:'#D97706'};"
        "for(const p of pts){const px=20+((p.x-minX)/(maxX-minX))*(c.width-40),py=c.height-20-((p.y-minY)/(maxY-minY))*(c.height-40);"
        "ctx.fillStyle=col[p.split]||'#0F172A';ctx.beginPath();ctx.arc(px,py,4,0,Math.PI*2);ctx.fill();}}"
        "drawPca();</script></body></html>"
    )
    out_html.write_text(html, encoding="utf-8")
    return str(out_html)


def run_corporate_eda(config: EdaConfig) -> Dict[str, Any]:
    """Execute full corporate EDA and generate eda.docx, eda.pdf, eda.html, eda.json, and eda_suggested_config.yaml."""
    report_dir = Path(config.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    i18n = get_eda_strings(config.language)

    layout = discover_dataset_layout(config.dataset_path, config.task_type)
    metrics = collect_dataset_metrics(layout)
    quality = audit_quality_and_leakage(metrics["images_by_split"])
    visual = analyze_visual_descriptors(
        metrics["images_by_split"],
        sample_limit=config.sample_limit,
        seed=config.seed,
        task_type=metrics["task_type"],
    )
    readiness = evaluate_dataset_readiness(metrics, quality)
    delta_rows = _load_previous_delta(report_dir, config.previous_eda_path, metrics, quality)
    remediation = build_remediation_checklist(metrics, quality, visual)
    suggested_yaml_path, hp_rows = export_suggested_train_yaml(
        metrics, quality, report_dir / "eda_suggested_config.yaml"
    )
    clean_script_path = export_clean_dataset_script(quality, report_dir / "clean_dataset.py")
    est_imgsz = int(next((r["value"] for r in hp_rows if r["param"] == "imgsz"), 640))
    est_batch = int(next((r["value"] for r in hp_rows if r["param"] == "batch"), 16))
    compute_est = estimate_compute_profile(metrics, imgsz=est_imgsz, batch=est_batch)

    date_str = datetime.utcnow().strftime("%d/%m/%Y")
    dataset_name = metrics["dataset_name"]
    task_type = metrics["task_type"]
    balance = metrics["balance"]

    doc = create_corporate_document(template_docx_path=config.template_docx_path)
    kpis = [
        ("Total Imagenes", str(metrics["total_images"])),
        ("Clases", str(len(metrics["class_names"]))),
        ("Tamano Disco", _human_bytes(metrics["total_bytes"])),
        ("Fugas (SHA1/pHash)", f"{quality['cross_split_leak_count']} / {quality['near_duplicate_leak_count']}"),
    ]
    add_cover_page(
        doc, dataset_name, task_type, readiness["verdict"], readiness["tone"], date_str, kpis,
        cover_image_path=config.cover_image_path,
    )

    toc_titles: List[str] = []
    fig_captions: List[str] = []
    tbl_titles: List[str] = []
    chart_blocks: List[Dict[str, str]] = []

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        p_cls = render_class_distribution_chart(metrics, tmp / "class_distribution.png")
        p_qual = render_quality_leakage_chart(quality, tmp / "quality_leakage.png")
        p_heat = render_spatial_heatmap_chart(metrics, tmp / "bbox_spatial_heatmap.png")
        p_dens = render_density_coco_chart(metrics, tmp / "density_coco.png")
        p_scat = render_visual_scatter_chart(visual, metrics, tmp / "visual_scatter.png")
        p_proj = render_projection_chart(visual, tmp / "pca_tsne_projection.png")
        p_mos = render_mosaic_chart(visual, tmp / "sample_mosaic.png", task_type=task_type)
        p_ext = render_extremes_chart(visual, tmp / "sharpness_extremes.png")
        p_aug = render_augmentation_preview_chart(visual, tmp / "aug_preview.png")
        p_qr = generate_qr_png(config.trace_url, tmp / "trace_qr.png")

        # Chapter 1
        toc_titles.append(i18n["ch1"])
        add_section_heading(doc, i18n["ch1"], level=1, page_break=True)
        add_kpi_cards(doc, kpis)
        exec_fallback = (
            f"El dataset '{dataset_name}' ({task_type}) contiene {metrics['total_images']} imagenes en "
            f"{len(metrics['class_names'])} clases, dictamen '{readiness['verdict']}'. "
            f"Corruptas={quality['corrupt_count']}, fugas SHA-1={quality['cross_split_leak_count']}, "
            f"pHash={quality['near_duplicate_leak_count']}, domain_shift={visual['domain_shift']['status']}."
        )
        exec_text = summarize_eda_with_llm(
            f"Redacta 1 parrafo tecnico ejecutivo evaluando '{dataset_name}' ({exec_fallback}).",
            exec_fallback, config.ollama_url, config.ollama_model, config.enable_llm,
        )
        add_insight_box(doc, "Sintesis Ejecutiva", exec_text)
        tbl_titles.append("Tabla 1: Scorecard de Preparacion del Dataset")
        sc_fb = f"Dictamen global '{readiness['verdict']}': {sum(1 for g in readiness['gates'] if g['status'] == 'OPTIMAL')}/{len(readiness['gates'])} compuertas optimas."
        add_styled_table(
            doc, ["Compuerta", "Estado", "Metrica", "Diagnostico"],
            [[g["gate"], g["status"], g["metric"], g["detail"]] for g in readiness["gates"]],
            tone_col=1,
            insight=summarize_eda_with_llm(f"Resume en 1 frase tecnica el scorecard: {sc_fb}", sc_fb, config.ollama_url, config.ollama_model, config.enable_llm),
        )
        if delta_rows:
            tbl_titles.append("Tabla 1.1: Delta respecto a EDA Anterior")
            add_styled_table(
                doc, ["Metrica", "Anterior", "Actual", "Delta"], delta_rows,
                insight="Comparativa de evolucion respecto a la auditoria eda.json previa.",
            )

        # Chapter 2
        toc_titles.append(i18n["ch2"])
        add_section_heading(doc, i18n["ch2"], level=1, page_break=True)
        tbl_titles.append("Tabla 2: Distribucion de Particiones")
        sp_fb = (
            f"Reparto actual: train={metrics['split_percentages']['train']:.1f}%, "
            f"val={metrics['split_percentages']['val']:.1f}%, test={metrics['split_percentages']['test']:.1f}%."
        )
        add_styled_table(
            doc, ["Particion", "Imagenes", "Porcentaje", "Volumen"],
            [[s.upper(), str(metrics["split_image_counts"][s]), f"{metrics['split_percentages'][s]:.1f}%", _human_bytes(metrics["split_bytes"][s])] for s in ("train", "val", "test")],
            insight=summarize_eda_with_llm(f"Evalua el reparto de splits: {sp_fb}", sp_fb, config.ollama_url, config.ollama_model, config.enable_llm),
        )
        if p_cls:
            cap = "Figura 1: Distribucion de instancias por clase y particion"
            cls_fb = f"Ratio={balance.get('imbalance_ratio')}:1 | Entropia={balance.get('entropy_pct', 0.0):.1f}%."
            cls_ins = describe_chart_with_vlm(
                p_cls, f"Analiza el equilibrio de clases citando exactamente: {cls_fb}",
                cls_fb, config.ollama_url, config.ollama_model, config.enable_llm,
            )
            if add_figure_block(doc, p_cls, cap, cls_ins):
                fig_captions.append(cap)
                chart_blocks.append({"title": cap, "uri": _img_to_data_uri(p_cls), "insight": cls_ins})

        # Chapter 3
        toc_titles.append(i18n["ch3"])
        add_section_heading(doc, i18n["ch3"], level=1, page_break=True)
        tbl_titles.append("Tabla 3: Metadatos EXIF, Color y Fugas")
        ex_fb = (
            f"EXIF rotadas={quality['exif_rotated_count']}, GPS={quality['exif_gps_count']}, "
            f"no-RGB={quality['non_rgb_count']}, fugas SHA-1={quality['cross_split_leak_count']}, pHash={quality['near_duplicate_leak_count']}."
        )
        add_styled_table(
            doc, ["Indicador", "Valor"],
            [
                ["Corruptas / <64px", f"{quality['corrupt_count']} / {quality['small_count']}"],
                ["Duplicados SHA-1 / Fugas Inter-Split", f"{quality['duplicate_count']} / {quality['cross_split_leak_count']}"],
                ["Fugas Perceptuales (dHash <= 4 bits)", str(quality["near_duplicate_leak_count"])],
                ["Imagenes con EXIF Orientation != 1", str(quality["exif_rotated_count"])],
                ["Imagenes con GPS / Camara EXIF", f"{quality['exif_gps_count']} / {quality['exif_camera_count']}"],
                ["Imagenes no-RGB (RGBA/Grayscale/CMYK)", str(quality["non_rgb_count"])],
                ["Dataset Fingerprint (SHA-256)", f"{quality['dataset_fingerprint'][:24]}..."],
            ],
            insight=summarize_eda_with_llm(f"Resume hallazgos de integridad y privacidad: {ex_fb}", ex_fb, config.ollama_url, config.ollama_model, config.enable_llm),
        )
        if p_qual:
            cap = "Figura 2: Auditoria de integridad y fugas (SHA-1 + pHash)"
            q_fb = f"Corruptas={quality['corrupt_count']}, fugas SHA-1={quality['cross_split_leak_count']}, fugas pHash={quality['near_duplicate_leak_count']}."
            q_ins = describe_chart_with_vlm(p_qual, f"Explica el impacto de: {q_fb}", q_fb, config.ollama_url, config.ollama_model, config.enable_llm)
            if add_figure_block(doc, p_qual, cap, q_ins):
                fig_captions.append(cap)
                chart_blocks.append({"title": cap, "uri": _img_to_data_uri(p_qual), "insight": q_ins})

        # Chapter 4
        toc_titles.append(i18n["ch4"])
        add_section_heading(doc, i18n["ch4"], level=1, page_break=True)
        geom = metrics["geometry"]
        if p_heat:
            cap = "Figura 3: Mapa de calor espacial 8x8 de centros de cajas"
            g_fb = f"Anotaciones={geom['total_annotations']}, invalidas={geom['invalid_boxes']}, borde={geom['edge_truncated_boxes']}, IoU>=0.85={geom['high_iou_pairs']} (clase distinta={geom['inconsistent_class_pairs']})."
            g_ins = describe_chart_with_vlm(p_heat, f"Analiza la geometria espacial ({g_fb}).", g_fb, config.ollama_url, config.ollama_model, config.enable_llm)
            if add_figure_block(doc, p_heat, cap, g_ins, width_inches=4.8):
                fig_captions.append(cap)
                chart_blocks.append({"title": cap, "uri": _img_to_data_uri(p_heat), "insight": g_ins})
        if p_dens:
            cap = "Figura 4: Densidad de objetos por imagen y escala COCO"
            coco = geom["coco_scales"]
            d_fb = f"COCO Small={coco['small']}, Medium={coco['medium']}, Large={coco['large']}."
            d_ins = describe_chart_with_vlm(p_dens, f"Evalua la escala de objetos ({d_fb}).", d_fb, config.ollama_url, config.ollama_model, config.enable_llm)
            if add_figure_block(doc, p_dens, cap, d_ins):
                fig_captions.append(cap)
                chart_blocks.append({"title": cap, "uri": _img_to_data_uri(p_dens), "insight": d_ins})

        # Chapter 5
        toc_titles.append(i18n["ch5"])
        add_section_heading(doc, i18n["ch5"], level=1, page_break=True)
        shift = visual["domain_shift"]
        add_insight_box(doc, "Domain Shift Cuantitativo (Train vs Val)", f"Distancia={shift['score']} | Nivel={shift['status']}")
        if p_scat:
            cap = "Figura 5: Dispersion de resolucion y luminancia frente a nitidez"
            s_fb = f"Muestra={visual['sampled_count']} | Luminancia={visual.get('mean_luminance', 0)} | Nitidez={visual.get('mean_sharpness', 0)}."
            s_ins = describe_chart_with_vlm(p_scat, f"Interpreta resolucion y nitidez ({s_fb}).", s_fb, config.ollama_url, config.ollama_model, config.enable_llm)
            if add_figure_block(doc, p_scat, cap, s_ins):
                fig_captions.append(cap)
                chart_blocks.append({"title": cap, "uri": _img_to_data_uri(p_scat), "insight": s_ins})
        if p_proj:
            cap = "Figura 6: Proyeccion PCA y t-SNE por particion"
            p_fb = f"Domain shift={shift['status']} (dist={shift['score']})."
            p_ins = describe_chart_with_vlm(p_proj, f"Evalua drift entre train/val/test ({p_fb}).", p_fb, config.ollama_url, config.ollama_model, config.enable_llm)
            if add_figure_block(doc, p_proj, cap, p_ins):
                fig_captions.append(cap)
                chart_blocks.append({"title": cap, "uri": _img_to_data_uri(p_proj), "insight": p_ins})
        if visual.get("class_similarity"):
            tbl_titles.append("Tabla 4: Pares de Clases Visualmente Mas Similares")
            add_styled_table(
                doc, ["Par de Clases", "Similitud Coseno"],
                [[p["pair"], f"{p['cosine_similarity']:.4f}"] for p in visual["class_similarity"]],
            )

        # Chapter 6: Remediation & Config Advisor
        toc_titles.append(i18n["ch6"])
        add_section_heading(doc, i18n["ch6"], level=1, page_break=True)
        tbl_titles.append("Tabla 5: Top-5 Acciones de Remediacion Pre-Entrenamiento")
        add_styled_table(
            doc, ["Prioridad", "Accion Recomendada", "Justificacion"],
            [[r["priority"], r["action"], r["rationale"]] for r in remediation],
            insight=f"Se identificaron {len(remediation)} acciones priorizadas antes de iniciar entrenamiento GPU.",
        )
        tbl_titles.append("Tabla 6: Hiperparametros Sugeridos (eda_suggested_config.yaml)")
        add_styled_table(
            doc, ["Parametro", "Valor Sugerido", "Criterio"],
            [[r["param"], r["value"], r["why"]] for r in hp_rows],
            insight="Configuracion inicial recomendada derivada de la escala COCO, bordes y equilibrio de clases.",
        )
        tbl_titles.append("Tabla 6.1: Estimacion de VRAM y Tiempo por Epoca")
        add_styled_table(
            doc, ["Perfil Hardware", "VRAM Est. (GB)", "Tiempo Est. / Epoca (s)"],
            [
                ["NVIDIA T4 (16GB)", str(compute_est["estimated_vram_gb"]), str(compute_est["epoch_sec_t4"])],
                ["NVIDIA RTX 3090 (24GB)", str(compute_est["estimated_vram_gb"]), str(compute_est["epoch_sec_rtx3090"])],
                ["NVIDIA A100 (80GB)", str(compute_est["estimated_vram_gb"]), str(compute_est["epoch_sec_a100"])],
            ],
            insight=f"Estimacion calculada para imgsz={compute_est['imgsz']} y batch={compute_est['batch']}.",
        )
        if p_aug:
            cap = "Figura 6.1: Vista previa de aumentacion sugerida"
            if add_figure_block(doc, p_aug, cap, "Simulacion previa de Flip horizontal y ajuste de brillo sobre muestras reales."):
                fig_captions.append(cap)
                chart_blocks.append({"title": cap, "uri": _img_to_data_uri(p_aug), "insight": "Simulacion previa de aumentacion."})

        # Annexes
        toc_titles.append(i18n["anx_a"])
        add_section_heading(doc, i18n["anx_a"], level=1, page_break=True)
        if p_mos:
            cap = "Figura 7: Mosaico representativo con Ground Truth"
            m_ins = describe_chart_with_vlm(p_mos, "Verifica visualmente la alineacion de las cajas.", "Mosaico Ground Truth verificado.", config.ollama_url, config.ollama_model, config.enable_llm)
            if add_figure_block(doc, p_mos, cap, m_ins):
                fig_captions.append(cap)
                chart_blocks.append({"title": cap, "uri": _img_to_data_uri(p_mos), "insight": m_ins})
        if p_ext:
            cap = "Figura 8: Comparativa de extremos de nitidez"
            if add_figure_block(doc, p_ext, cap, "Extremos inferior y superior por varianza del Laplaciano."):
                fig_captions.append(cap)
                chart_blocks.append({"title": cap, "uri": _img_to_data_uri(p_ext), "insight": "Extremos de nitidez verificados."})

        toc_titles.append(i18n["anx_b"])
        add_section_heading(doc, i18n["anx_b"], level=1, page_break=True)
        tbl_titles.append("Tabla 7: Soporte Detallado por Clase")
        add_styled_table(
            doc, ["Clase", "Train", "Val", "Test", "Total"],
            [[c, str(metrics["class_by_split"]["train"].get(c, 0)), str(metrics["class_by_split"]["val"].get(c, 0)), str(metrics["class_by_split"]["test"].get(c, 0)), str(metrics["total_class_counts"].get(c, 0))] for c in metrics["class_names"]],
        )

        toc_titles.append(i18n["anx_c"])
        add_section_heading(doc, i18n["anx_c"], level=1, page_break=True)
        tbl_titles.append("Tabla 8: Parametros de Auditoria y Trazabilidad")
        add_styled_table(
            doc, ["Parametro", "Valor"],
            [
                ["Dataset", config.dataset_path],
                ["Tarea", task_type],
                ["Version wyoloservice2_data_prep", VERSION],
                ["Muestra visual (seed)", f"{visual['sampled_count']} (seed={config.seed})"],
                ["Entorno LLM / VLM", f"{config.ollama_model} ({config.ollama_url})"],
                ["URL Trazabilidad", config.trace_url],
            ],
        )
        add_figure_block(doc, p_qr, "Codigo QR de Trazabilidad NeuralForge AI", "", width_inches=1.6)

        apply_header_footer(doc, dataset_name, bg_image_path=config.bg_image_path)
        toc_tbl, lof_tbl, lot_tbl = insert_index_tables(doc, toc_titles, fig_captions, tbl_titles)

        docx_path = report_dir / "eda.docx"
        doc.save(str(docx_path))
        pdf_path = convert_docx_to_pdf(str(docx_path), str(report_dir))
        if pdf_path:
            pages_text = extract_pdf_pages_text(pdf_path)
            updated = populate_index_page_numbers(toc_tbl, toc_titles, pages_text)
            updated += populate_index_page_numbers(lof_tbl, fig_captions, pages_text)
            updated += populate_index_page_numbers(lot_tbl, tbl_titles, pages_text)
            if updated > 0:
                doc.save(str(docx_path))
                pdf_path = convert_docx_to_pdf(str(docx_path), str(report_dir)) or pdf_path

    summary_payload = {
        "version": VERSION,
        "dataset_name": dataset_name,
        "task_type": task_type,
        "generated_at": date_str,
        "total_images": metrics["total_images"],
        "total_bytes": metrics["total_bytes"],
        "class_names": metrics["class_names"],
        "split_image_counts": metrics["split_image_counts"],
        "split_percentages": metrics["split_percentages"],
        "balance": balance,
        "data_quality": quality,
        "geometry_summary": {
            "total_annotations": metrics["geometry"]["total_annotations"],
            "invalid_boxes": metrics["geometry"]["invalid_boxes"],
            "high_iou_pairs": metrics["geometry"]["high_iou_pairs"],
            "inconsistent_class_pairs": metrics["geometry"]["inconsistent_class_pairs"],
            "edge_truncated_boxes": metrics["geometry"]["edge_truncated_boxes"],
            "extreme_aspect_boxes": metrics["geometry"]["extreme_aspect_boxes"],
            "mean_foreground_pct": metrics["geometry"]["mean_foreground_pct"],
            "coco_scales": metrics["geometry"]["coco_scales"],
            "background_images": metrics["geometry"]["background_images"],
            "hardest_samples": metrics["geometry"]["hardest_samples"],
        },
        "visual_summary": {
            "sampled_count": visual["sampled_count"],
            "mean_luminance": visual.get("mean_luminance", 0.0),
            "mean_contrast": visual.get("mean_contrast", 0.0),
            "mean_sharpness": visual.get("mean_sharpness", 0.0),
            "mean_fft_sharpness": visual.get("mean_fft_sharpness", 0.0),
            "domain_shift": visual.get("domain_shift", {}),
            "ood_outliers": visual.get("ood_outliers", []),
            "shortcut_bias": visual.get("shortcut_bias", {}),
        },
        "dvc_tracked": metrics.get("dvc_tracked", False),
        "dvc_files": metrics.get("dvc_files", []),
        "compute_estimate": compute_est,
        "readiness": readiness,
        "remediation_checklist": remediation,
        "suggested_config_yaml": suggested_yaml_path,
        "clean_script": clean_script_path,
        "executive_summary": exec_text,
    }
    json_path = report_dir / "eda.json"
    json_path.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    latex_path = export_eda_latex_appendix(summary_payload, report_dir / "eda_appendix.tex")
    html_path = _build_html_report(report_dir / "eda.html", summary_payload, exec_text, chart_blocks, visual.get("pca", []))

    return {
        "docx": str(docx_path),
        "pdf": pdf_path,
        "html": html_path,
        "json": str(json_path),
        "suggested_config_yaml": suggested_yaml_path,
        "clean_script": clean_script_path,
        "latex_appendix": latex_path,
        "verdict": readiness["verdict"],
        "tone": readiness["tone"],
    }
