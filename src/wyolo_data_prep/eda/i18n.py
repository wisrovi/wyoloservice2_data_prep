"""Bilingual (es/en) localization strings for corporate EDA reports."""

from typing import Dict

_STRINGS: Dict[str, Dict[str, str]] = {
    "es": {
        "cover_kicker": "NEURALFORGE AI  |  EDA CORPORATIVO DE DATASET",
        "cover_title": "Auditoria Exploratoria de Datos: {name}",
        "verdict_banner": "DICTAMEN EJECUTIVO DE PREPARACION: {verdict}",
        "ch1": "1. Resumen Ejecutivo, Delta y Scorecard",
        "ch2": "2. Cobertura, Particiones y Equilibrio de Clases",
        "ch3": "3. Calidad de Imagen, EXIF y Control de Fugas (SHA-1 + pHash)",
        "ch4": "4. Geometria, Escala COCO y Auditoria de Etiquetas",
        "ch5": "5. Diversidad Visual, Domain Shift y Proyecciones",
        "ch6": "6. Plan de Remediacion y Configuracion Sugerida",
        "anx_a": "Anexo A: Mosaico Ground Truth y Extremos de Nitidez",
        "anx_b": "Anexo B: Catalogo Completo de Clases y Soportes",
        "anx_c": "Anexo C: Manifiesto Tecnico, QR y Trazabilidad",
        "toc": "Tabla de Contenido",
        "lof": "Lista de Figuras",
        "lot": "Lista de Tablas",
    },
    "en": {
        "cover_kicker": "NEURALFORGE AI  |  CORPORATE DATASET EDA",
        "cover_title": "Exploratory Data Analysis Audit: {name}",
        "verdict_banner": "EXECUTIVE READINESS VERDICT: {verdict}",
        "ch1": "1. Executive Summary, Delta & Scorecard",
        "ch2": "2. Split Coverage & Class Balance",
        "ch3": "3. Image Quality, EXIF & Leakage Control (SHA-1 + pHash)",
        "ch4": "4. Geometry, COCO Scale & Label Audit",
        "ch5": "5. Visual Diversity, Domain Shift & Projections",
        "ch6": "6. Remediation Plan & Suggested Training Config",
        "anx_a": "Annex A: Ground Truth Mosaic & Sharpness Extremes",
        "anx_b": "Annex B: Complete Class Support Catalog",
        "anx_c": "Annex C: Technical Manifest, QR & Traceability",
        "toc": "Table of Contents",
        "lof": "List of Figures",
        "lot": "List of Tables",
    },
}


def get_eda_strings(lang: str = "es") -> Dict[str, str]:
    """Return localized EDA headings and labels for 'es' or 'en'."""
    return _STRINGS.get((lang or "es").lower(), _STRINGS["es"])
