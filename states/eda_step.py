"""WPipe step for generating corporate EDA reports (eda.docx, eda.pdf, eda.html, eda.json)."""

import sys
from pathlib import Path
from typing import Any, Dict
from wpipe import step, to_obj

SRC_DIR = str(Path(__file__).resolve().parent.parent / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from dto.eda_dto import EdaConfig, EdaStepInput
from wyolo_data_prep.eda import run_corporate_eda


@step(name="generate_corporate_eda_step", version="v1.0", tags=["data_prep", "eda", "report"])
@to_obj(EdaStepInput)
def generate_corporate_eda_step(input_data: EdaStepInput) -> Dict[str, Any]:
    """Generate corporate Word, PDF, HTML, and JSON EDA artifacts when enabled.

    Args:
        input_data: EdaStepInput with dataset path, task type, and report options.

    Returns:
        Dictionary containing generated EDA artifact paths and readiness verdict.
    """
    if not getattr(input_data, "enable_eda", False):
        return {"corporate_eda": {"status": "skipped"}}

    cfg = EdaConfig(
        dataset_path=input_data.dataset_path,
        task_type=getattr(input_data, "task_type", "detect"),
        report_dir=getattr(input_data, "report_dir", "./report"),
        enable_llm=getattr(input_data, "enable_llm", True),
        language=getattr(input_data, "language", "es"),
        bg_image_path=getattr(input_data, "bg_image_path", None),
        cover_image_path=getattr(input_data, "cover_image_path", None),
    )
    outputs = run_corporate_eda(cfg)
    return {"corporate_eda": outputs}
