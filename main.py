"""WYOLO Service 2 Data Prep CLI and execution entrypoint."""

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

# Ensure src and root are in sys.path
CURRENT_DIR = str(Path(__file__).resolve().parent)
SRC_DIR = str(Path(__file__).resolve().parent / "src")
for p in (CURRENT_DIR, SRC_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from pipelines import data_prep_pipeline

VERSION = "0.6.0"
SUPPORTED_TASKS = ["detect", "segment", "classify", "pose", "obb"]


def parse_arguments(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse CLI input arguments for dataset preparation pipeline.

    Args:
        argv (Optional[Sequence[str]]): Optional explicit argument list for testing.

    Returns:
        argparse.Namespace: Parsed CLI options.
    """
    parser = argparse.ArgumentParser(description="WYOLO Service 2 Data Prep")
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Path to dataset YAML or classification directory",
    )
    parser.add_argument(
        "--task",
        type=str,
        default="detect",
        choices=SUPPORTED_TASKS,
        help="Vision task domain ('detect', 'segment', 'classify', 'pose', 'obb')",
    )
    parser.add_argument(
        "--eda",
        action="store_true",
        help="Generate corporate EDA report (eda.docx, eda.pdf, eda.html, eda.json)",
    )
    parser.add_argument(
        "--report-dir",
        type=str,
        default="./report",
        help="Output directory for generated EDA artifacts",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Disable Ollama VLM/LLM chart explanations and use deterministic fallbacks",
    )
    parser.add_argument(
        "--lang",
        type=str,
        default="es",
        choices=["es", "en"],
        help="Corporate EDA report language ('es' or 'en')",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"wyoloservice2_data_prep {VERSION}",
    )
    return parser.parse_args(argv)


def run_pipeline(
    dataset_path: str,
    task: str = "detect",
    enable_eda: bool = False,
    report_dir: str = "./report",
    enable_llm: bool = True,
    language: str = "es",
) -> Dict[str, Any]:
    """Execute dataset preparation, validation, and optional corporate EDA pipeline.

    Args:
        dataset_path (str): Filesystem path to dataset.
        task (str): Vision task string.
        enable_eda (bool): Whether to generate corporate EDA report files.
        report_dir (str): Output directory for EDA artifacts.
        enable_llm (bool): Whether to query Ollama for chart insights.

    Returns:
        Dict[str, Any]: Execution state dictionary.
    """
    payload = {
        "dataset_path": dataset_path,
        "task_type": task,
        "enable_eda": enable_eda,
        "report_dir": report_dir,
        "enable_llm": enable_llm,
        "language": language,
    }
    return data_prep_pipeline.run(payload)


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Entrypoint function handling argument dispatch.

    Args:
        argv (Optional[Sequence[str]]): Optional explicit CLI argument sequence.
    """
    args = parse_arguments(argv)
    if args.dataset:
        res = run_pipeline(
            args.dataset,
            args.task,
            enable_eda=args.eda,
            report_dir=args.report_dir,
            enable_llm=not args.no_llm,
            language=args.lang,
        )
        print(f"Validation Result: {res}")
    else:
        print(f"WYOLO Service 2 Data Prep ({VERSION}) Ready.")


if __name__ == "__main__":  # pragma: no cover
    main()
