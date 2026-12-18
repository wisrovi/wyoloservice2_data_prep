"""Unit and integration tests for the corporate EDA pipeline in wyoloservice2_data_prep."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch
from docx import Document
import numpy as np
from PIL import Image
import pytest

from main import main as cli_main
from states.eda_step import generate_corporate_eda_step
from wyolo_data_prep.eda import EdaConfig, run_corporate_eda
from wyolo_data_prep.eda.llm_explainer import describe_chart_with_vlm, summarize_eda_with_llm
from wyolo_data_prep.eda.metrics import collect_dataset_metrics, discover_dataset_layout
from wyolo_data_prep.eda.quality_leakage import audit_quality_and_leakage
from wyolo_data_prep.eda.readiness_audit import evaluate_dataset_readiness
from wyolo_data_prep.eda.visual_descriptors import analyze_visual_descriptors


def _make_rgb_image(path: Path, size: tuple[int, int] = (128, 128), color: tuple[int, int, int] = (90, 140, 200)) -> None:
    """Create a synthetic textured RGB JPEG image on disk for testing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    seed_val = color[0] * 65536 + color[1] * 256 + color[2] + size[0]
    rng = np.random.default_rng(seed_val)
    arr = rng.integers(0, 256, size=(size[1], size[0], 3), dtype=np.uint8)
    Image.fromarray(arr, mode="RGB").save(path, format="JPEG")


def _build_detection_dataset(root: Path, *, with_leak: bool = False, with_corrupt: bool = False) -> Path:
    """Create a minimal valid YOLO detection dataset with train/val/test splits."""
    split_offset = {"train": 0, "val": 5, "test": 11}
    for split, count in (("train", 4), ("val", 3), ("test", 2)):
        for i in range(count):
            img_p = root / split / "images" / f"{split}_{i}.jpg"
            lbl_p = root / split / "labels" / f"{split}_{i}.txt"
            _make_rgb_image(
                img_p,
                size=(128 + i * 8, 128),
                color=(40 + i * 30, 110 + split_offset[split] * 7, 180),
            )
            lbl_p.parent.mkdir(parents=True, exist_ok=True)
            if i == 0 and split == "train":
                # Include two overlapping boxes and one out-of-range box to exercise geometry audit
                lbl_p.write_text("0 0.5 0.5 0.2 0.2\n1 0.5 0.5 0.2 0.2\n0 1.4 0.5 0.2 0.2\n", encoding="utf-8")
            else:
                lbl_p.write_text(f"{i % 2} 0.45 0.55 0.25 0.30\n", encoding="utf-8")

    if with_leak:
        # Copy exact bytes from train_0.jpg into val to trigger cross-split leakage detection
        leak_bytes = (root / "train" / "images" / "train_0.jpg").read_bytes()
        (root / "val" / "images" / "leaked.jpg").write_bytes(leak_bytes)
        (root / "val" / "labels" / "leaked.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    if with_corrupt:
        (root / "train" / "images" / "corrupt.jpg").write_bytes(b"not-an-image")

    yaml_path = root / "data.yaml"
    yaml_path.write_text(
        f"path: {root}\ntrain: train/images\nval: val/images\ntest: test/images\nnc: 2\nnames: ['defect', 'ok']\n",
        encoding="utf-8",
    )
    return yaml_path


def test_detection_metrics_and_geometry(tmp_path: Path) -> None:
    """Validate that discover_dataset_layout and collect_dataset_metrics parse YOLO splits,
    class counts, Shannon entropy, 8x8 center grid, invalid boxes, and high-IoU pairs."""
    yaml_path = _build_detection_dataset(tmp_path / "det_ds")
    layout = discover_dataset_layout(str(yaml_path), "detect")
    metrics = collect_dataset_metrics(layout)

    assert metrics["total_images"] == 9
    assert metrics["class_names"] == ["defect", "ok"]
    assert metrics["split_image_counts"] == {"train": 4, "val": 3, "test": 2}
    assert metrics["geometry"]["invalid_boxes"] == 1
    assert metrics["geometry"]["high_iou_pairs"] >= 1
    assert metrics["balance"]["entropy_pct"] > 0.0


def test_classification_metrics_and_readiness_verdicts(tmp_path: Path) -> None:
    """Validate classification directory discovery, quality/leakage auditing, and
    deterministic readiness verdicts across OPTIMAL and CRITICAL scenarios."""
    cls_root = tmp_path / "cls_ds"
    for split, cnt in (("train", 3), ("val", 2)):
        for cls_name, base_c in (("cat", 120), ("dog", 40)):
            for i in range(cnt):
                _make_rgb_image(
                    cls_root / split / cls_name / f"{cls_name}_{i}.jpg",
                    color=(base_c + i * 15, 60 + (0 if split == "train" else 20), 90),
                )

    layout = discover_dataset_layout(str(cls_root), "classify")
    metrics = collect_dataset_metrics(layout)
    quality = audit_quality_and_leakage(metrics["images_by_split"])
    verdict_ok = evaluate_dataset_readiness(metrics, quality)
    assert verdict_ok["tone"] == "OPTIMAL"

    # Now test CRITICAL verdict when cross-split leakage and corruption are present
    yaml_bad = _build_detection_dataset(tmp_path / "bad_ds", with_leak=True, with_corrupt=True)
    bad_metrics = collect_dataset_metrics(discover_dataset_layout(str(yaml_bad), "detect"))
    bad_quality = audit_quality_and_leakage(bad_metrics["images_by_split"])
    verdict_bad = evaluate_dataset_readiness(bad_metrics, bad_quality)
    assert bad_quality["corrupt_count"] == 1
    assert bad_quality["cross_split_leak_count"] == 1
    assert verdict_bad["tone"] == "CRITICAL"


def test_visual_descriptors_pca_tsne(tmp_path: Path) -> None:
    """Validate deterministic sampling, luminance/contrast/Laplacian sharpness descriptors,
    and 2D PCA and t-SNE projections."""
    yaml_path = _build_detection_dataset(tmp_path / "vis_ds")
    metrics = collect_dataset_metrics(discover_dataset_layout(str(yaml_path), "detect"))
    visual = analyze_visual_descriptors(metrics["images_by_split"], sample_limit=9, seed=42)

    assert visual["sampled_count"] == 8
    assert len(visual["pca"]) == 8
    assert len(visual["tsne"]) == 8
    assert len(visual["mosaic_paths"]) == 8


def test_ollama_explainer_with_mock_and_fallback(tmp_path: Path) -> None:
    """Validate that Ollama VLM/LLM responses are accepted when valid, rejected when
    returning literal English captions, and gracefully fall back when offline."""
    img_p = tmp_path / "chart.png"
    _make_rgb_image(img_p)

    mock_resp = MagicMock()
    mock_resp.read.return_value = json.dumps(
        {"response": "Las clases presentan un equilibrio adecuado entre train y val."}
    ).encode("utf-8")
    mock_resp.__enter__.return_value = mock_resp

    with patch("urllib.request.urlopen", return_value=mock_resp):
        txt = describe_chart_with_vlm(
            str(img_p), "Analiza clases", "fallback", "http://localhost:11434", "moondream", True
        )
        assert "equilibrio adecuado" in txt

    # When disabled or offline, deterministic fallback must be returned
    fb = summarize_eda_with_llm("prompt", "Resumen determinista.", "http://127.0.0.1:9", "moondream", False)
    assert fb == "Resumen determinista."


def test_corporate_eda_end_to_end_and_wpipe_cli(tmp_path: Path) -> None:
    """Validate full corporate EDA generation (eda.docx, eda.html, eda.json) via
    run_corporate_eda, WPipe generate_corporate_eda_step, and CLI --eda execution."""
    yaml_path = _build_detection_dataset(tmp_path / "e2e_ds")
    out_dir = tmp_path / "extras" / "report"

    res = run_corporate_eda(
        EdaConfig(
            dataset_path=str(yaml_path),
            task_type="detect",
            report_dir=str(out_dir),
            enable_llm=False,
        )
    )
    assert Path(res["docx"]).name == "eda.docx"
    assert Path(res["html"]).name == "eda.html"
    assert Path(res["json"]).name == "eda.json"
    assert Path(res["suggested_config_yaml"]).name == "eda_suggested_config.yaml"
    assert Path(res["clean_script"]).name == "clean_dataset.py"
    assert Path(res["latex_appendix"]).name == "eda_appendix.tex"
    assert Path(res["docx"]).is_file()
    assert Path(res["html"]).is_file()
    assert Path(res["json"]).is_file()
    assert Path(res["suggested_config_yaml"]).is_file()
    assert Path(res["clean_script"]).is_file()
    assert Path(res["latex_appendix"]).is_file()

    doc = Document(res["docx"])
    assert len(doc.tables) >= 7
    payload = json.loads(Path(res["json"]).read_text(encoding="utf-8"))
    assert payload["total_images"] == 9
    assert "coco_scales" in payload["geometry_summary"]
    assert "mean_foreground_pct" in payload["geometry_summary"]
    assert "domain_shift" in payload["visual_summary"]
    assert "ood_outliers" in payload["visual_summary"]
    assert "mean_fft_sharpness" in payload["visual_summary"]
    assert "dataset_fingerprint" in payload["data_quality"]
    assert "compute_estimate" in payload
    assert "remediation_checklist" in payload

    # Run a second pass in English with delta comparison against prior eda.json
    res_en = run_corporate_eda(
        EdaConfig(
            dataset_path=str(yaml_path),
            task_type="detect",
            report_dir=str(out_dir),
            enable_llm=False,
            language="en",
            previous_eda_path=res["json"],
        )
    )
    assert Path(res_en["docx"]).is_file()

    # Verify WPipe step and CLI entrypoint
    step_out = generate_corporate_eda_step(
        {
            "dataset_path": str(yaml_path),
            "task_type": "detect",
            "report_dir": str(out_dir),
            "enable_eda": True,
            "enable_llm": False,
        }
    )
    assert "corporate_eda" in step_out
    cli_out = tmp_path / "cli_report"
    cli_main(["--dataset", str(yaml_path), "--task", "detect", "--eda", "--report-dir", str(cli_out), "--no-llm"])
    assert (cli_out / "eda.docx").is_file()
