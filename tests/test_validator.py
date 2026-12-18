"""Extensive unit tests for YOLO dataset structural validation (`wyolo_data_prep.validator`).

This module validates:
1. Rejection of missing/invalid YAML paths and unsupported task domains.
2. Classification dataset directory validation supporting both `val/` and Roboflow-style `valid/`
   directories alongside `train/`, plus clear failure reporting when splits are missing.
3. YAML dataset validation resolving optional `path:` root prefixes (relative and absolute),
   verifying existence of BOTH `train` and `val` splits on disk, and supporting all 5 Ultralytics
   vision tasks (`detect`, `segment`, `classify`, `pose`, `obb`).
4. CLI `wyolo-validate` entrypoint argument parsing and automatic classification directory inference.
"""

from pathlib import Path
from unittest.mock import patch
import pytest

from wyolo_data_prep.validator import check_yolo_dataset, main as validator_cli_main


def test_validator_nonexistent_and_unsupported_task(tmp_path: Path) -> None:
    """Validate rejection of missing YAML files, non-dict YAMLs, and unsupported task names."""
    res_missing = check_yolo_dataset(str(tmp_path / "missing.yaml"), task_type="detect")
    assert res_missing["valid"] is False
    assert "not found" in res_missing["error"].lower()

    res_bad_task = check_yolo_dataset(str(tmp_path), task_type="unknown_task")
    assert res_bad_task["valid"] is False
    assert "unsupported" in res_bad_task["error"].lower()

    bad_yaml = tmp_path / "scalar.yaml"
    bad_yaml.write_text("- not_a_mapping\n", encoding="utf-8")
    res_scalar = check_yolo_dataset(str(bad_yaml), task_type="detect")
    assert res_scalar["valid"] is False
    assert "mapping" in res_scalar["error"].lower()


def test_validator_classification_supports_val_and_valid_splits(tmp_path: Path) -> None:
    """Validate classification directories with `val/` as well as Roboflow-style `valid/` splits."""
    # Standard train + val structure
    cls_val = tmp_path / "cls_val"
    (cls_val / "train" / "cat").mkdir(parents=True)
    (cls_val / "train" / "dog").mkdir(parents=True)
    (cls_val / "val" / "cat").mkdir(parents=True)
    (cls_val / "val" / "dog").mkdir(parents=True)

    res_val = check_yolo_dataset(str(cls_val), task_type="classify")
    assert res_val["valid"] is True
    assert res_val["classes"] == 2
    assert res_val["names"] == ["cat", "dog"]
    assert res_val["val_path"].endswith("/val")

    # Roboflow train + valid structure (no val/ directory)
    cls_valid = tmp_path / "cls_valid"
    (cls_valid / "train" / "defect").mkdir(parents=True)
    (cls_valid / "valid" / "defect").mkdir(parents=True)

    res_valid = check_yolo_dataset(str(cls_valid), task_type="classify")
    assert res_valid["valid"] is True
    assert res_valid["classes"] == 1
    assert res_valid["val_path"].endswith("/valid")

    # Missing both val and valid splits must fail validation
    cls_missing_val = tmp_path / "cls_no_val"
    (cls_missing_val / "train" / "only_train").mkdir(parents=True)
    res_no_val = check_yolo_dataset(str(cls_missing_val), task_type="classify")
    assert res_no_val["valid"] is False
    assert "val" in res_no_val["error"].lower()


def test_validator_yaml_resolves_path_prefix_and_checks_val_split(tmp_path: Path) -> None:
    """Validate `path:` root prefix resolution, `val` existence check, and `pose`/`obb` tasks."""
    storage_root = tmp_path / "datasets_root" / "aerial_obb"
    (storage_root / "images" / "train").mkdir(parents=True)
    (storage_root / "images" / "val").mkdir(parents=True)

    # Config placed outside storage_root using relative `path:` prefix
    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir(parents=True)
    yaml_file = cfg_dir / "aerial.yaml"
    yaml_file.write_text(
        "path: ../datasets_root/aerial_obb\n"
        "train: images/train\n"
        "val: images/val\n"
        "nc: 2\n"
        "names: ['plane', 'ship']\n",
        encoding="utf-8",
    )

    for domain in ("detect", "segment", "pose", "obb"):
        res = check_yolo_dataset(str(yaml_file), task_type=domain)
        assert res["valid"] is True
        assert res["task"] == domain
        assert res["classes"] == 2
        assert Path(res["train_path"]).exists()
        assert Path(res["val_path"]).exists()

    # Now point `val` to a missing directory on disk and confirm validation fails
    broken_val_yaml = cfg_dir / "broken_val.yaml"
    broken_val_yaml.write_text(
        "path: ../datasets_root/aerial_obb\n"
        "train: images/train\n"
        "val: images/nonexistent_val\n"
        "nc: 1\n"
        "names: ['plane']\n",
        encoding="utf-8",
    )
    res_broken_val = check_yolo_dataset(str(broken_val_yaml), task_type="pose")
    assert res_broken_val["valid"] is False
    assert "val path does not exist" in res_broken_val["error"].lower()


def test_validator_cli_entrypoint(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """Validate `wyolo-validate` CLI entrypoint with auto-inferred classification folder."""
    cls_dir = tmp_path / "cli_cls"
    (cls_dir / "train" / "alpha").mkdir(parents=True)
    (cls_dir / "valid" / "alpha").mkdir(parents=True)

    with patch("sys.argv", ["wyolo-validate", "--yaml", str(cls_dir)]):
        validator_cli_main()

    out = capsys.readouterr().out
    assert "'valid': True" in out
    assert "'task': 'classify'" in out
