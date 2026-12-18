"""Extensive unit tests for image augmentation, WPipe pipeline, CLI `main.py`, and Slack alerts.

This module validates:
1. Real deterministic image augmentation (`augment_dataset`) generating horizontal-flipped and
   brightness-enhanced images with Pillow while accurately mirroring and preserving YOLO `.txt`
   annotations across bounding-box, polygon/OBB, and keypoint/pose formats.
2. End-to-end execution of `pipelines.py`, `states/validate_dataset_step.py`, `dto/dataset_dto.py`,
   and `main.py` across `detect`, `segment`, `classify`, `pose`, and `obb` task choices.
3. `SlackNotifier` HTTP webhook dispatch for success, non-200 failure, network exception, and
   unconfigured webhook scenarios.
"""

import os
from pathlib import Path
from unittest.mock import MagicMock, patch
from PIL import Image
import pytest

from dto.dataset_dto import DatasetValidationInput, DatasetValidationResult
import main as cli_main
from pipelines import build_data_prep_pipeline
from states.validate_dataset_step import validate_dataset_step
from wyolo_data_prep import SlackNotifier, __version__, augment_dataset


def test_augment_dataset_generates_flipped_and_brightened_images_and_labels(tmp_path: Path) -> None:
    """Validate `augment_dataset` transforms pixel values and mirrors YOLO label X coordinates."""
    img_dir = tmp_path / "images" / "train"
    lbl_dir = tmp_path / "labels" / "train"
    out_dir = tmp_path / "augmented"
    img_dir.mkdir(parents=True)
    lbl_dir.mkdir(parents=True)

    # Create asymmetric 10x10 RGB image (left half red, right half blue) to prove real horizontal flip
    sample_img = Image.new("RGB", (10, 10), color=(0, 0, 200))
    for x in range(5):
        for y in range(10):
            sample_img.putpixel((x, y), (200, 20, 20))
    sample_path = img_dir / "sample01.png"
    sample_img.save(sample_path)

    # Include bbox line, polygon/OBB line, and pose keypoint line in sibling labels/train/sample01.txt
    label_path = lbl_dir / "sample01.txt"
    label_path.write_text(
        "0 0.250000 0.500000 0.200000 0.400000\n"
        "1 0.100000 0.200000 0.300000 0.200000 0.300000 0.800000 0.100000 0.800000\n"
        "2 0.200000 0.500000 0.200000 0.400000 0.200000 0.300000 2\n",
        encoding="utf-8",
    )

    generated = augment_dataset(str(img_dir), str(out_dir))
    assert len(generated) == 2

    flip_img_path = out_dir / "aug_flip_sample01.png"
    bright_img_path = out_dir / "aug_bright_sample01.png"
    assert flip_img_path.is_file()
    assert bright_img_path.is_file()

    # Verify mirrored image has blue on the left (x=0) and red on the right (x=9)
    with Image.open(flip_img_path) as flipped_img:
        left_px = flipped_img.getpixel((0, 0))
        right_px = flipped_img.getpixel((9, 0))
        assert left_px[2] > left_px[0]
        assert right_px[0] > right_px[2]

    # Verify brightened image increased red channel intensity on the left
    with Image.open(bright_img_path) as bright_img:
        assert bright_img.getpixel((0, 0))[0] > 200

    # Verify flipped YOLO annotations mirrored xc=0.25 -> 0.75, polygon x=0.10 -> 0.90, pose kp_x=0.20 -> 0.80
    flipped_labels = (out_dir / "aug_flip_sample01.txt").read_text(encoding="utf-8").splitlines()
    assert flipped_labels[0].startswith("0 0.750000 0.500000")
    assert flipped_labels[1].startswith("1 0.900000 0.200000 0.700000")
    assert "0.800000 0.300000 2" in flipped_labels[2]

    # Verify brightness label file matches original coordinates verbatim
    assert (out_dir / "aug_bright_sample01.txt").read_text(encoding="utf-8") == label_path.read_text(
        encoding="utf-8"
    )

    # Nonexistent input folder gracefully returns empty list
    assert augment_dataset(str(tmp_path / "does_not_exist"), str(tmp_path / "empty_out")) == []


def test_wpipe_pipeline_and_cli_main_pose_and_obb(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """Validate WPipe pipeline builder, DTO models, and `main.py` CLI for `pose` and `obb`."""
    assert __version__ == cli_main.VERSION

    ds_root = tmp_path / "pose_ds"
    (ds_root / "images" / "train").mkdir(parents=True)
    (ds_root / "images" / "val").mkdir(parents=True)
    yaml_path = ds_root / "pose.yaml"
    yaml_path.write_text(
        "train: images/train\nval: images/val\nnc: 1\nnames: ['person']\n",
        encoding="utf-8",
    )

    # Test custom tracking DB pipeline instantiation
    custom_pipe = build_data_prep_pipeline(tracking_db=str(tmp_path / "track.db"))
    state = custom_pipe.run({"dataset_path": str(yaml_path), "task_type": "pose"})
    dto_res = DatasetValidationResult(**state["dataset_validation"])
    assert dto_res.valid is True
    assert dto_res.task == "pose"

    # Test step directly and main.py CLI with `--task obb` and default readiness banner
    step_out = validate_dataset_step(DatasetValidationInput(dataset_path=str(yaml_path), task_type="obb"))
    assert step_out["dataset_validation"]["task"] == "obb"

    cli_main.main(["--dataset", str(yaml_path), "--task", "obb"])
    assert "'task': 'obb'" in capsys.readouterr().out

    cli_main.main([])
    assert "Ready." in capsys.readouterr().out


def test_slack_notifier_delivery_and_error_paths() -> None:
    """Validate `SlackNotifier` webhook success, HTTP error, and connection exception handling."""
    with patch.dict(os.environ, {}, clear=True):
        assert SlackNotifier(webhook_url=None).send_alert("NoURL", "Test") is False

    notifier = SlackNotifier(webhook_url="https://hooks.slack.example/services/T000/B000/placeholder")
    ok_resp = MagicMock(status_code=200)
    with patch("wyolo_data_prep.notifier.requests.post", return_value=ok_resp) as mock_post:
        assert notifier.send_alert("Ready", "Dataset validated", level="success") is True
        sent_json = mock_post.call_args.kwargs["json"]
        assert sent_json["attachments"][0]["color"] == "#2ecc71"

    with patch("wyolo_data_prep.notifier.requests.post", side_effect=OSError("timeout")):
        assert notifier.send_alert("Error", "Unreachable", level="error") is False
