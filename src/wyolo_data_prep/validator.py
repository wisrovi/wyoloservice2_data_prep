"""YOLO dataset structural validation and CLI entrypoint."""

import argparse
from pathlib import Path
from typing import Any, Dict, List
import yaml

from .augmenter import augment_dataset

SUPPORTED_TASKS = ("detect", "segment", "classify", "pose", "obb")


def _resolve_split_targets(base_dir: Path, root_prefix: Any, split_spec: Any) -> List[Path]:
    """Resolve `train` or `val` split entries relative to YAML `path:` root prefix.

    Args:
        base_dir (Path): Directory containing the YAML configuration file.
        root_prefix (Any): Optional `path:` root value declared inside the YAML file.
        split_spec (Any): String path or list of string paths for a dataset split.

    Returns:
        List[Path]: Resolved filesystem paths to verify on disk.
    """
    dataset_root = base_dir
    if isinstance(root_prefix, str) and root_prefix.strip():
        prefix_path = Path(root_prefix.strip())
        dataset_root = prefix_path if prefix_path.is_absolute() else (base_dir / prefix_path)

    entries: List[str] = []
    if isinstance(split_spec, str) and split_spec.strip():
        entries = [split_spec.strip()]
    elif isinstance(split_spec, list):
        entries = [str(item).strip() for item in split_spec if str(item).strip()]

    resolved: List[Path] = []
    for entry in entries:
        entry_path = Path(entry)
        resolved.append(entry_path if entry_path.is_absolute() else (dataset_root / entry_path))
    return resolved


def _validate_classification_dir(path_obj: Path, dataset_path: str) -> Dict[str, Any]:
    """Validate classification dataset directory containing `train/` and `val/` or `valid/`.

    Args:
        path_obj (Path): Candidate root directory for classification dataset.
        dataset_path (str): Original string path for diagnostic messages.

    Returns:
        Dict[str, Any]: Validation summary dictionary.
    """
    if not path_obj.is_dir():
        return {
            "valid": False,
            "error": f"For classification, dataset must be a directory: {dataset_path}",
        }

    train_dir = path_obj / "train"
    if not train_dir.exists() or not train_dir.is_dir():
        return {"valid": False, "error": f"Missing 'train' directory in {dataset_path}"}

    val_dir = path_obj / "val"
    if not val_dir.is_dir():
        alt_valid_dir = path_obj / "valid"
        if alt_valid_dir.is_dir():
            val_dir = alt_valid_dir
        else:
            return {
                "valid": False,
                "error": f"Missing 'val' or 'valid' directory in {dataset_path}",
            }

    classes = sorted(d.name for d in train_dir.iterdir() if d.is_dir())
    return {
        "valid": True,
        "task": "classify",
        "classes": len(classes),
        "names": classes,
        "train_path": str(train_dir),
        "val_path": str(val_dir),
    }


def check_yolo_dataset(dataset_path: str, task_type: str = "detect") -> Dict[str, Any]:
    """Validate YOLO dataset integrity across detect, segment, classify, pose, and obb tasks.

    Args:
        dataset_path (str): Filepath to `dataset.yaml` or base classification directory.
        task_type (str): Computer vision task ('detect', 'segment', 'classify', 'pose', 'obb').

    Returns:
        Dict[str, Any]: Validation summary dictionary with boolean `valid` status.
    """
    if task_type not in SUPPORTED_TASKS:
        return {"valid": False, "error": f"Unsupported task_type '{task_type}'"}

    path_obj = Path(dataset_path)

    if task_type == "classify":
        return _validate_classification_dir(path_obj, dataset_path)

    if not path_obj.exists() or not path_obj.is_file():
        return {
            "valid": False,
            "error": f"YAML file not found or is not a file: {dataset_path}",
        }

    try:
        with open(dataset_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)

        if not isinstance(data, dict):
            return {"valid": False, "error": "Invalid YAML structure: expected mapping"}

        for field in ("train", "val", "nc", "names"):
            if field not in data:
                return {"valid": False, "error": f"Missing required field in YAML: {field}"}

        base_dir = path_obj.parent
        root_prefix = data.get("path")

        train_targets = _resolve_split_targets(base_dir, root_prefix, data["train"])
        if not train_targets:
            return {"valid": False, "error": "Empty or invalid 'train' split path in YAML"}
        for target in train_targets:
            if not target.exists():
                return {"valid": False, "error": f"Train path does not exist: {target}"}

        val_targets = _resolve_split_targets(base_dir, root_prefix, data["val"])
        if not val_targets:
            return {"valid": False, "error": "Empty or invalid 'val' split path in YAML"}
        for target in val_targets:
            if not target.exists():
                return {"valid": False, "error": f"Val path does not exist: {target}"}

        return {
            "valid": True,
            "task": task_type,
            "classes": data["nc"],
            "names": data["names"],
            "train_path": str(train_targets[0]) if len(train_targets) == 1 else [str(p) for p in train_targets],
            "val_path": str(val_targets[0]) if len(val_targets) == 1 else [str(p) for p in val_targets],
        }
    except Exception as exc:
        return {"valid": False, "error": str(exc)}


def parse_arguments() -> argparse.Namespace:
    """Parse command line arguments for dataset validation.

    Returns:
        argparse.Namespace: Parsed CLI arguments container.
    """
    parser = argparse.ArgumentParser(description="Validate YOLO dataset")
    parser.add_argument("--yaml", required=True, help="Path to dataset.yaml or classification dir")
    parser.add_argument(
        "--task",
        default="detect",
        choices=list(SUPPORTED_TASKS),
        help="Vision task domain",
    )
    return parser.parse_args()


def main() -> None:
    """Entrypoint function for CLI dataset validation."""
    args = parse_arguments()
    inferred_task = "classify" if Path(args.yaml).is_dir() and args.task == "detect" else args.task
    result = check_yolo_dataset(args.yaml, task_type=inferred_task)
    print(result)


__all__ = ["SUPPORTED_TASKS", "augment_dataset", "check_yolo_dataset", "parse_arguments", "main"]

if __name__ == "__main__":  # pragma: no cover
    main()
