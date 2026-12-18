"""Declarative WPipe pipeline assembly for dataset preparation and validation."""

from pathlib import Path

from wpipe import Pipeline
from states.validate_dataset_step import validate_dataset_step

VERSION = "0.3.2"


def _default_tracking_db() -> str:
    """Return a private per-user path for the SQLite tracking database."""
    db_dir = Path.home() / ".cache" / "wyoloservice2_data_prep"
    db_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    return str(db_dir / "data_prep.db")


def build_data_prep_pipeline(
    tracking_db: str | None = None,
) -> Pipeline:
    """Instantiate and configure dataset preparation pipeline.

    Args:
        tracking_db (str): Path to SQLite tracking database. Defaults to a
            private per-user cache directory.

    Returns:
        Pipeline: Fully configured WPipe pipeline instance.
    """
    pipe = Pipeline(
        pipeline_name="data_prep_pipe",
        verbose=False,
        tracking_db=tracking_db or _default_tracking_db(),
    )
    pipe.set_steps([validate_dataset_step])
    return pipe


# Declarative pipeline singleton for WPipe architecture compliance and visualizer discovery
data_prep_pipeline: Pipeline = build_data_prep_pipeline()

__all__ = ["build_data_prep_pipeline", "data_prep_pipeline"]
