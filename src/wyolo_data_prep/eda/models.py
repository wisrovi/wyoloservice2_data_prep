"""Pydantic models for corporate EDA configuration and WPipe step input."""

import os
from typing import Optional
from pydantic import BaseModel, ConfigDict, Field


class EdaConfig(BaseModel):
    """Configuration for corporate dataset EDA generation.

    Attributes:
        dataset_path: Path to YOLO YAML manifest or classification root directory.
        task_type: Vision task ('detect', 'segment', 'classify', 'pose', 'obb').
        report_dir: Output directory where eda.docx, eda.pdf, eda.html, and eda.json are written.
        sample_limit: Maximum number of images sampled for visual/PCA/t-SNE descriptors.
        seed: Random seed for deterministic sampling and t-SNE initialization.
        ollama_url: Local Ollama endpoint URL for Air-Gapped VLM/LLM explanations.
        ollama_model: Ollama model name (default 'moondream').
        enable_llm: Whether to query Ollama for chart and executive explanations.
        bg_image_path: Optional path to corporate intermediate page background image.
        cover_image_path: Optional path to corporate cover background image.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)
    dataset_path: str = Field(..., description="Path to dataset YAML or root directory")
    task_type: str = Field(default="detect", description="Vision task domain")
    report_dir: str = Field(default="./report", description="Output directory for EDA artifacts")
    sample_limit: int = Field(default=120, ge=10, le=500, description="Max visual sample size")
    seed: int = Field(default=42, description="Deterministic seed")
    ollama_url: str = Field(
        default_factory=lambda: os.getenv(
            "OLLAMA_URL", "http://ollama-svc.train-service.svc.cluster.local:11434"
        ),
        description="Ollama API base URL",
    )
    ollama_model: str = Field(
        default_factory=lambda: os.getenv("OLLAMA_MODEL", "moondream"),
        description="Ollama VLM/LLM model identifier",
    )
    enable_llm: bool = Field(default=True, description="Enable Ollama VLM/LLM explanations")
    language: str = Field(default="es", description="Report language ('es' or 'en')")
    previous_eda_path: Optional[str] = Field(default=None, description="Optional prior eda.json for delta comparison")
    trace_url: str = Field(default="https://neuralforge.wisrovi.dev/", description="URL encoded in traceability QR")
    bg_image_path: Optional[str] = Field(default=None, description="Corporate header background path")
    cover_image_path: Optional[str] = Field(default=None, description="Corporate cover image path")
    template_docx_path: Optional[str] = Field(default=None, description="Official corporate Word template path")


class EdaStepInput(BaseModel):
    """WPipe step input payload for corporate EDA execution."""

    model_config = ConfigDict(arbitrary_types_allowed=True)
    dataset_path: str = Field(..., description="Path to dataset YAML or folder")
    task_type: str = Field(default="detect", description="Vision task domain")
    report_dir: str = Field(default="./report", description="Output directory for EDA artifacts")
    enable_eda: bool = Field(default=True, description="Toggle corporate EDA generation")
    enable_llm: bool = Field(default=True, description="Enable Ollama VLM/LLM explanations")
    language: str = Field(default="es", description="Report language ('es' or 'en')")
    bg_image_path: Optional[str] = Field(default=None, description="Corporate header background path")
    cover_image_path: Optional[str] = Field(default=None, description="Corporate cover image path")
    template_docx_path: Optional[str] = Field(default=None, description="Official corporate Word template path")
