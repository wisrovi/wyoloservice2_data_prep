"""Local offline Ollama VLM/LLM explainer with deterministic metric-based fallbacks."""

import base64
import json
import os
from typing import Any, Dict, Optional
import urllib.error
import urllib.request


def _encode_image_b64(image_path: str) -> Optional[str]:
    """Encode a local PNG/JPG image as base64."""
    if not image_path or not os.path.isfile(image_path):
        return None
    try:
        with open(image_path, "rb") as fh:
            return base64.b64encode(fh.read()).decode("ascii")
    except OSError:
        return None


def _is_valid_text(text: str, prompt: str) -> bool:
    """Reject empty, prompt-echo, or generic English caption responses."""
    cleaned = text.strip()
    if len(cleaned) < 25:
        return False
    low = cleaned.lower()
    if cleaned[:35].lower() == prompt.strip()[:35].lower():
        return False
    en_markers = ("the image shows", "this image shows", "in the image", "there is a")
    return not any(marker in low for marker in en_markers)


def _call_ollama(
    ollama_url: str,
    model_name: str,
    prompt: str,
    image_b64: Optional[str] = None,
    timeout_seconds: int = 20,
    num_predict: int = 180,
) -> Optional[str]:
    """Invoke Ollama /api/generate endpoint and return validated text or None."""
    payload: Dict[str, Any] = {
        "model": model_name,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.2, "num_predict": num_predict},
    }
    if image_b64:
        payload["images"] = [image_b64]

    req = urllib.request.Request(
        f"{ollama_url.rstrip('/')}/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
            parsed = json.loads(resp.read().decode("utf-8"))
            text = str(parsed.get("response", "")).strip()
            return text if _is_valid_text(text, prompt) else None
    except (urllib.error.URLError, TimeoutError, ValueError, OSError):
        return None


def describe_chart_with_vlm(
    image_path: str,
    prompt: str,
    fallback_text: str,
    ollama_url: str,
    ollama_model: str,
    enable_llm: bool = True,
) -> str:
    """Interpret a generated EDA chart using Ollama VLM, falling back cleanly if offline."""
    if not enable_llm:
        return fallback_text
    encoded = _encode_image_b64(image_path)
    if not encoded:
        return fallback_text
    result = _call_ollama(ollama_url, ollama_model, prompt, image_b64=encoded, num_predict=160)
    return f"{fallback_text} Observacion VLM: {result}".strip() if result else fallback_text


def summarize_eda_with_llm(
    prompt: str,
    fallback_text: str,
    ollama_url: str,
    ollama_model: str,
    enable_llm: bool = True,
) -> str:
    """Generate executive EDA synthesis via Ollama LLM, falling back deterministically."""
    if not enable_llm:
        return fallback_text
    result = _call_ollama(ollama_url, ollama_model, prompt, image_b64=None, num_predict=240)
    return f"{fallback_text} {result}".strip() if result else fallback_text
