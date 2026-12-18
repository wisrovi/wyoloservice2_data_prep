#!/bin/bash
# Runs pytest inside a Docker container
echo "Running tests in Docker container..."
docker run --rm -e PYTHONDONTWRITEBYTECODE=1 -v $(pwd):/app -w /app python:3.10-slim bash -c "pip install --no-cache-dir pytest pydantic wpipe pyyaml requests pillow numpy matplotlib python-docx && PYTHONPATH=/app/src:/app pytest tests/"
