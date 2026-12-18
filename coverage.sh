#!/bin/bash
# Calculates test coverage inside a Docker container across all packages and entrypoints
echo "Calculating test coverage in Docker container..."
docker run --rm -e PYTHONDONTWRITEBYTECODE=1 -v $(pwd):/app -w /app python:3.10-slim bash -c "pip install --no-cache-dir pytest pytest-cov pydantic wpipe pyyaml requests pillow numpy matplotlib python-docx && PYTHONPATH=/app/src:/app pytest --cov=src --cov=states --cov=dto --cov=pipelines --cov=main --cov-report=term-missing tests/"
