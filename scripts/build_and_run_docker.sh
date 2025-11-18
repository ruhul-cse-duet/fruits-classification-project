#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

IMAGE_NAME="${IMAGE_NAME:-fruits-classifier}"
PORT="${PORT:-8501}"

docker build -t "${IMAGE_NAME}" .
docker run --rm -p "${PORT}:8501" "${IMAGE_NAME}"

