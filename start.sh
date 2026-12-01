#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

REQ_CHECK="import fastapi, uvicorn, httpx, dotenv, playwright, psutil, websocket, cv2, numpy, ultralytics, serial, yt_dlp"
VENV_DIR="${ROOT_DIR}/.venv"

_resolve_venv_py() {
  if [ -f "${VENV_DIR}/Scripts/python.exe" ]; then
    echo "${VENV_DIR}/Scripts/python.exe"
  elif [ -f "${VENV_DIR}/bin/python" ]; then
    echo "${VENV_DIR}/bin/python"
  fi
}

VENV_PY="$(_resolve_venv_py || true)"

if [ -z "${VENV_PY}" ]; then
  echo "===================================================================="
  echo "🚀 Creating project virtual environment (.venv)..."
  echo "===================================================================="
  if command -v py >/dev/null 2>&1; then
    py -3.14 -m venv "${VENV_DIR}" 2>/dev/null || py -3 -m venv "${VENV_DIR}" 2>/dev/null || py -m venv "${VENV_DIR}"
  elif command -v python3 >/dev/null 2>&1; then
    python3 -m venv "${VENV_DIR}"
  else
    python -m venv "${VENV_DIR}"
  fi
  VENV_PY="$(_resolve_venv_py || true)"
  if [ -z "${VENV_PY}" ]; then
    echo "❌ Virtual environment creation failed."
    exit 1
  fi
fi

# Always activate project .venv in PATH/VIRTUAL_ENV for all child processes
export VIRTUAL_ENV="${VENV_DIR}"
if [ -d "${VENV_DIR}/Scripts" ]; then
  export PATH="${VENV_DIR}/Scripts:${PATH}"
elif [ -d "${VENV_DIR}/bin" ]; then
  export PATH="${VENV_DIR}/bin:${PATH}"
fi

STAMP_FILE="${VENV_DIR}/.requirements.stamp"
REQ_HASH="$("${VENV_PY}" -c "import hashlib, pathlib; h=hashlib.sha256(); [h.update(pathlib.Path(f).read_bytes()) for f in ('requirements.txt','ai/requirements.txt') if pathlib.Path(f).exists()]; print(h.hexdigest())" 2>/dev/null || echo "")"
OLD_HASH=""
if [ -f "${STAMP_FILE}" ]; then
  OLD_HASH="$(cat "${STAMP_FILE}" 2>/dev/null || echo "")"
fi

if ! "${VENV_PY}" -c "${REQ_CHECK}" >/dev/null 2>&1 || [ -z "${REQ_HASH}" ] || [ "${REQ_HASH}" != "${OLD_HASH}" ]; then
  echo "===================================================================="
  echo "📦 Installing / syncing virtual environment dependencies..."
  echo "===================================================================="
  "${VENV_PY}" -m pip --version >/dev/null 2>&1 || "${VENV_PY}" -m ensurepip --upgrade || true
  "${VENV_PY}" -m pip install --upgrade pip setuptools wheel
  "${VENV_PY}" -m pip install -r requirements.txt
  "${VENV_PY}" -m pip install -r ai/requirements.txt
  "${VENV_PY}" -c "${REQ_CHECK}"
  if [ -n "${REQ_HASH}" ]; then
    printf '%s\n' "${REQ_HASH}" > "${STAMP_FILE}"
  fi
  echo "✅ All dependencies installed in ${VENV_DIR}."
fi

[ -f .env ] || cp .env.example .env

exec "${VENV_PY}" run.py
