#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
venv_python="$project_root/.venv/bin/python"
cuda=false

case "${1:-}" in
    "") ;;
    --cuda) cuda=true ;;
    -h|--help)
        printf '%s\n' 'Usage: ./install.sh [--cuda]' \
            'Default: install CPU analysis dependencies into .venv.' \
            '--cuda: also install the recorded CUDA 12.6 neural retrieval environment.'
        exit 0 ;;
    *) printf 'Unknown option: %s\nRun ./install.sh --help.\n' "$1" >&2; exit 2 ;;
esac
if (( $# > 1 )); then
    printf '%s\n' 'Run ./install.sh --help for usage.' >&2
    exit 2
fi
if "$cuda" && [[ "$(uname -s)" != Linux ]]; then
    printf '%s\n' 'Use --cuda on the Linux GPU server. Run ./install.sh for CPU analysis.' >&2
    exit 2
fi

if [[ ! -x "$venv_python" ]]; then
    python_bin=python3
    if command -v python3.12 >/dev/null 2>&1; then
        python_bin=python3.12
    fi
    "${IR_PYTHON_BIN:-$python_bin}" -m venv "$project_root/.venv"
fi

if "$cuda"; then
    "$venv_python" -m pip install 'torch==2.14.0+cu126' --index-url https://download.pytorch.org/whl/cu126
    "$venv_python" -m pip install -r "$project_root/requirements.txt" \
        -r "$project_root/config/requirements-semantic.txt"
else
    "$venv_python" -m pip install 'numpy==2.5.5'
fi

"$venv_python" -m pip check
printf '%s\n' 'Setup complete. Run ./run.sh or ./run.sh --help.'
