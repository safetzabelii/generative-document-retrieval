#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python_bin="$project_root/.venv/bin/python"
if [[ ! -x "$python_bin" ]]; then
    python_bin=python3
fi

course_data="/mnt/netstore1_datasets/IR26"
data_dir="$project_root/data/raw"
storage_dir="$project_root/artifacts"
if [[ -d "$course_data" ]]; then
    data_dir="$course_data"
fi
if [[ -d "$HOME/netstore1" ]]; then
    storage_dir="$HOME/netstore1/generative-document-retrieval"
fi
export IR_DATA_DIR="${IR_DATA_DIR:-$data_dir}"
export IR_PROJECT_STORAGE="${IR_PROJECT_STORAGE:-$storage_dir}"

if [[ "${1:-}" == tests ]]; then
    shift
    cd "$project_root"
    exec "$python_bin" -m unittest discover -s "$project_root/tests" "$@"
fi
if [[ $# == 0 ]]; then
    set -- review
fi
exec "$python_bin" -u "$project_root/scripts/run.py" "$@"
