#!/usr/bin/env bash
# Install the matching Python binding on an NX-3 or NX-5 board.
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
source "$root/utils/tools/lib/local_deps.sh"
case "${1:-}" in
    nx-3|a1000) platform=nx-3 ;;
    nx-5|c1200) platform=nx-5 ;;
    *) echo "Usage: bash init_env.sh {nx-3|nx-5|a1000|c1200} [--check]" >&2; exit 2 ;;
esac
wheel="$root/pybsnn/$platform/pybsnn-0.2.0+0.13.0-cp310-cp310-linux_aarch64.whl"
check_wheel "$platform" "$wheel"
if [[ ${2:-} == --check ]]; then exit 0; fi
if [[ $# != 1 ]]; then echo "Unexpected argument" >&2; exit 2; fi
if [[ $(uname -m) != aarch64 || $(python3 -c 'import sys; print(sys.implementation.cache_tag)') != cpython-310 ]]; then
    echo "Run on the target board with aarch64 CPython 3.10." >&2
    exit 1
fi
python3 -m pip install --no-deps --force-reinstall "$wheel"
python3 -c 'import pybsnn; print(pybsnn.__file__)'
