#!/usr/bin/env bash
# Run selected Pandera nox test sessions sequentially on a single macOS runner.
#
# Used by:
#   - `unit-tests-macos` in `.github/workflows/ci-tests.yml` (PR smoke job)
#   - `.github/workflows/ci-macos.yml` (slim main/release/nightly coverage)
#
# Environment variables:
#   PYTHON_VERSION       Python version for nox sessions (default: 3.11)
#   PANDAS_VERSION       Pandas version for pandas/supplemental sessions (default: 3.0.0)
#   PYDANTIC_VERSION     Pydantic version for pandas/supplemental/polars (default: 2.12.3)
#   POLARS_VERSION       Polars version for the polars session (default: 1.42.1)
#   DATAFRAME_PANDAS     Pandas version for dataframe-extras sessions (default: 2.3.3)
#   RUN_BASE             "true" to run tests/base + tests/cli (default: false)
#   RUN_PANDAS           "true" to run extra='pandas' (default: false)
#   SUPPLEMENTAL_EXTRAS  JSON array of supplemental extras (default: [])
#   DATAFRAME_EXTRAS     JSON array of dataframe extras (default: [])
#   SKIP_PYSPARK         "true" to skip pyspark in PR smoke runs (default: true)
#   DRY_RUN              "true" to print sessions without executing nox (default: false)

set -euo pipefail

PYTHON_VERSION="${PYTHON_VERSION:-3.11}"
PANDAS_VERSION="${PANDAS_VERSION:-3.0.0}"
PYDANTIC_VERSION="${PYDANTIC_VERSION:-2.12.3}"
POLARS_VERSION="${POLARS_VERSION:-1.42.1}"
DATAFRAME_PANDAS="${DATAFRAME_PANDAS:-2.3.3}"
RUN_BASE="${RUN_BASE:-false}"
RUN_PANDAS="${RUN_PANDAS:-false}"
SUPPLEMENTAL_EXTRAS="${SUPPLEMENTAL_EXTRAS:-[]}"
DATAFRAME_EXTRAS="${DATAFRAME_EXTRAS:-[]}"
SKIP_PYSPARK="${SKIP_PYSPARK:-true}"
DRY_RUN="${DRY_RUN:-false}"

is_true() { [[ "${1:-false}" == "true" ]]; }

parse_json_array() {
    python3 -c '
import json, sys
items = json.loads(sys.argv[1])
if not isinstance(items, list):
    raise SystemExit(f"Expected JSON list, got {type(items).__name__}")
for item in items:
    print(item)
' "$1"
}

sessions=()

if is_true "${RUN_BASE}"; then
    sessions+=("tests-${PYTHON_VERSION}(extra=None, pandas=None, pydantic=None, polars=None)")
fi

if is_true "${RUN_PANDAS}"; then
    sessions+=("tests-${PYTHON_VERSION}(extra='pandas', pandas='${PANDAS_VERSION}', pydantic='${PYDANTIC_VERSION}', polars=None)")
fi

while IFS= read -r extra; do
    [[ -z "${extra}" ]] && continue
    sessions+=("tests-${PYTHON_VERSION}(extra='${extra}', pandas='${PANDAS_VERSION}', pydantic='${PYDANTIC_VERSION}', polars=None)")
done <<< "$(parse_json_array "${SUPPLEMENTAL_EXTRAS}")"

while IFS= read -r extra; do
    [[ -z "${extra}" ]] && continue
    if [[ "${extra}" == "pyspark" ]] && is_true "${SKIP_PYSPARK}"; then
        echo "Skipping pyspark in PR macOS smoke job (covered on ubuntu-latest and in ci-macos.yml)."
        continue
    fi
    if [[ "${extra}" == "polars" ]]; then
        sessions+=("tests-${PYTHON_VERSION}(extra='polars', pandas='${DATAFRAME_PANDAS}', pydantic='${PYDANTIC_VERSION}', polars='${POLARS_VERSION}')")
    else
        sessions+=("tests-${PYTHON_VERSION}(extra='${extra}', pandas='${DATAFRAME_PANDAS}', pydantic=None, polars=None)")
    fi
done <<< "$(parse_json_array "${DATAFRAME_EXTRAS}")"

if [[ ${#sessions[@]} -eq 0 ]]; then
    echo "No macOS smoke sessions selected; nothing to run."
    exit 0
fi

echo "Selected ${#sessions[@]} macOS nox session(s):"
for s in "${sessions[@]}"; do
    echo "  - ${s}"
done

if is_true "${DRY_RUN}"; then
    exit 0
fi

failed_sessions=()
for s in "${sessions[@]}"; do
    echo "::group::macOS: ${s}"
    if ! nox -v -db uv --non-interactive --session "${s}"; then
        failed_sessions+=("${s}")
        echo "::error::macOS nox session failed: ${s}"
    fi
    # Reclaim disk space between sessions; uv keeps wheels in ~/.cache/uv.
    rm -rf .nox
    echo "::endgroup::"
done

if [[ ${#failed_sessions[@]} -gt 0 ]]; then
    echo "Failed macOS nox sessions (${#failed_sessions[@]}/${#sessions[@]}):" >&2
    for s in "${failed_sessions[@]}"; do
        echo "  - ${s}" >&2
    done
    exit 1
fi
