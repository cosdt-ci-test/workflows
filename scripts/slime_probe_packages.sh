#!/usr/bin/env bash
# Package source selection for the temporary CPU experiment only.
set -euo pipefail

note() {
    printf '%s\n' "$*" | tee -a "$PROBE_LOGS/package-sources.log" >&2
}

if [[ "$1" == quick-install ]]; then
    # Only modify the two generated CI scripts in this Pod. Keep direct wheel
    # URLs, checksums, upstream extra indexes and non-install commands intact.
    export PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.org/simple}"
    for script in scripts/quick_install.ci-a3.sh scripts/install_slime.ci.sh; do
        grep -Eq '^[[:space:]]*(python3? -m )?pip install[[:space:]]' "$script"
        sed -i -E 's/^([[:space:]]*)((python3? -m )?pip install[[:space:]])/\1bash "$PROBE_PACKAGES" \2/' "$script"
    done
    exec bash scripts/quick_install.ci-a3.sh
fi

# Keep the Runner's proxy and CA settings. A successful request through the
# default route alone does not establish a Squid cache hit.
log=$(mktemp "$DOC_TEST_TMP/package.XXXXXXXX")
trap 'rm -f -- "$log"' EXIT
source_error='CondaHTTPError|UnavailableInvalidChannel|PackagesNotFoundError|CondaSSLError|ProxyError|ConnectionError|HTTP error|HTTP 429|Too Many Requests'
source_error+='|timed out|TimeoutError|Connection (reset|refused|aborted)|Temporary failure in name resolution|Could not fetch URL|Max retries exceeded|No matching distribution found'

attempt() {
    local label=$1
    shift
    note "$label: trying"
    if "$@" 2>&1 | tee "$log"; then
        note "$label: succeeded"
        return 0
    else
        local -a status=("${PIPESTATUS[@]}")
        if (( status[1] )); then exit "${status[1]}"; fi
        local rc=${status[0]}
        note "$label: failed (exit $rc)"
        # Never hide a build, integrity, dependency resolution or disk error.
        if grep -Eiq 'No space left on device|Disk quota exceeded|ChecksumMismatchError|CondaVerificationError|DO NOT MATCH THE HASHES|ResolutionImpossible|failed building wheel' "$log"; then
            if [[ "$label" == conda/offline ]]; then tail -n 12 "$log" >&2; fi
            exit "$rc"
        fi
        if [[ "$label" != conda/offline ]] && ! grep -Eiq "$source_error" "$log"; then
            exit "$rc"
        fi
        return "$rc"
    fi
}

if [[ "$1" == conda ]]; then
    shift
    if [[ -n "${HTTPS_PROXY:-${https_proxy:-}}" ]]; then
        note "Runner HTTPS proxy configured (cache hit unknown)"
    else
        note "No HTTPS proxy variable detected"
    fi
    export CONDA_REMOTE_MAX_RETRIES=1
    # Use a private writable cache first, retaining Pod-local package caches.
    IFS=: read -ra inherited <<< "${CONDA_PKGS_DIRS:-}"
    export CONDA_PKGS_DIRS="$DOC_TEST_TMP/conda-pkgs:/workspace/miniforge/pkgs"
    for dir in "${inherited[@]}"; do
        if [[ "$dir" == /tmp/* && -d "$dir" ]]; then
            CONDA_PKGS_DIRS+=":$dir"
        fi
    done
    # Keep the same Python/pip specs. Never retry the entire Slime installer.
    conda_cmd=("${CONDA_EXE:-conda}" "$@" --override-channels)
    if attempt conda/offline "${conda_cmd[@]}" -c conda-forge --offline > /dev/null; then
        exit 0
    fi
    if attempt conda/cluster "${conda_cmd[@]}" -c conda-forge; then
        exit 0
    else
        rc=$?
    fi
    read -ra mirrors <<< "${PROBE_CONDA_MIRRORS:?}"
    for channel in "${mirrors[@]}"; do
        host=${channel#https://}
        if attempt "conda/${host%%/*}" "${conda_cmd[@]}" -c "$channel"; then
            exit 0
        else
            rc=$?
        fi
    done
    exit "$rc"
fi

# pip's normal cache and the Runner's PyPI route get the first attempt.
# Retry only the failed command, against the existing Huawei Cloud mirror.
if attempt pip/cluster "$@"; then
    exit 0
else
    rc=$?
fi
if [[ "${PIP_INDEX_URL:-}" == "$PROBE_PIP_MIRROR" ]]; then
    exit "$rc"
fi
export PIP_INDEX_URL="$PROBE_PIP_MIRROR"
attempt pip/mirror "$@"
