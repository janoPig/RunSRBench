#!/usr/bin/env bash
# Safely install a specific commit of a public or private target regressor repository
# into an ephemeral runner virtualenv.
#
# For private janoPig/hroch2:
#   1. First tries to download the prebuilt `hroch2-wheel` artifact from hroch2's own
#      GitHub Actions CI run for that exact commit SHA (fast ~2s, zero source/log leakage).
#   2. Falls back to a quiet source checkout & build (redirecting compiler output to a
#      private temp log so C++ filenames and source lines are never printed in public logs).
set -euo pipefail

if [ "$#" -lt 3 ]; then
    echo "Usage: $0 <repo_url> <commit_ref> <python_bin> [rebuild_native:false|true]" >&2
    exit 2
fi

REPO_URL="$1"
COMMIT_REF="$2"
PYTHON_BIN="$3"
REBUILD_NATIVE="${4:-false}"

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

write_target_meta() {
    local resolved_sha="${1:-}"
    local meta_file
    meta_file="$(dirname "$PYTHON_BIN")/../target_meta.json"
    "$PYTHON_BIN" - "$meta_file" "$REPO_URL" "$COMMIT_REF" "$resolved_sha" <<'PYEOF'
import datetime, json, pathlib, sys
dst, repo, ref, sha = sys.argv[1:5]
payload = {
    "target_repo": repo,
    "target_ref": ref,
    "target_commit": sha or ref,
    "installed_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
}
pathlib.Path(dst).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
print(f"==> Recorded target metadata: commit={payload['target_commit'][:12]} ref={ref} -> {dst}")
PYEOF
}

if [[ "${REPO_URL,,}" == *"/hroch2"* ]]; then
    if [ -z "${HROCH2_TOKEN:-}" ]; then
        echo "ERROR: Secret HROCH2_TOKEN is not set. See README.md for setup instructions." >&2
        exit 1
    fi

    # Extract owner/repo from https://github.com/<owner>/<repo>[.git]
    REPO_SLUG="$(printf '%s' "$REPO_URL" | sed -E 's#^https?://github\.com/##; s#\.git$##')"
    API_BASE="https://api.github.com/repos/${REPO_SLUG}"

    # Resolve commit_ref (branch, tag, short or full SHA) to an exact 40-char SHA via API.
    RESOLVED_SHA=""
    COMMIT_JSON="$TMP_DIR/commit.json"
    if curl -fsSL \
        -H "Authorization: Bearer ${HROCH2_TOKEN}" \
        -H "Accept: application/vnd.github+json" \
        -H "X-GitHub-Api-Version: 2022-11-28" \
        "${API_BASE}/commits/${COMMIT_REF}" -o "$COMMIT_JSON" 2>/dev/null; then
        RESOLVED_SHA="$("$PYTHON_BIN" -c 'import json,sys; print(json.load(open(sys.argv[1]))["sha"])' "$COMMIT_JSON" 2>/dev/null || true)"
    fi

    if [ -n "$RESOLVED_SHA" ]; then
        echo "==> Target commit resolved: ${RESOLVED_SHA:0:12}"
    else
        echo "==> Target ref: ${COMMIT_REF}"
    fi

    # 1) Preferred path: install prebuilt wheel artifact from private CI (no source build or filenames in logs).
    try_install_ci_wheel() {
        if [ -z "$RESOLVED_SHA" ]; then
            echo "==> CI wheel lookup skipped: could not resolve commit SHA."
            return 1
        fi
        local runs_json="$TMP_DIR/runs.json"
        local http_code
        http_code="$(curl -sS -w '%{http_code}' \
            -H "Authorization: Bearer ${HROCH2_TOKEN}" \
            -H "Accept: application/vnd.github+json" \
            -H "X-GitHub-Api-Version: 2022-11-28" \
            "${API_BASE}/actions/runs?head_sha=${RESOLVED_SHA}&per_page=20" \
            -o "$runs_json" 2>/dev/null || echo "000")"
        if [ "$http_code" != "200" ]; then
            echo "==> CI wheel lookup failed (HTTP ${http_code}; check that HROCH2_TOKEN has Actions: Read-only permission)."
            return 1
        fi

        local artifact_url
        artifact_url="$("$PYTHON_BIN" - "$runs_json" "$HROCH2_TOKEN" <<'PYEOF'
import json, sys, urllib.request

runs = json.load(open(sys.argv[1], encoding="utf-8")).get("workflow_runs", [])
token = sys.argv[2]
headers = {
    "Authorization": f"Bearer {token}",
    "Accept": "application/vnd.github+json",
    "X-GitHub-Api-Version": "2022-11-28",
}
best = {}
for run in runs:
    if run.get("conclusion") not in (None, "success"):
        continue
    req = urllib.request.Request(run["artifacts_url"], headers=headers)
    try:
        data = json.loads(urllib.request.urlopen(req, timeout=20).read().decode("utf-8"))
    except Exception:
        continue
    for art in data.get("artifacts", []):
        name = art.get("name", "")
        if name in ("hroch2-wheel", "hroch2-linux-wheel") and not art.get("expired", False):
            best.setdefault(name, art["archive_download_url"])
    if "hroch2-wheel" in best:
        break

url = best.get("hroch2-wheel") or best.get("hroch2-linux-wheel")
if url:
    print(url)
    sys.exit(0)
sys.stderr.write(f"==> CI wheel lookup: {len(runs)} completed run(s) for commit, no hroch2-wheel/hroch2-linux-wheel artifact found.\n")
sys.exit(1)
PYEOF
)" || return 1

        if [ -z "$artifact_url" ]; then
            return 1
        fi

        echo "==> Downloading prebuilt CI wheel artifact for ${RESOLVED_SHA:0:12}..."
        local wheel_zip="$TMP_DIR/wheel.zip"
        local wheel_dir="$TMP_DIR/wheel"
        mkdir -p "$wheel_dir"
        curl -fsSL \
            -H "Authorization: Bearer ${HROCH2_TOKEN}" \
            -H "Accept: application/vnd.github+json" \
            -H "X-GitHub-Api-Version: 2022-11-28" \
            "$artifact_url" -o "$wheel_zip"
        unzip -q "$wheel_zip" -d "$wheel_dir"

        local whl_file
        whl_file="$(find "$wheel_dir" -maxdepth 2 -name 'hroch2-*.whl' | head -n 1)"
        if [ -z "$whl_file" ]; then
            return 1
        fi

        "$PYTHON_BIN" -m pip install --quiet --no-cache-dir --no-deps --force-reinstall "$whl_file"
        "$PYTHON_BIN" -c "import hroch2; print('hroch2', hroch2.__version__, 'native:', hroch2.native_version())"
        return 0
    }

    if [ "$REBUILD_NATIVE" != "true" ]; then
        if try_install_ci_wheel; then
            write_target_meta "$RESOLVED_SHA"
            exit 0
        fi
        echo "==> No compatible prebuilt CI wheel found (requires Actions: Read-only token and completed CI run); falling back to quiet source build."
    fi

    # 2) Fallback path: quiet source checkout & build (never prints C++ filenames or code to public logs).
    AUTH_B64="$(printf 'x-access-token:%s' "$HROCH2_TOKEN" | base64 | tr -d '\r\n')"
    AUTH_HEADER="AUTHORIZATION: basic ${AUTH_B64}"

    SRC_DIR="$TMP_DIR/src"
    BUILD_LOG="$TMP_DIR/native_build.log"
    mkdir -p "$SRC_DIR"
    git init -q "$SRC_DIR"
    git -C "$SRC_DIR" remote add origin "$REPO_URL"

    if GIT_TERMINAL_PROMPT=0 git -C "$SRC_DIR" \
        -c "http.https://github.com/.extraheader=${AUTH_HEADER}" \
        fetch -q --depth 1 origin "$COMMIT_REF" >/dev/null 2>&1; then
        git -C "$SRC_DIR" checkout -q --detach FETCH_HEAD >/dev/null 2>&1
    else
        GIT_TERMINAL_PROMPT=0 git -C "$SRC_DIR" \
            -c "http.https://github.com/.extraheader=${AUTH_HEADER}" \
            fetch -q --no-tags origin >/dev/null 2>&1
        git -C "$SRC_DIR" checkout -q --detach "$COMMIT_REF" >/dev/null 2>&1
    fi

    FULL_CHECKED_SHA="$(git -C "$SRC_DIR" rev-parse HEAD)"
    CHECKED_SHA="${FULL_CHECKED_SHA:0:12}"
    echo "==> Checked out source @ ${CHECKED_SHA}"

    build_native_so_quiet() {
        echo "==> Building native library quietly (compiler output suppressed for privacy)..."
        if [ -f "$SRC_DIR/.gitmodules" ]; then
            git -C "$SRC_DIR" submodule update --init --recursive --depth 1 external/unordered_dense >>"$BUILD_LOG" 2>&1 \
                || git -C "$SRC_DIR" submodule update --init --recursive external/unordered_dense >>"$BUILD_LOG" 2>&1
        fi
        if ! command -v cmake >/dev/null 2>&1 || ! command -v ninja >/dev/null 2>&1 || [ ! -d /usr/include/eigen3 ]; then
            sudo apt-get update -qq >>"$BUILD_LOG" 2>&1
            sudo apt-get install -y -qq --no-install-recommends build-essential cmake ninja-build libeigen3-dev >>"$BUILD_LOG" 2>&1
        fi
        local build_dir="$TMP_DIR/build"
        if ! cmake -S "$SRC_DIR/prototype3" -B "$build_dir" -G Ninja \
            -DCMAKE_BUILD_TYPE=Release \
            -DCMAKE_CXX_FLAGS="-Wno-free-nonheap-object" \
            -DHROCH2_BUILD_SHARED=ON >>"$BUILD_LOG" 2>&1; then
            echo "ERROR: Native CMake configure failed for commit ${CHECKED_SHA}. Inspect hroch2 private CI logs for details." >&2
            exit 1
        fi
        if ! cmake --build "$build_dir" --target hroch2 -j "$(nproc --all)" >>"$BUILD_LOG" 2>&1; then
            echo "ERROR: Native C++ build failed for commit ${CHECKED_SHA}. Inspect hroch2 private CI logs for details." >&2
            exit 1
        fi
        cp -f "$build_dir/libhroch2.so" "$SRC_DIR/python/hroch2/libhroch2.so"
    }

    if [ "$REBUILD_NATIVE" = "true" ]; then
        build_native_so_quiet
    fi

    "$PYTHON_BIN" -m pip install --quiet --no-cache-dir --no-deps --no-build-isolation "$SRC_DIR"

    if ! "$PYTHON_BIN" -c "import hroch2; print('hroch2', hroch2.__version__, 'native:', hroch2.native_version())" 2>/dev/null; then
        if [ "$REBUILD_NATIVE" != "true" ]; then
            build_native_so_quiet
            "$PYTHON_BIN" -m pip install --quiet --no-cache-dir --no-deps --no-build-isolation --force-reinstall "$SRC_DIR"
            "$PYTHON_BIN" -c "import hroch2; print('hroch2', hroch2.__version__, 'native:', hroch2.native_version())"
        else
            exit 1
        fi
    fi
    write_target_meta "$FULL_CHECKED_SHA"
else
    echo "==> Installing public repository ${REPO_URL}@${COMMIT_REF}"
    PUB_SHA="$(git ls-remote "$REPO_URL" "$COMMIT_REF" 2>/dev/null | head -n 1 | awk '{print $1}' || true)"
    "$PYTHON_BIN" -m pip install --no-cache-dir "git+${REPO_URL}@${COMMIT_REF}"
    write_target_meta "${PUB_SHA:-$COMMIT_REF}"
fi
