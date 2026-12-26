#!/usr/bin/env bash
# Safely install a specific commit of a public or private target regressor repository
# into an ephemeral runner virtualenv without leaking tokens or caching private sources.
set -euo pipefail

if [ "$#" -lt 3 ]; then
    echo "Usage: $0 <repo_url> <commit_ref> <python_bin> [rebuild_native:true|false]" >&2
    exit 2
fi

REPO_URL="$1"
COMMIT_REF="$2"
PYTHON_BIN="$3"
REBUILD_NATIVE="${4:-true}"

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

# Private hroch2 repository uses HROCH2_TOKEN via git extraheader (never embedded in URLs/config).
if [[ "${REPO_URL,,}" == *"/hroch2"* ]]; then
    if [ -z "${HROCH2_TOKEN:-}" ]; then
        echo "ERROR: Secret HROCH2_TOKEN is not set. Create a Fine-grained read-only PAT for janoPig/hroch2 and add it as repository secret HROCH2_TOKEN (see README.md)." >&2
        exit 1
    fi

    AUTH_B64="$(printf 'x-access-token:%s' "$HROCH2_TOKEN" | base64 | tr -d '\r\n')"
    AUTH_HEADER="AUTHORIZATION: basic ${AUTH_B64}"

    SRC_DIR="$TMP_DIR/hroch2"
    mkdir -p "$SRC_DIR"
    git init -q "$SRC_DIR"
    git -C "$SRC_DIR" remote add origin "$REPO_URL"

    echo "==> Fetching commit '${COMMIT_REF}' from ${REPO_URL}"
    if GIT_TERMINAL_PROMPT=0 git -C "$SRC_DIR" \
        -c "http.https://github.com/.extraheader=${AUTH_HEADER}" \
        fetch -q --depth 1 origin "$COMMIT_REF" 2>/dev/null; then
        git -C "$SRC_DIR" checkout -q --detach FETCH_HEAD
    else
        # Fallback for short commit SHAs or non-advertised commit hashes.
        GIT_TERMINAL_PROMPT=0 git -C "$SRC_DIR" \
            -c "http.https://github.com/.extraheader=${AUTH_HEADER}" \
            fetch -q --no-tags origin
        git -C "$SRC_DIR" checkout -q --detach "$COMMIT_REF"
    fi

    RESOLVED_SHA="$(git -C "$SRC_DIR" rev-parse --short=12 HEAD)"
    echo "==> Checked out hroch2 @ ${RESOLVED_SHA}"

    build_native_so() {
        echo "==> Building libhroch2.so from source (${RESOLVED_SHA})..."
        if [ -f "$SRC_DIR/.gitmodules" ]; then
            git -C "$SRC_DIR" submodule update --init --recursive --depth 1 external/unordered_dense \
                || git -C "$SRC_DIR" submodule update --init --recursive external/unordered_dense
        fi
        if ! command -v cmake >/dev/null 2>&1 || ! command -v ninja >/dev/null 2>&1 || [ ! -d /usr/include/eigen3 ]; then
            sudo apt-get update -qq
            sudo apt-get install -y -qq --no-install-recommends build-essential cmake ninja-build libeigen3-dev
        fi
        BUILD_DIR="$TMP_DIR/build"
        cmake -S "$SRC_DIR/prototype3" -B "$BUILD_DIR" -G Ninja \
            -DCMAKE_BUILD_TYPE=Release \
            -DCMAKE_CXX_FLAGS="-Wno-free-nonheap-object" \
            -DHROCH2_BUILD_SHARED=ON
        cmake --build "$BUILD_DIR" --target hroch2 -j "$(nproc)"
        cp -f "$BUILD_DIR/libhroch2.so" "$SRC_DIR/python/hroch2/libhroch2.so"
        ldd "$SRC_DIR/python/hroch2/libhroch2.so"
    }

    if [ "$REBUILD_NATIVE" = "true" ]; then
        build_native_so
    fi

    "$PYTHON_BIN" -m pip install --no-cache-dir --no-deps --no-build-isolation "$SRC_DIR"

    if ! "$PYTHON_BIN" -c "import hroch2; print('hroch2', hroch2.__version__, 'native:', hroch2.native_version())"; then
        if [ "$REBUILD_NATIVE" != "true" ]; then
            echo "==> Prebuilt libhroch2.so incompatible with runner; falling back to source build..."
            build_native_so
            "$PYTHON_BIN" -m pip install --no-cache-dir --no-deps --no-build-isolation --force-reinstall "$SRC_DIR"
            "$PYTHON_BIN" -c "import hroch2; print('hroch2', hroch2.__version__, 'native:', hroch2.native_version())"
        else
            exit 1
        fi
    fi
else
    echo "==> Installing public repository ${REPO_URL}@${COMMIT_REF}"
    "$PYTHON_BIN" -m pip install --no-cache-dir "git+${REPO_URL}@${COMMIT_REF}"
fi
