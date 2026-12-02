#!/usr/bin/env bash
# Cross-GPU .sys release/acquire P2P ordering test across native sm_70 cubin,
# VF retargeted PTX, and VF translated cubin under LAZY and EAGER loading.
set -eu

W=$(cd "$(dirname "$0")/../.." && pwd)
. "$W/tests/gpu/env.sh"
vf_clear_settings

PROXY=${VF_PROXY:-$W/dist/lib}
OUT=${VF_OUT:-$VF_TEST_ROOT}/peer-sys-order
BIN=$OUT/peer-sys-order
CACHE_ROOT=$(mktemp -d "${TMPDIR:-/tmp}/vf-peer-sys-cache.XXXXXX")
trap 'rm -rf -- "$CACHE_ROOT"' EXIT

mkdir -p "$OUT" "$OUT/cuda-cache"
export CUDA_CACHE_PATH=${CUDA_CACHE_PATH:-$OUT/cuda-cache}
${CC:-gcc} -std=gnu11 -O2 -Wall -Wextra -Werror "$W/tests/gpu/peer-sys-order.c" -ldl -o "$BIN"

run_case() {
    name=$1
    shift
    if "$@" >"$OUT/$name.out" 2>"$OUT/$name.err"; then
        echo "PASS  $name  ($(tr '\n' ' ' < "$OUT/$name.out" | sed 's/ *$//'))"
    else
        rc=$?
        if [ "$rc" -eq 77 ]; then
            echo "SKIP  $name (< 2 P2P GPUs visible)"
            return 77
        fi
        echo "FAIL  $name (exit $rc)"
        cat "$OUT/$name.err" >&2 || true
        exit 1
    fi
}

rc=0
run_case native-sm70 "$BIN" "$W/tests/kernels/k_peer_sys.128.sm70.cubin" || rc=$?
if [ "$rc" -eq 77 ]; then
    exit 2
fi

run_case vf-ptx-lazy \
    env LD_LIBRARY_PATH="$PROXY${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
        CUDA_MODULE_LOADING=LAZY \
        VF_PROXY_CACHE="$CACHE_ROOT/ptx-lazy" \
        "$BIN" "$W/tests/kernels/k_peer_sys.135.sm75.ptx"

run_case vf-ptx-eager \
    env LD_LIBRARY_PATH="$PROXY${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
        CUDA_MODULE_LOADING=EAGER \
        VF_PROXY_CACHE="$CACHE_ROOT/ptx-eager" \
        "$BIN" "$W/tests/kernels/k_peer_sys.135.sm75.ptx"

run_case vf-cubin-lazy \
    env LD_LIBRARY_PATH="$PROXY${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
        CUDA_MODULE_LOADING=LAZY \
        VF_PROXY_CACHE="$CACHE_ROOT/cubin-lazy" \
        "$BIN" "$W/tests/kernels/k_peer_sys.135.sm75.cubin"

run_case vf-cubin-eager \
    env LD_LIBRARY_PATH="$PROXY${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
        CUDA_MODULE_LOADING=EAGER \
        VF_PROXY_CACHE="$CACHE_ROOT/cubin-eager" \
        "$BIN" "$W/tests/kernels/k_peer_sys.135.sm75.cubin"

run_case vf-ptx-nocache \
    env LD_LIBRARY_PATH="$PROXY${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
        VF_PROXY_CACHE=0 \
        "$BIN" "$W/tests/kernels/k_peer_sys.135.sm75.ptx"

run_case vf-cubin-nocache \
    env LD_LIBRARY_PATH="$PROXY${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
        VF_PROXY_CACHE=0 \
        "$BIN" "$W/tests/kernels/k_peer_sys.135.sm75.cubin"
