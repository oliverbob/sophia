#!/usr/bin/env bash
# Engine wave gate: cargo check + CUDA kernel build with ptxas spill check.
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$HOME/.cargo/bin:$PATH"

cargo check --workspace

cmake -S engine-kernels -B engine-kernels/build -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build engine-kernels/build -j >/dev/null

# ptxas spill gate: no local-memory spills in any kernel object.
if command -v nvcc >/dev/null 2>&1; then
    for cu in engine-kernels/src/*.cu; do
        nvcc -arch=sm_89 -std=c++20 -Iengine-kernels/include \
            -Iengine-kernels/src -Xptxas -v -c "$cu" -o /dev/null 2>&1 \
            | grep -E "spill (stores|loads)" | grep -v "0 bytes" && {
            echo "check.sh: ptxas spills in $cu" >&2; exit 1;
        } || true
    done
fi
echo "check.sh: OK"
