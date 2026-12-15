#!/usr/bin/env bash
set -euo pipefail

DESTINO="${1:-$HOME/fsm-tesis/gmatch}"
CUDA_DIR="${CUDA_DIR:-$HOME/fsm-tesis/cuda-13.4}"
COMMIT=4628e73dbcb564dba367b3f042595e71f98c9046
PY="${PY:-python}"

if [ ! -x "$CUDA_DIR/nvidia/cu13/bin/nvcc" ]; then
  "$PY" -m pip install --target "$CUDA_DIR" \
    "nvidia-cuda-nvcc==13.4.92" "nvidia-cuda-runtime==13.4.92" "nvidia-cuda-crt==13.4.92" \
    "nvidia-nvvm==13.4.92" "nvidia-cuda-cccl==13.3.5.0.6"
fi
export CUDA_HOME="$CUDA_DIR/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$PATH"
nvcc --version | tail -1

if [ ! -d "$DESTINO" ]; then
  git clone https://github.com/SJTU-Liquid/gMatch.git "$DESTINO"
fi
cd "$DESTINO"
git checkout -q "$COMMIT"
git checkout -q -- .
cd neighbor
grep -rl "ceil_div" ./*.cu ./*.h | xargs sed -i 's/\bceil_div\b/gm_ceil_div/g'
sed -i 's/static_cast<unsigned long>(total_host \* 1000)/std::to_string(total_host * 1000)/; s/static_cast<unsigned long>(total_kernel)/std::to_string(total_kernel)/' helper.h
sed -i 's/static_cast<unsigned long>(diff\.count() \* 1000)/std::to_string(diff.count() * 1000)/; s/static_cast<unsigned long>(kernel_time)/std::to_string(kernel_time)/' helper.h
mkdir -p ../bin
nvcc -std=c++17 -O3 -gencode arch=compute_120,code=sm_120 -rdc=true -DTHRUST_IGNORE_DEPRECATED_CPP_DIALECT \
  -Xcompiler -pthread,-march=native \
  graph.cu candidate.cu join_bfs.cu join_bfs_dfs.cu join_no_filtering.cu join_induced.cu main.cu \
  -o ../bin/gmatch_labeled
ls -la ../bin
echo "Listo: $DESTINO/bin/gmatch_labeled"
