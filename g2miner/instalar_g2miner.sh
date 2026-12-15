#!/usr/bin/env bash
set -euo pipefail

DESTINO="${1:-$HOME/fsm-tesis/g2miner}"
CUDA_DIR="${CUDA_DIR:-$HOME/fsm-tesis/cuda-13.4}"
COMMIT=2a76e3f612e40e46a821d603ca11d10fcbc63ddd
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
  git clone https://github.com/chenxuhao/GraphMiner.git "$DESTINO"
fi
cd "$DESTINO"
git checkout -q "$COMMIT"
git checkout -q -- .
sed -i '/memoryClockRate/d' include/cutil_subset.h
mkdir -p bin obj

cd src/motif
for f in VertexSet graph pattern; do
  g++ -std=c++17 -O3 -fopenmp -I../../include -c "../common/$f.cc" -o "../../obj/$f.o"
done
g++ -std=c++17 -O3 -fopenmp -I../../include -c main.cc -o ../../obj/main.o
g++ -std=c++17 -O3 -fopenmp -march=native -I../../include -I./cpu_kernels -c omp_formula.cc -o ../../obj/omp_formula.o
g++ -fopenmp ../../obj/VertexSet.o ../../obj/graph.o ../../obj/pattern.o ../../obj/omp_formula.o ../../obj/main.o \
  -o ../../bin/motif_omp_formula
nvcc -std=c++17 -O3 -gencode arch=compute_120,code=sm_120 -I../../include -I./gpu_kernels \
  -Xcompiler -fopenmp -c gpu_formula.cu -o ../../obj/gpu_formula.o
nvcc -gencode arch=compute_120,code=sm_120 -Xcompiler -fopenmp \
  ../../obj/VertexSet.o ../../obj/graph.o ../../obj/pattern.o ../../obj/gpu_formula.o ../../obj/main.o \
  -o ../../bin/motif_gpu_formula -lgomp

ls -la "$DESTINO/bin"
echo "Listo: $DESTINO/bin/motif_gpu_formula y $DESTINO/bin/motif_omp_formula"
