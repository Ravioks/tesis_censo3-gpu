#!/usr/bin/env bash
set -uo pipefail
G2="${G2:-$HOME/fsm-tesis/g2miner/bin}"
cd "$HOME/fsm-tesis/tesis_censo3-gpu"
if [ ! -x "$G2/motif_gpu_formula" ]; then
  echo "No existe $G2/motif_gpu_formula: corre primero g2miner/instalar_g2miner.sh."
  exit 1
fi
mkdir -p resultados/g2miner
config_de() {
  find resultados -path "*barrido_$1*" -name mejor_config.json 2>/dev/null | sort | tail -1
}
correr() {
  local nombre=$1 clave=$2; shift 2
  local cfg
  cfg=$(config_de "$clave")
  local extra=()
  if [ -n "$cfg" ]; then extra=(--config "$cfg"); fi
  echo "=== $nombre ($(date +%H:%M)) | config etiquetada: ${cfg:-argumentos del script} ==="
  PYTHONUNBUFFERED=1 python comparar_g2miner.py "$@" "${extra[@]}" --cpu --hilos 6 \
    --g2miner-gpu "$G2/motif_gpu_formula" --g2miner-cpu "$G2/motif_omp_formula" 2>&1 \
    | grep --line-buffered -v NumbaPerformanceWarning | grep --line-buffered -v "warn(errors" \
    | tee "resultados/g2miner/$nombre.log"
}
correr ba ba_np_n1000000 --grafo ba --generador numpy --n 1000000 --k 8 --estrategia-caminos combinatorio
correr er aleatorio_np_n100000 --grafo aleatorio --generador numpy --n 100000 --m 5000000 --estrategia-caminos combinatorio
correr k1000 completo_np_n1000 --grafo completo --generador numpy --n 1000 --estrategia-caminos combinatorio
correr livejournal com-LiveJournal --dataset livejournal --estrategia-caminos combinatorio --memoria-caminos global \
  --estrategia-tri arista --memoria-tri global
correr ogbn-mag ogbn-mag --dataset ogbn-mag --estrategia-caminos combinatorio --memoria-caminos hash \
  --estrategia-tri binaria --memoria-tri global
correr ogbn-products ogbn-products --dataset ogbn-products --estrategia-caminos combinatorio --memoria-caminos global \
  --estrategia-tri binaria --memoria-tri global
echo "Listo. Resultados en resultados/g2miner/"
