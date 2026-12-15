#!/usr/bin/env bash
set -uo pipefail
GM="${GM:-$HOME/fsm-tesis/gmatch/bin/gmatch_labeled}"
cd "$HOME/fsm-tesis/tesis_censo3-gpu"
if [ ! -x "$GM" ]; then
  echo "No existe $GM: corre primero gmatch/instalar_gmatch.sh."
  exit 1
fi
mkdir -p resultados/gmatch
correr() {
  local nombre=$1; shift
  echo "=== $nombre ($(date +%H:%M)) ==="
  PYTHONUNBUFFERED=1 python comparar_gmatch.py "$@" --gmatch "$GM" 2>&1 \
    | grep --line-buffered -v NumbaPerformanceWarning | grep --line-buffered -v "warn(errors" \
    | tee "resultados/gmatch/$nombre.log"
}
correr ba --grafo ba --generador numpy --n 1000000 --k 8
correr er --grafo aleatorio --generador numpy --n 100000 --m 5000000
correr k1000 --grafo completo --generador numpy --n 1000
correr livejournal --dataset livejournal
correr ogbn-mag --dataset ogbn-mag
echo "Listo. Resultados en resultados/gmatch/"
