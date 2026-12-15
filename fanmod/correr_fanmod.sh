#!/usr/bin/env bash
set -uo pipefail
FM="${FM:-$HOME/fsm-tesis/fanmod/fanmod_cmd}"
cd "$HOME/fsm-tesis/tesis_censo3-gpu"
if [ ! -x "$FM" ]; then
  echo "No existe $FM: corre primero fanmod/instalar_fanmod.sh y revisa que termine bien."
  exit 1
fi
mkdir -p resultados/fanmod
config_de() {
  find resultados -path "*barrido_$1*" -name mejor_config.json 2>/dev/null | sort | tail -1
}
correr() {
  local nombre=$1 clave=$2; shift 2
  local cfg
  cfg=$(config_de "$clave")
  local extra=()
  if [ -n "$cfg" ]; then extra=(--config "$cfg"); fi
  echo "=== $nombre ($(date +%H:%M)) | config: ${cfg:-argumentos del script} ==="
  python comparar_fanmod.py "$@" "${extra[@]}" --fanmod "$FM" --njit 2>&1 | grep -v NumbaPerformanceWarning | grep -v "warn(errors" | tee "resultados/fanmod/$nombre.log"
}
correr ba ba_np_n1000000 --grafo ba --generador numpy --n 1000000 --k 8 --estrategia-caminos combinatorio
correr er aleatorio_np_n100000 --grafo aleatorio --generador numpy --n 100000 --m 5000000 --estrategia-caminos combinatorio
correr k1000 completo_np_n1000 --grafo completo --generador numpy --n 1000 --estrategia-caminos combinatorio
correr livejournal com-LiveJournal --dataset livejournal --estrategia-caminos combinatorio --memoria-caminos global \
  --estrategia-tri arista --memoria-tri global --timeout 10800
correr ogbn-mag ogbn-mag --dataset ogbn-mag --estrategia-caminos combinatorio --memoria-caminos hash \
  --estrategia-tri binaria --memoria-tri global --timeout 10800
echo "Listo. Resultados en resultados/fanmod/"
