#!/usr/bin/env bash
set -euo pipefail

DESTINO="${1:-$HOME/fsm-tesis/fanmod}"
COMMIT=43d6144b1eea4b7461ec59ffdb21cf95f4790bc9
PARCHE="$(cd "$(dirname "$0")" && pwd)/fanmod_colores_conteos.patch"

sudo apt-get update
sudo apt-get install -y git g++ make wget libboost-program-options-dev
sudo apt-get install -y libwxgtk3.2-dev || sudo apt-get install -y libwxgtk3.0-gtk3-dev
sudo apt-get install -y libnauty-dev || sudo apt-get install -y libnauty2-dev || true

mkdir -p "$(dirname "$DESTINO")"
if [ ! -d "$DESTINO" ]; then
  git clone https://github.com/aanastasiou/fanmod-cmd.git "$DESTINO"
fi
cd "$DESTINO"
git checkout -q "$COMMIT"
git checkout -q -- .
git apply "$PARCHE"

if echo "#include <nauty/nauty.h>" | g++ -E -x c++ - >/dev/null 2>&1 && ls /usr/lib/x86_64-linux-gnu/libnautyL1.* >/dev/null 2>&1; then
  LIBNAUTY="-lnautyL1"
else
  make nauty
  NAUTY_DIR=$(ls -d nauty/nauty*/ | head -1)
  sed -i "s|<nauty/nauty.h>|\"${NAUTY_DIR}nauty.h\"|; s|<nauty/nautinv.h>|\"${NAUTY_DIR}nautinv.h\"|" nautyinit.h
  LIBNAUTY="${NAUTY_DIR}nautyL1.a"
fi

for f in main graph64 output random maingraph; do
  g++ -c -O3 -std=c++11 -Wno-deprecated $(wx-config --cxxflags) "$f.cpp"
done
g++ -o fanmod_cmd main.o graph64.o output.o random.o maingraph.o $LIBNAUTY $(wx-config --libs) -lboost_program_options

printf "1 2 0 1 1\n1 3 0 0 2\n2 3 1 0 1\n3 4 0 1 2\n4 5 1 0 1\n" > /tmp/fanmod_prueba.txt
./fanmod_cmd -i /tmp/fanmod_prueba.txt -o /tmp/fanmod_prueba.out -s 3 -r 0 --vertex_colors --edge_colors --no_tree_estimate
echo "Listo: $DESTINO/fanmod_cmd (la prueba debe decir: 4 subgraphs were enumerated)"
