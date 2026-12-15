# Demo: censo de 3 nodos — caminos inducidos y no inducidos, triángulos (CPU vs GPU)

Fecha: 2026-11-17 03:08 | escala: completa | repeticiones: 5 | experimentos: real


## 0. Entorno

- python: 3.12.16

- sistema: Linux-6.6.87.2-microsoft-standard-WSL2-x86_64-with-glibc2.35

- numpy: 2.4.6

- numba: 0.68.0

- numba_cuda: 0.30.4

- pandas: 3.1.0

- cpu: Intel(R) Core(TM) i5-9400 CPU @ 2.90GHz

- hilos_numba: 6

- ram_gb: 7.7

- gpu: NVIDIA GeForce RTX 5060

- capacidad_computo: 12.0

- vram_total_gb: 7.96

- vram_libre_gb: 6.85

- cuda_driver: 13.3

- driver_nvidia: 610.88

- commit: 60431f2


## 6. Grafo real masivo: ogbn-mag (OGB)

Fuente: https://ogb.stanford.edu/docs/nodeprop/#ogbn-mag
Etiquetas reales del dataset; el grafo se simetriza y se eliminan lazos y aristas repetidas.

- carga cache: 812.054 ms

Nodos: 1.939.743 | aristas: 21.091.072
Grado máximo: 736.389 | W = 340.015.177.350 | P caminos: 1.024 | P triángulos: 4.096 | preproceso: suma prefija 51.520 ms, orientación 2.009 s

Memoria GPU libre: 6,85 GB de 7,96 GB


### Censo completo: CPU vs GPU

| Método | Caminos | Triángulos | Censo | Solo cálculo | Preparación | Extremo a extremo | vs njit 1 hilo | vs njit N hilos | = njit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| njit 1 hilo · enumeracion | 1292.656 s | 5.107 s | 1297.764 s | - | 2.705 s | 1300.469 s | 0,00x | 0,00x | sí |
| njit 1 hilo · combinatorio | 372.370 ms | 5.164 s | 5.536 s | - | 2.162 s | 7.699 s | 1,0x | 0,32x | sí |
| njit 6 hilos · enumeracion | 770.541 s ± 580.057 ms | 1.779 s ± 69.201 ms | 772.321 s ± 581.467 ms | - | 1.563 s ± 21.887 ms | 773.884 s ± 570.118 ms | 0,01x | 0,00x | sí |
| njit 6 hilos · combinatorio | 76.880 ms ± 1.538 ms | 1.693 s ± 15.049 ms | 1.770 s ± 13.903 ms | - | 1.550 s ± 28.680 ms | 3.319 s ± 38.406 ms | 3,1x | 1,0x | sí |
| GPU · combinatorio + hash / binaria + global · prep. gpu | 114.547 ms ± 1.089 ms | 19.975 ms ± 0.046 ms | 134.564 ms ± 1.109 ms | 132.588 ms ± 1.097 ms | 338.763 ms ± 11.505 ms | 473.327 ms ± 11.550 ms | 41,1x | 13,2x | sí |
| GPU · combinatorio + hash / binaria + global · prep. cpu | 115.596 ms ± 3.887 ms | 20.275 ms ± 0.390 ms | 135.913 ms ± 4.249 ms | 132.821 ms ± 3.628 ms | 1.792 s ± 236.301 ms | 1.928 s ± 240.476 ms | 40,7x | 13,0x | sí |
| GPU · entrada + hash / binaria + global · prep. gpu | 3.707 s ± 18.437 ms | 20.105 ms ± 0.277 ms | 3.728 s ± 18.572 ms | 3.725 s ± 18.627 ms | 356.689 ms ± 10.266 ms | 4.084 s ± 18.051 ms | 1,5x | 0,47x | sí |


Top 5 caminos no inducidos (11 patrones distintos):

| Patrón | Frecuencia | % |
|---|---:|---:|
| paper -[has_topic]- field_of_study -[has_topic]- paper | 333.668.762.584 | 98,13% |
| author -[writes]- paper -[writes]- author | 3.688.096.840 | 1,08% |
| author -[affiliated_with]- institution -[affiliated_with]- author | 1.488.719.241 | 0,44% |
| paper -[writes]- author -[writes]- paper | 426.419.255 | 0,13% |
| paper -[cites]- paper -[cites]- paper | 301.114.424 | 0,09% |


Top 5 caminos inducidos (11 patrones distintos):

| Patrón | Frecuencia | % |
|---|---:|---:|
| paper -[has_topic]- field_of_study -[has_topic]- paper | 333.648.460.008 | 98,16% |
| author -[writes]- paper -[writes]- author | 3.688.096.840 | 1,09% |
| author -[affiliated_with]- institution -[affiliated_with]- author | 1.488.719.241 | 0,44% |
| paper -[writes]- author -[writes]- paper | 413.710.393 | 0,12% |
| paper -[cites]- paper -[cites]- paper | 272.064.626 | 0,08% |


Top 5 triángulos (3 patrones distintos):

| Patrón | Frecuencia | % |
|---|---:|---:|
| field_of_study -[has_topic]- paper -[cites]- paper -[has_topic]- field_of_study | 20.302.576 | 47,55% |
| author -[writes]- paper -[cites]- paper -[writes]- author | 12.708.862 | 29,77% |
| paper -[cites]- paper -[cites]- paper -[cites]- paper | 9.683.266 | 22,68% |


## 7. Resumen

Censo completo (media del censo, sin la preparación; aceleración contra el njit multihilo más rápido):

| Grafo | W | T | njit 1 hilo | njit 6 hilos | GPU censo | GPU extremo (prep. gpu) | GPU extremo (prep. cpu) | Aceleración | Config. GPU | Todos iguales |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ogbn-mag | 340.015.177.350 | 42.694.704 | 5.536 s | 1.770 s | 134.564 ms | 473.327 ms | 1.928 s | 13,2x | combinatorio + hash / binaria + global | sí |


![cpu_vs_gpu.png](cpu_vs_gpu.png)


Duración total de la demo: 5253.144 s
