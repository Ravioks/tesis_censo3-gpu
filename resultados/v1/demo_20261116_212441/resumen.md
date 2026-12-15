# Demo: censo de 3 nodos — caminos inducidos y no inducidos, triángulos (CPU vs GPU)

Fecha: 2026-11-16 21:24 | escala: completa | repeticiones: 5 | experimentos: real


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

- commit: 41363a6


## 6. Grafo real masivo: com-LiveJournal (SNAP)

Fuente: https://snap.stanford.edu/data/com-LiveJournal.html
Los grafos de SNAP no traen etiquetas: se asignan 5 etiquetas de nodo y 2 de arista al azar (uniformes, semilla 42).

- carga cache: 1.103 s

Nodos: 3.997.962 | aristas: 34.681.189 (coincide con SNAP)
Grado máximo: 14.815 | W = 4.255.768.195 | P caminos: 500 | P triángulos: 1.000 | preproceso: suma prefija 86.205 ms, orientación 3.802 s

Memoria GPU libre: 6,85 GB de 7,96 GB


### Censo completo: CPU vs GPU

| Método | Caminos | Triángulos | Censo | Solo cálculo | Preparación | Extremo a extremo | vs njit 1 hilo | vs njit N hilos | = njit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| njit 1 hilo · enumeracion | 19.010 s | 10.960 s | 29.978 s | - | 4.190 s | 34.169 s | 0,41x | 0,12x | sí |
| njit 1 hilo · combinatorio | 1.225 s | 10.961 s | 12.189 s | - | 2.940 s | 15.129 s | 1,0x | 0,30x | sí |
| njit 6 hilos · enumeracion | 4.790 s ± 394.998 ms | 2.823 s ± 323.610 ms | 7.616 s ± 693.890 ms | - | 3.150 s ± 134.027 ms | 10.766 s ± 813.318 ms | 1,6x | 0,48x | sí |
| njit 6 hilos · combinatorio | 374.506 ms ± 35.161 ms | 3.300 s ± 284.651 ms | 3.676 s ± 301.698 ms | - | 3.155 s ± 132.205 ms | 6.831 s ± 345.221 ms | 3,3x | 1,0x | sí |
| GPU · combinatorio + global / arista + global · prep. gpu | 16.173 ms ± 1.535 ms | 47.470 ms ± 0.523 ms | 64.630 ms ± 1.353 ms | 60.744 ms ± 1.043 ms | 245.204 ms ± 35.933 ms | 309.834 ms ± 36.498 ms | 189x | 56,9x | sí |
| GPU · combinatorio + global / arista + global · prep. cpu | 15.776 ms ± 0.600 ms | 53.189 ms ± 3.180 ms | 69.887 ms ± 3.729 ms | 65.815 ms ± 3.847 ms | 4.048 s ± 606.551 ms | 4.118 s ± 605.457 ms | 174x | 52,6x | sí |
| GPU · entrada + global / arista + global · prep. gpu | 302.268 ms ± 61.069 ms | 48.220 ms ± 1.384 ms | 351.310 ms ± 60.105 ms | 347.840 ms ± 60.229 ms | 246.723 ms ± 41.784 ms | 598.033 ms ± 99.194 ms | 34,7x | 10,5x | sí |

T = 177.820.130 | SNAP publica 177.820.130: coincide


Top 5 caminos no inducidos (275 patrones distintos):

| Patrón | Frecuencia | % |
|---|---:|---:|
| C -[a]- B -[a]- D | 18.742.639 | 0,44% |
| D -[a]- B -[b]- D | 18.737.328 | 0,44% |
| D -[a]- B -[b]- B | 18.717.391 | 0,44% |
| D -[a]- B -[b]- A | 18.716.828 | 0,44% |
| B -[a]- B -[a]- D | 18.696.737 | 0,44% |


Top 5 caminos inducidos (275 patrones distintos):

| Patrón | Frecuencia | % |
|---|---:|---:|
| C -[a]- B -[a]- D | 16.572.755 | 0,45% |
| D -[a]- B -[b]- D | 16.572.203 | 0,45% |
| D -[a]- B -[b]- A | 16.567.110 | 0,45% |
| C -[a]- B -[b]- A | 16.522.290 | 0,44% |
| C -[a]- B -[b]- D | 16.517.808 | 0,44% |


Top 5 triángulos (220 patrones distintos):

| Patrón | Frecuencia | % |
|---|---:|---:|
| B -[b]- C -[a]- B -[a]- B | 1.122.141 | 0,63% |
| B -[b]- B -[a]- C -[b]- B | 1.120.230 | 0,63% |
| B -[b]- D -[a]- B -[a]- B | 1.113.955 | 0,63% |
| B -[b]- E -[a]- B -[a]- B | 1.111.291 | 0,62% |
| B -[b]- B -[a]- D -[b]- B | 1.111.195 | 0,62% |


## 7. Resumen

Censo completo (media del censo, sin la preparación; aceleración contra el njit multihilo más rápido):

| Grafo | W | T | njit 1 hilo | njit 6 hilos | GPU censo | GPU extremo (prep. gpu) | GPU extremo (prep. cpu) | Aceleración | Config. GPU | Todos iguales |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| com-LiveJournal | 4.255.768.195 | 177.820.130 | 12.189 s | 3.676 s | 64.630 ms | 309.834 ms | 4.118 s | 56,9x | combinatorio + global / arista + global | sí |


![cpu_vs_gpu.png](cpu_vs_gpu.png)


Duración total de la demo: 191.784 s
