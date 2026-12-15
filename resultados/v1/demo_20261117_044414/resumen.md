# Demo: censo de 3 nodos — caminos inducidos y no inducidos, triángulos (CPU vs GPU)

Fecha: 2026-11-17 04:44 | escala: completa | repeticiones: 5 | experimentos: real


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


## 6. Grafo real masivo: ogbn-products (OGB)

Fuente: https://ogb.stanford.edu/docs/nodeprop/#ogbn-products
Etiquetas reales del dataset; el grafo se simetriza y se eliminan lazos y aristas repetidas.

- carga cache: 1.543 s

Nodos: 2.400.608 | aristas: 61.859.012
Grado máximo: 17.481 | W = 14.325.877.518 | P caminos: 103.823 | P triángulos: 103.823 | preproceso: suma prefija 45.331 ms, orientación 7.794 s

Memoria GPU libre: 6,85 GB de 7,96 GB


### Censo completo: CPU vs GPU

| Método | Caminos | Triángulos | Censo | Solo cálculo | Preparación | Extremo a extremo | vs njit 1 hilo | vs njit N hilos | = njit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| njit 1 hilo · enumeracion | 78.447 s | 41.874 s | 120.387 s | - | 10.590 s | 130.977 s | 0,37x | 0,08x | sí |
| njit 1 hilo · combinatorio | 2.552 s | 42.180 s | 44.801 s | - | 8.046 s | 52.847 s | 1,0x | 0,21x | sí |
| njit 6 hilos · enumeracion | 12.794 s ± 265.747 ms | 8.685 s ± 245.857 ms | 21.546 s ± 361.602 ms | - | 8.076 s ± 136.984 ms | 29.622 s ± 429.996 ms | 2,1x | 0,43x | sí |
| njit 6 hilos · combinatorio | 558.412 ms ± 60.896 ms | 8.660 s ± 183.370 ms | 9.313 s ± 229.399 ms | - | 8.277 s ± 72.996 ms | 17.590 s ± 247.683 ms | 4,8x | 1,0x | sí |
| GPU · combinatorio + global / binaria + global · prep. gpu | 40.345 ms ± 0.715 ms | 208.758 ms ± 0.621 ms | 285.155 ms ± 1.051 ms | 217.210 ms ± 0.167 ms | 338.588 ms ± 11.494 ms | 623.743 ms ± 11.308 ms | 157x | 32,7x | sí |
| GPU · combinatorio + global / binaria + global · prep. cpu | 43.045 ms ± 2.332 ms | 214.199 ms ± 1.877 ms | 297.994 ms ± 6.291 ms | 222.406 ms ± 1.427 ms | 9.318 s ± 504.080 ms | 9.616 s ± 500.783 ms | 150x | 31,3x | sí |
| GPU · entrada + global / binaria + global · prep. gpu | 735.099 ms ± 1.378 ms | 211.319 ms ± 1.708 ms | 983.679 ms ± 4.224 ms | 915.613 ms ± 2.342 ms | 355.070 ms ± 28.376 ms | 1.339 s ± 25.031 ms | 45,5x | 9,5x | sí |


Top 5 caminos no inducidos (24504 patrones distintos):

| Patrón | Frecuencia | % |
|---|---:|---:|
| Books -[a]- Books -[a]- Books | 1.676.834.816 | 11,70% |
| Toys & Games -[a]- Toys & Games -[a]- Toys & Games | 1.024.667.969 | 7,15% |
| CDs & Vinyl -[a]- CDs & Vinyl -[a]- CDs & Vinyl | 805.154.732 | 5,62% |
| Sports & Outdoors -[a]- Sports & Outdoors -[a]- Sports & Outdoors | 714.749.118 | 4,99% |
| Electronics -[a]- Electronics -[a]- Electronics | 596.091.866 | 4,16% |


Top 5 caminos inducidos (24187 patrones distintos):

| Patrón | Frecuencia | % |
|---|---:|---:|
| Books -[a]- Books -[a]- Books | 1.423.315.406 | 11,42% |
| Toys & Games -[a]- Toys & Games -[a]- Toys & Games | 769.652.018 | 6,18% |
| CDs & Vinyl -[a]- CDs & Vinyl -[a]- CDs & Vinyl | 720.737.630 | 5,78% |
| Sports & Outdoors -[a]- Sports & Outdoors -[a]- Sports & Outdoors | 630.802.020 | 5,06% |
| Electronics -[a]- Electronics -[a]- Electronics | 541.585.412 | 4,35% |


Top 5 triángulos (6688 patrones distintos):

| Patrón | Frecuencia | % |
|---|---:|---:|
| Toys & Games -[a]- Toys & Games -[a]- Toys & Games -[a]- Toys & Games | 85.005.317 | 13,69% |
| Books -[a]- Books -[a]- Books -[a]- Books | 84.506.470 | 13,61% |
| CDs & Vinyl -[a]- CDs & Vinyl -[a]- CDs & Vinyl -[a]- CDs & Vinyl | 28.139.034 | 4,53% |
| Sports & Outdoors -[a]- Sports & Outdoors -[a]- Sports & Outdoors -[a]- Sports & Outdoors | 27.982.366 | 4,51% |
| Health & Personal Care -[a]- Health & Personal Care -[a]- Health & Personal Care -[a]- Health & Personal Care | 23.978.014 | 3,86% |


## 7. Resumen

Censo completo (media del censo, sin la preparación; aceleración contra el njit multihilo más rápido):

| Grafo | W | T | njit 1 hilo | njit 6 hilos | GPU censo | GPU extremo (prep. gpu) | GPU extremo (prep. cpu) | Aceleración | Config. GPU | Todos iguales |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ogbn-products | 14.325.877.518 | 621.082.120 | 44.801 s | 9.313 s | 285.155 ms | 623.743 ms | 9.616 s | 32,7x | combinatorio + global / binaria + global | sí |


![cpu_vs_gpu.png](cpu_vs_gpu.png)


Duración total de la demo: 522.960 s
