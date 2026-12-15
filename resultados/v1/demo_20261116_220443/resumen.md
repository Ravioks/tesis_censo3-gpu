# Demo: censo de 3 nodos — caminos inducidos y no inducidos, triángulos (CPU vs GPU)

Fecha: 2026-11-16 22:04 | escala: completa | repeticiones: 5 | experimentos: escalabilidad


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

- commit: 4d86a37


## 5. Escalabilidad: tamaño, densidad y número de etiquetas

CPU = njit multihilo (6 hilos), la más rápida entre enumeración y combinatoria. GPU = configuración fija combinatorio + shared / binaria + global ('auto' o memoria no válida para un punto: se usa la primera válida entre shared, global y hash; si la estrategia no es válida, la estrategia por defecto). Media de 5 repeticiones; tiempos de censo (sin la preparación).


### Tamaño (Barabási–Albert, k fijo)

| Grafo | Aristas | W | T | Etiq. | P / PT | CPU njit | Estrategia CPU | GPU censo | GPU cálculo | Config. GPU | Aceleración | = njit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ba_np_n100000_k8_L3_E2 | 799.354 | 43.798.022 | 17.568 | 3×2 | 108 / 216 | 29.305 ms ± 14.806 ms | combinatorio | 14.669 ms ± 5.054 ms | 12.289 ms ± 5.067 ms | combinatorio + shared / binaria + global | 2,0x | sí |
| ba_np_n300000_k8_L3_E2 | 2.399.241 | 144.082.707 | 23.488 | 3×2 | 108 / 216 | 76.431 ms ± 21.010 ms | combinatorio | 6.184 ms ± 0.212 ms | 3.960 ms ± 0.053 ms | combinatorio + shared / binaria + global | 12,4x | sí |
| ba_np_n1000000_k8_L3_E2 | 7.999.103 | 525.912.965 | 30.899 | 3×2 | 108 / 216 | 307.130 ms ± 14.859 ms | combinatorio | 10.761 ms ± 0.291 ms | 8.501 ms ± 0.022 ms | combinatorio + shared / binaria + global | 28,5x | sí |
| ba_np_n3000000_k8_L3_E2 | 23.999.009 | 1.699.160.145 | 38.885 | 3×2 | 108 / 216 | 2.283 s ± 65.649 ms | combinatorio | 30.402 ms ± 0.668 ms | 27.491 ms ± 0.298 ms | combinatorio + shared / binaria + global | 75,1x | sí |


### Densidad (Erdős–Rényi, n fijo)

| Grafo | Aristas | W | T | Etiq. | P / PT | CPU njit | Estrategia CPU | GPU censo | GPU cálculo | Config. GPU | Aceleración | = njit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| aleatorio_np_n100000_m500000_L3_E2 | 500.000 | 5.002.935 | 152 | 3×2 | 108 / 216 | 19.274 ms ± 4.383 ms | combinatorio | 3.985 ms ± 0.490 ms | 1.388 ms ± 0.128 ms | combinatorio + shared / binaria + global | 4,8x | sí |
| aleatorio_np_n100000_m1000000_L3_E2 | 1.000.000 | 19.995.644 | 1.330 | 3×2 | 108 / 216 | 47.528 ms ± 4.725 ms | combinatorio | 12.828 ms ± 0.580 ms | 9.847 ms ± 0.652 ms | combinatorio + shared / binaria + global | 3,7x | sí |
| aleatorio_np_n100000_m2000000_L3_E2 | 2.000.000 | 80.003.819 | 10.754 | 3×2 | 108 / 216 | 253.923 ms ± 94.896 ms | combinatorio | 5.955 ms ± 0.576 ms | 3.249 ms ± 0.240 ms | combinatorio + shared / binaria + global | 42,6x | sí |
| aleatorio_np_n100000_m5000000_L3_E2 | 5.000.000 | 499.989.843 | 166.753 | 3×2 | 108 / 216 | 814.389 ms ± 49.048 ms | combinatorio | 13.333 ms ± 0.251 ms | 10.866 ms ± 0.170 ms | combinatorio + shared / binaria + global | 61,1x | sí |


### Número de etiquetas (Barabási–Albert fijo)

| Grafo | Aristas | W | T | Etiq. | P / PT | CPU njit | Estrategia CPU | GPU censo | GPU cálculo | Config. GPU | Aceleración | = njit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ba_np_n300000_k8_L1_E1 | 2.399.241 | 144.082.707 | 23.488 | 1×1 | 1 / 1 | 83.591 ms ± 9.752 ms | combinatorio | 12.058 ms ± 9.393 ms | 10.017 ms ± 9.457 ms | combinatorio + shared / binaria + global | 6,9x | sí |
| ba_np_n300000_k8_L2_E1 | 2.399.241 | 144.082.707 | 23.488 | 2×1 | 8 / 8 | 92.156 ms ± 14.748 ms | combinatorio | 7.539 ms ± 0.308 ms | 5.312 ms ± 0.146 ms | combinatorio + shared / binaria + global | 12,2x | sí |
| ba_np_n300000_k8_L4_E2 | 2.399.241 | 144.082.707 | 23.488 | 4×2 | 256 / 512 | 102.335 ms ± 21.673 ms | combinatorio | 11.935 ms ± 8.409 ms | 9.257 ms ± 8.442 ms | combinatorio + shared / binaria + global | 8,6x | sí |
| ba_np_n300000_k8_L8_E2 | 2.399.241 | 144.082.707 | 23.488 | 8×2 | 2.048 / 4.096 | 129.833 ms ± 22.610 ms | combinatorio | 13.959 ms ± 3.400 ms | 6.983 ms ± 2.992 ms | combinatorio + shared / binaria + global | 9,3x | sí |
| ba_np_n300000_k8_L16_E2 | 2.399.241 | 144.082.707 | 23.488 | 16×2 | 16.384 / 32.768 | 143.009 ms ± 6.257 ms | combinatorio | 45.224 ms ± 3.687 ms | 6.421 ms ± 0.343 ms | combinatorio + global / binaria + global | 3,2x | sí |
| ba_np_n300000_k8_L64_E2 | 2.399.241 | 144.082.707 | 23.488 | 64×2 | 1.048.576 / 2.097.152 | 2.320 s ± 227.055 ms | combinatorio | 1.051 s ± 74.925 ms | 36.745 ms ± 45.354 ms | combinatorio + global / binaria + global | 2,2x | sí |


## 7. Resumen


![escalabilidad_tamano.png](escalabilidad_tamano.png)


![escalabilidad_densidad.png](escalabilidad_densidad.png)


![escalabilidad_etiquetas.png](escalabilidad_etiquetas.png)


Duración total de la demo: 302.039 s
