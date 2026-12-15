# Demo: censo de 3 nodos — caminos inducidos y no inducidos, triángulos (CPU vs GPU)

Fecha: 2026-11-17 00:41 | escala: completa | repeticiones: 5 | experimentos: escalabilidad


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
| ba_np_n100000_k8_L3_E2 | 799.354 | 43.798.022 | 17.568 | 3×2 | 108 / 216 | 18.789 ms ± 0.705 ms | combinatorio | 17.563 ms ± 6.627 ms | 15.099 ms ± 6.510 ms | combinatorio + shared / binaria + global | 1,1x | sí |
| ba_np_n300000_k8_L3_E2 | 2.399.241 | 144.082.707 | 23.488 | 3×2 | 108 / 216 | 77.021 ms ± 15.127 ms | combinatorio | 28.637 ms ± 0.501 ms | 26.168 ms ± 0.459 ms | combinatorio + shared / binaria + global | 2,7x | sí |
| ba_np_n1000000_k8_L3_E2 | 7.999.103 | 525.912.965 | 30.899 | 3×2 | 108 / 216 | 318.792 ms ± 29.792 ms | combinatorio | 13.195 ms ± 0.247 ms | 11.069 ms ± 0.066 ms | combinatorio + shared / binaria + global | 24,2x | sí |
| ba_np_n3000000_k8_L3_E2 | 23.999.009 | 1.699.160.145 | 38.885 | 3×2 | 108 / 216 | 1.401 s ± 76.482 ms | combinatorio | 27.606 ms ± 0.299 ms | 25.452 ms ± 0.029 ms | combinatorio + shared / binaria + global | 50,8x | sí |


### Densidad (Erdős–Rényi, n fijo)

| Grafo | Aristas | W | T | Etiq. | P / PT | CPU njit | Estrategia CPU | GPU censo | GPU cálculo | Config. GPU | Aceleración | = njit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| aleatorio_np_n100000_m500000_L3_E2 | 500.000 | 5.002.935 | 152 | 3×2 | 108 / 216 | 9.393 ms ± 0.235 ms | combinatorio | 3.262 ms ± 0.222 ms | 1.166 ms ± 0.122 ms | combinatorio + shared / binaria + global | 2,9x | sí |
| aleatorio_np_n100000_m1000000_L3_E2 | 1.000.000 | 19.995.644 | 1.330 | 3×2 | 108 / 216 | 51.846 ms ± 50.016 ms | combinatorio | 10.354 ms ± 0.836 ms | 8.125 ms ± 0.511 ms | combinatorio + shared / binaria + global | 5,0x | sí |
| aleatorio_np_n100000_m2000000_L3_E2 | 2.000.000 | 80.003.819 | 10.754 | 3×2 | 108 / 216 | 100.875 ms ± 21.693 ms | combinatorio | 15.170 ms ± 0.882 ms | 12.289 ms ± 0.166 ms | combinatorio + shared / binaria + global | 6,6x | sí |
| aleatorio_np_n100000_m5000000_L3_E2 | 5.000.000 | 499.989.843 | 166.753 | 3×2 | 108 / 216 | 884.290 ms ± 85.946 ms | combinatorio | 12.559 ms ± 0.474 ms | 10.492 ms ± 0.341 ms | combinatorio + shared / binaria + global | 70,4x | sí |


### Número de etiquetas (Barabási–Albert fijo)

| Grafo | Aristas | W | T | Etiq. | P / PT | CPU njit | Estrategia CPU | GPU censo | GPU cálculo | Config. GPU | Aceleración | = njit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ba_np_n300000_k8_L1_E1 | 2.399.241 | 144.082.707 | 23.488 | 1×1 | 1 / 1 | 199.894 ms ± 39.683 ms | combinatorio | 29.498 ms ± 0.421 ms | 27.185 ms ± 0.333 ms | combinatorio + shared / binaria + global | 6,8x | sí |
| ba_np_n300000_k8_L2_E1 | 2.399.241 | 144.082.707 | 23.488 | 2×1 | 8 / 8 | 183.157 ms ± 40.027 ms | combinatorio | 6.197 ms ± 0.281 ms | 4.119 ms ± 0.122 ms | combinatorio + shared / binaria + global | 29,6x | sí |
| ba_np_n300000_k8_L4_E2 | 2.399.241 | 144.082.707 | 23.488 | 4×2 | 256 / 512 | 126.859 ms ± 43.601 ms | combinatorio | 7.437 ms ± 0.110 ms | 4.934 ms ± 0.053 ms | combinatorio + shared / binaria + global | 17,1x | sí |
| ba_np_n300000_k8_L8_E2 | 2.399.241 | 144.082.707 | 23.488 | 8×2 | 2.048 / 4.096 | 119.959 ms ± 30.659 ms | combinatorio | 10.209 ms ± 0.293 ms | 4.094 ms ± 0.037 ms | combinatorio + shared / binaria + global | 11,7x | sí |
| ba_np_n300000_k8_L16_E2 | 2.399.241 | 144.082.707 | 23.488 | 16×2 | 16.384 / 32.768 | 180.144 ms ± 74.303 ms | combinatorio | 41.133 ms ± 1.279 ms | 5.926 ms ± 0.099 ms | combinatorio + global / binaria + global | 4,4x | sí |
| ba_np_n300000_k8_L64_E2 | 2.399.241 | 144.082.707 | 23.488 | 64×2 | 1.048.576 / 2.097.152 | 2.001 s ± 254.500 ms | combinatorio | 926.644 ms ± 57.381 ms | 26.998 ms ± 29.401 ms | combinatorio + global / binaria + global | 2,2x | sí |


## 7. Resumen


![escalabilidad_tamano.png](escalabilidad_tamano.png)


![escalabilidad_densidad.png](escalabilidad_densidad.png)


![escalabilidad_etiquetas.png](escalabilidad_etiquetas.png)


Duración total de la demo: 264.613 s
