# Demo: censo de 3 nodos — caminos inducidos y no inducidos, triángulos (CPU vs GPU)

Fecha: 2026-11-16 21:28 | escala: completa | repeticiones: 5 | experimentos: validacion, barrido, cpu_gpu, escalabilidad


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


## 1. Validación de correctitud

Referencia: censo en Python (oráculo), validado contra fuerza bruta sobre cada trío de nodos en los tests.
Por grafo: exploración = centro; njit (enumeración y combinatoria, 1 hilo y multihilo) = referencia; todas las configuraciones GPU de caminos (estrategia × memoria) y de triángulos = referencia; censo completo GPU = referencia; IDs de cada camino emitidos por la GPU = conjunto de la CPU.


[ERROR] validacion: ValueError: Demasiadas etiquetas para el histograma denso de la CPU
(se continúa con el siguiente experimento)


## 3. Barrido de configuraciones GPU: estrategia × memoria × bloque

Cada configuración: 1 ejecución de calentamiento (incluye la compilación JIT) y 5 medidas; media ± desviación. Bloques probados: [128, 256, 512]. Cada resultado se compara con la CPU compilada (njit). La mejor configuración (menor tiempo total medio) se usa en los experimentos 4 y 5.
Las tablas completas quedan en resumen.md; en la consola se muestra el avance y la mejor configuración.


### ba_np_n1000000_k8_L3_E2: 1.000.000 nodos, 7.999.103 aristas, W = 525.912.965, grado máx. 7.633

| Estrategia | Memoria | Bloque | Cálculo | Total | Desbal. | OK |
|---|---:|---:|---:|---:|---:|---:|
| nodo | global | 128 | 7.911 s ± 30.155 ms | 7.912 s ± 30.171 ms | 29.037,60 | sí |
| nodo | global | 256 | 7.866 s ± 87.531 ms | 7.867 s ± 87.553 ms | 55.395,33 | sí |
| nodo | global | 512 | 7.882 s ± 95.185 ms | 7.884 s ± 94.962 ms | 55.409,51 | sí |
| nodo | shared | 128 | 10.802 s ± 63.616 ms | 10.803 s ± 63.634 ms | 29.037,60 | sí |
| nodo | shared | 256 | 10.753 s ± 122.334 ms | 10.754 s ± 122.287 ms | 55.395,33 | sí |
| nodo | shared | 512 | 10.705 s ± 70.463 ms | 10.706 s ± 70.481 ms | 55.409,51 | sí |
| nodo | hash | 128 | 15.816 s ± 362.439 ms | 15.818 s ± 362.435 ms | 29.037,60 | sí |
| nodo | hash | 256 | 15.513 s ± 221.834 ms | 15.515 s ± 221.726 ms | 55.395,33 | sí |
| nodo | hash | 512 | 15.541 s ± 235.620 ms | 15.543 s ± 235.569 ms | 55.409,51 | sí |
| entrada | global | 128 | 91.208 ms ± 0.629 ms | 92.441 ms ± 0.592 ms | 8,20 | sí |
| entrada | global | 256 | 82.437 ms ± 1.928 ms | 83.509 ms ± 1.937 ms | 15,71 | sí |
| entrada | global | 512 | 72.642 ms ± 13.937 ms | 73.799 ms ± 14.012 ms | 30,86 | sí |
| entrada | shared | 128 | 28.145 ms ± 0.082 ms | 29.258 ms ± 0.132 ms | 8,20 | sí |
| entrada | shared | 256 | 25.613 ms ± 0.031 ms | 26.920 ms ± 0.278 ms | 15,71 | sí |
| entrada | shared | 512 | 25.304 ms ± 0.980 ms | 26.370 ms ± 0.989 ms | 30,86 | sí |
| entrada | hash | 128 | 60.119 ms ± 3.638 ms | 61.452 ms ± 3.647 ms | 8,20 | sí |
| entrada | hash | 256 | 49.627 ms ± 7.051 ms | 51.076 ms ± 6.964 ms | 15,71 | sí |
| entrada | hash | 512 | 49.252 ms ± 3.965 ms | 50.523 ms ± 3.955 ms | 30,86 | sí |
| balanceado | global | 128 | 95.383 ms ± 16.323 ms | 96.846 ms ± 16.383 ms | 1,02 | sí |
| balanceado | global | 256 | 95.058 ms ± 13.984 ms | 96.317 ms ± 14.010 ms | 1,02 | sí |
| balanceado | global | 512 | 84.289 ms ± 11.380 ms | 85.691 ms ± 11.524 ms | 1,02 | sí |
| balanceado | shared | 128 | 39.780 ms ± 0.111 ms | 41.299 ms ± 0.120 ms | 1,02 | sí |
| balanceado | shared | 256 | 39.886 ms ± 0.138 ms | 41.287 ms ± 0.256 ms | 1,02 | sí |
| balanceado | shared | 512 | 38.629 ms ± 0.083 ms | 40.155 ms ± 0.279 ms | 1,02 | sí |
| balanceado | hash | 128 | 73.977 ms ± 5.441 ms | 75.481 ms ± 5.436 ms | 1,02 | sí |
| balanceado | hash | 256 | 69.226 ms ± 10.437 ms | 70.841 ms ± 10.350 ms | 1,02 | sí |
| balanceado | hash | 512 | 49.533 ms ± 4.813 ms | 50.934 ms ± 4.797 ms | 1,02 | sí |
| combinatorio | global | 128 | 8.306 ms ± 0.066 ms | 9.299 ms ± 0.167 ms | - | sí |
| combinatorio | global | 256 | 9.746 ms ± 1.136 ms | 10.708 ms ± 1.118 ms | - | sí |
| combinatorio | global | 512 | 11.351 ms ± 0.730 ms | 12.492 ms ± 0.933 ms | - | sí |
| **combinatorio** | shared | 128 | 7.411 ms ± 0.056 ms | 8.456 ms ± 0.220 ms | - | sí |
| combinatorio | shared | 256 | 11.138 ms ± 0.059 ms | 12.420 ms ± 0.385 ms | - | sí |
| combinatorio | shared | 512 | 11.967 ms ± 0.083 ms | 13.078 ms ± 0.119 ms | - | sí |
| combinatorio | hash | 128 | 7.434 ms ± 0.178 ms | 8.701 ms ± 0.162 ms | - | sí |
| combinatorio | hash | 256 | 10.749 ms ± 0.088 ms | 11.921 ms ± 0.077 ms | - | sí |
| combinatorio | hash | 512 | 10.420 ms ± 0.343 ms | 11.718 ms ± 0.503 ms | - | sí |

| Estrategia | Memoria | Bloque | Cálculo | Total | Desbal. | OK |
|---|---:|---:|---:|---:|---:|---:|
| arista | global | 128 | 4.055 ms ± 0.036 ms | 4.943 ms ± 0.082 ms | - | sí |
| arista | global | 256 | 3.937 ms ± 0.012 ms | 5.033 ms ± 0.266 ms | - | sí |
| arista | global | 512 | 7.774 ms ± 7.962 ms | 8.844 ms ± 8.002 ms | - | sí |
| arista | shared | 128 | 15.217 ms ± 12.702 ms | 16.301 ms ± 12.716 ms | - | sí |
| arista | shared | 256 | 32.184 ms ± 11.995 ms | 33.563 ms ± 12.190 ms | - | sí |
| arista | shared | 512 | 7.737 ms ± 0.025 ms | 8.731 ms ± 0.051 ms | - | sí |
| arista | hash | 128 | 4.493 ms ± 0.019 ms | 5.911 ms ± 0.370 ms | - | sí |
| arista | hash | 256 | 12.915 ms ± 10.892 ms | 14.167 ms ± 10.920 ms | - | sí |
| arista | hash | 512 | 3.094 ms ± 0.051 ms | 4.398 ms ± 0.296 ms | - | sí |
| **binaria** | global | 128 | 3.297 ms ± 0.015 ms | 4.279 ms ± 0.040 ms | - | sí |
| binaria | global | 256 | 19.816 ms ± 8.388 ms | 21.058 ms ± 8.561 ms | - | sí |
| binaria | global | 512 | 23.356 ms ± 0.210 ms | 24.506 ms ± 0.209 ms | - | sí |
| binaria | shared | 128 | 22.932 ms ± 12.472 ms | 24.236 ms ± 12.685 ms | - | sí |
| binaria | shared | 256 | 6.606 ms ± 0.011 ms | 7.559 ms ± 0.082 ms | - | sí |
| binaria | shared | 512 | 6.815 ms ± 0.029 ms | 7.912 ms ± 0.182 ms | - | sí |
| binaria | hash | 128 | 17.371 ms ± 11.360 ms | 18.749 ms ± 11.546 ms | - | sí |
| binaria | hash | 256 | 25.832 ms ± 0.109 ms | 27.215 ms ± 0.239 ms | - | sí |
| binaria | hash | 512 | 25.189 ms ± 0.089 ms | 27.260 ms ± 1.193 ms | - | sí |
| balanceado | global | 128 | 19.982 ms ± 23.368 ms | 21.277 ms ± 23.291 ms | - | sí |
| balanceado | global | 256 | 8.420 ms ± 0.019 ms | 9.736 ms ± 0.279 ms | - | sí |
| balanceado | global | 512 | 7.847 ms ± 0.031 ms | 8.919 ms ± 0.153 ms | - | sí |
| balanceado | shared | 128 | 10.105 ms ± 0.056 ms | 11.284 ms ± 0.327 ms | - | sí |
| balanceado | shared | 256 | 11.087 ms ± 0.028 ms | 12.050 ms ± 0.068 ms | - | sí |
| balanceado | shared | 512 | 12.530 ms ± 0.380 ms | 13.738 ms ± 0.196 ms | - | sí |
| balanceado | hash | 128 | 8.161 ms ± 0.020 ms | 9.392 ms ± 0.121 ms | - | sí |
| balanceado | hash | 256 | 8.385 ms ± 0.038 ms | 9.607 ms ± 0.152 ms | - | sí |
| balanceado | hash | 512 | 8.420 ms ± 0.008 ms | 9.732 ms ± 0.253 ms | - | sí |

Mejor: combinatorio + shared / binaria + global (guardada en mejor_config_ba_np_n1000000_k8_L3_E2.json) | configuraciones incorrectas: 0 | censo completo con la mejor: 12.975 ms ± 0.627 ms, igual a njit: True


### aleatorio_np_n100000_m5000000_L3_E2: 100.000 nodos, 5.000.000 aristas, W = 499.989.843, grado máx. 146

| Estrategia | Memoria | Bloque | Cálculo | Total | Desbal. | OK |
|---|---:|---:|---:|---:|---:|---:|
| nodo | global | 128 | 102.086 ms ± 26.598 ms | 103.194 ms ± 26.669 ms | 2,12 | sí |
| nodo | global | 256 | 134.858 ms ± 2.028 ms | 136.055 ms ± 1.920 ms | 2,12 | sí |
| nodo | global | 512 | 113.827 ms ± 25.691 ms | 115.008 ms ± 25.720 ms | 2,12 | sí |
| nodo | shared | 128 | 60.546 ms ± 0.552 ms | 61.669 ms ± 0.547 ms | 2,12 | sí |
| nodo | shared | 256 | 68.664 ms ± 0.335 ms | 69.838 ms ± 0.342 ms | 2,12 | sí |
| nodo | shared | 512 | 70.147 ms ± 0.529 ms | 71.234 ms ± 0.537 ms | 2,12 | sí |
| nodo | hash | 128 | 92.695 ms ± 10.864 ms | 94.060 ms ± 10.801 ms | 2,12 | sí |
| nodo | hash | 256 | 90.748 ms ± 9.730 ms | 92.061 ms ± 9.774 ms | 2,12 | sí |
| nodo | hash | 512 | 100.512 ms ± 10.989 ms | 101.795 ms ± 10.957 ms | 2,12 | sí |
| entrada | global | 128 | 49.783 ms ± 0.304 ms | 50.947 ms ± 0.282 ms | 1,60 | sí |
| entrada | global | 256 | 75.612 ms ± 14.659 ms | 76.731 ms ± 14.675 ms | 1,89 | sí |
| entrada | global | 512 | 74.232 ms ± 14.945 ms | 75.336 ms ± 14.964 ms | 2,24 | sí |
| entrada | shared | 128 | 29.240 ms ± 0.030 ms | 30.315 ms ± 0.040 ms | 1,60 | sí |
| entrada | shared | 256 | 25.966 ms ± 0.029 ms | 27.000 ms ± 0.037 ms | 1,89 | sí |
| entrada | shared | 512 | 23.923 ms ± 0.864 ms | 25.013 ms ± 0.857 ms | 2,24 | sí |
| entrada | hash | 128 | 75.245 ms ± 13.769 ms | 76.602 ms ± 13.707 ms | 1,60 | sí |
| entrada | hash | 256 | 59.750 ms ± 8.072 ms | 61.169 ms ± 8.166 ms | 1,89 | sí |
| entrada | hash | 512 | 57.045 ms ± 14.355 ms | 58.385 ms ± 14.397 ms | 2,24 | sí |
| balanceado | global | 128 | 71.859 ms ± 17.733 ms | 73.183 ms ± 17.741 ms | 1,01 | sí |
| balanceado | global | 256 | 63.274 ms ± 16.502 ms | 64.493 ms ± 16.482 ms | 1,07 | sí |
| balanceado | global | 512 | 68.201 ms ± 13.536 ms | 69.435 ms ± 13.535 ms | 1,07 | sí |
| balanceado | shared | 128 | 22.331 ms ± 0.699 ms | 23.674 ms ± 0.962 ms | 1,01 | sí |
| balanceado | shared | 256 | 20.815 ms ± 0.028 ms | 22.168 ms ± 0.099 ms | 1,07 | sí |
| balanceado | shared | 512 | 20.529 ms ± 0.027 ms | 21.897 ms ± 0.183 ms | 1,07 | sí |
| balanceado | hash | 128 | 66.744 ms ± 14.210 ms | 68.264 ms ± 14.144 ms | 1,01 | sí |
| balanceado | hash | 256 | 53.383 ms ± 5.582 ms | 54.871 ms ± 5.550 ms | 1,07 | sí |
| balanceado | hash | 512 | 46.467 ms ± 5.386 ms | 48.010 ms ± 5.451 ms | 1,07 | sí |
| **combinatorio** | global | 128 | 1.958 ms ± 0.039 ms | 2.941 ms ± 0.158 ms | - | sí |
| combinatorio | global | 256 | 2.160 ms ± 0.075 ms | 3.070 ms ± 0.086 ms | - | sí |
| combinatorio | global | 512 | 2.305 ms ± 0.029 ms | 3.190 ms ± 0.020 ms | - | sí |
| combinatorio | shared | 128 | 5.707 ms ± 5.468 ms | 6.746 ms ± 5.709 ms | - | sí |
| combinatorio | shared | 256 | 17.224 ms ± 0.216 ms | 18.341 ms ± 0.199 ms | - | sí |
| combinatorio | shared | 512 | 17.171 ms ± 0.170 ms | 18.897 ms ± 1.098 ms | - | sí |
| combinatorio | hash | 128 | 16.413 ms ± 0.164 ms | 17.965 ms ± 0.444 ms | - | sí |
| combinatorio | hash | 256 | 16.605 ms ± 0.187 ms | 18.010 ms ± 0.284 ms | - | sí |
| combinatorio | hash | 512 | 16.179 ms ± 0.142 ms | 17.686 ms ± 0.303 ms | - | sí |

| Estrategia | Memoria | Bloque | Cálculo | Total | Desbal. | OK |
|---|---:|---:|---:|---:|---:|---:|
| arista | global | 128 | 16.940 ms ± 0.054 ms | 18.909 ms ± 1.621 ms | - | sí |
| arista | global | 256 | 12.883 ms ± 0.312 ms | 15.557 ms ± 2.066 ms | - | sí |
| arista | global | 512 | 14.022 ms ± 6.941 ms | 15.119 ms ± 6.966 ms | - | sí |
| arista | shared | 128 | 29.642 ms ± 0.168 ms | 30.823 ms ± 0.176 ms | - | sí |
| arista | shared | 256 | 28.763 ms ± 0.146 ms | 29.888 ms ± 0.157 ms | - | sí |
| arista | shared | 512 | 29.392 ms ± 1.052 ms | 30.591 ms ± 1.078 ms | - | sí |
| arista | hash | 128 | 11.144 ms ± 0.096 ms | 12.412 ms ± 0.163 ms | - | sí |
| **arista** | hash | 256 | 8.393 ms ± 0.124 ms | 9.652 ms ± 0.120 ms | - | sí |
| arista | hash | 512 | 9.657 ms ± 0.182 ms | 10.936 ms ± 0.044 ms | - | sí |
| binaria | global | 128 | 9.645 ms ± 0.338 ms | 10.555 ms ± 0.436 ms | - | sí |
| binaria | global | 256 | 18.480 ms ± 4.287 ms | 19.474 ms ± 4.313 ms | - | sí |
| binaria | global | 512 | 11.951 ms ± 0.426 ms | 12.862 ms ± 0.478 ms | - | sí |
| binaria | shared | 128 | 28.589 ms ± 0.083 ms | 29.513 ms ± 0.111 ms | - | sí |
| binaria | shared | 256 | 22.294 ms ± 0.136 ms | 23.273 ms ± 0.156 ms | - | sí |
| binaria | shared | 512 | 23.746 ms ± 0.727 ms | 24.745 ms ± 0.763 ms | - | sí |
| binaria | hash | 128 | 10.398 ms ± 0.251 ms | 11.457 ms ± 0.211 ms | - | sí |
| binaria | hash | 256 | 10.082 ms ± 0.717 ms | 11.174 ms ± 0.780 ms | - | sí |
| binaria | hash | 512 | 11.917 ms ± 0.241 ms | 12.984 ms ± 0.281 ms | - | sí |
| balanceado | global | 128 | 14.166 ms ± 0.099 ms | 15.469 ms ± 0.214 ms | - | sí |
| balanceado | global | 256 | 19.941 ms ± 13.158 ms | 21.778 ms ± 12.958 ms | - | sí |
| balanceado | global | 512 | 11.746 ms ± 0.100 ms | 13.342 ms ± 0.621 ms | - | sí |
| balanceado | shared | 128 | 29.686 ms ± 9.415 ms | 30.797 ms ± 9.415 ms | - | sí |
| balanceado | shared | 256 | 20.667 ms ± 0.007 ms | 21.783 ms ± 0.078 ms | - | sí |
| balanceado | shared | 512 | 20.154 ms ± 0.672 ms | 21.222 ms ± 0.710 ms | - | sí |
| balanceado | hash | 128 | 14.219 ms ± 0.181 ms | 15.443 ms ± 0.187 ms | - | sí |
| balanceado | hash | 256 | 12.530 ms ± 0.118 ms | 13.882 ms ± 0.231 ms | - | sí |
| balanceado | hash | 512 | 12.534 ms ± 0.120 ms | 14.045 ms ± 0.513 ms | - | sí |

Mejor: combinatorio + global / arista + hash (guardada en mejor_config_aleatorio_np_n100000_m5000000_L3_E2.json) | configuraciones incorrectas: 0 | censo completo con la mejor: 16.340 ms ± 0.263 ms, igual a njit: True


### completo_np_n1000_L3_E2: 1.000 nodos, 499.500 aristas, W = 498.501.000, grado máx. 999

| Estrategia | Memoria | Bloque | Cálculo | Total | Desbal. | OK |
|---|---:|---:|---:|---:|---:|---:|
| nodo | global | 128 | 125.070 ms ± 0.244 ms | 126.281 ms ± 0.520 ms | 1,02 | sí |
| nodo | global | 256 | 143.518 ms ± 5.499 ms | 144.574 ms ± 5.547 ms | 1,02 | sí |
| nodo | global | 512 | 365.626 ms ± 2.112 ms | 366.801 ms ± 2.086 ms | 1,02 | sí |
| nodo | shared | 128 | 331.969 ms ± 6.719 ms | 333.075 ms ± 6.683 ms | 1,02 | sí |
| nodo | shared | 256 | 333.205 ms ± 0.048 ms | 334.252 ms ± 0.067 ms | 1,02 | sí |
| nodo | shared | 512 | 453.888 ms ± 0.111 ms | 455.018 ms ± 0.092 ms | 1,02 | sí |
| nodo | hash | 128 | 479.075 ms ± 17.731 ms | 480.384 ms ± 17.820 ms | 1,02 | sí |
| nodo | hash | 256 | 524.436 ms ± 16.019 ms | 525.769 ms ± 15.922 ms | 1,02 | sí |
| nodo | hash | 512 | 592.539 ms ± 26.089 ms | 593.843 ms ± 26.124 ms | 1,02 | sí |
| entrada | global | 128 | 43.798 ms ± 12.058 ms | 44.842 ms ± 12.062 ms | 1,90 | sí |
| entrada | global | 256 | 46.498 ms ± 12.991 ms | 47.674 ms ± 13.046 ms | 2,00 | sí |
| entrada | global | 512 | 46.726 ms ± 12.777 ms | 47.887 ms ± 12.750 ms | 2,00 | sí |
| entrada | shared | 128 | 14.402 ms ± 0.021 ms | 15.411 ms ± 0.073 ms | 1,90 | sí |
| entrada | shared | 256 | 12.440 ms ± 0.042 ms | 13.465 ms ± 0.095 ms | 2,00 | sí |
| entrada | shared | 512 | 15.905 ms ± 0.069 ms | 17.076 ms ± 0.175 ms | 2,00 | sí |
| entrada | hash | 128 | 42.888 ms ± 3.775 ms | 44.302 ms ± 3.822 ms | 1,90 | sí |
| entrada | hash | 256 | 44.458 ms ± 7.657 ms | 45.734 ms ± 7.657 ms | 2,00 | sí |
| entrada | hash | 512 | 43.485 ms ± 10.646 ms | 44.769 ms ± 10.657 ms | 2,00 | sí |
| balanceado | global | 128 | 68.430 ms ± 10.545 ms | 69.707 ms ± 10.583 ms | 1,01 | sí |
| balanceado | global | 256 | 69.636 ms ± 9.422 ms | 71.051 ms ± 9.466 ms | 1,08 | sí |
| balanceado | global | 512 | 70.975 ms ± 12.617 ms | 72.441 ms ± 12.585 ms | 1,08 | sí |
| balanceado | shared | 128 | 20.758 ms ± 0.087 ms | 22.090 ms ± 0.188 ms | 1,01 | sí |
| balanceado | shared | 256 | 18.933 ms ± 0.029 ms | 20.226 ms ± 0.066 ms | 1,08 | sí |
| balanceado | shared | 512 | 22.994 ms ± 0.027 ms | 24.360 ms ± 0.126 ms | 1,08 | sí |
| balanceado | hash | 128 | 52.003 ms ± 7.866 ms | 53.549 ms ± 7.886 ms | 1,01 | sí |
| balanceado | hash | 256 | 43.235 ms ± 2.479 ms | 44.808 ms ± 2.511 ms | 1,08 | sí |
| balanceado | hash | 512 | 47.363 ms ± 8.517 ms | 48.864 ms ± 8.651 ms | 1,08 | sí |
| **combinatorio** | global | 128 | 0.498 ms ± 0.014 ms | 1.436 ms ± 0.076 ms | - | sí |
| combinatorio | global | 256 | 0.600 ms ± 0.027 ms | 1.664 ms ± 0.160 ms | - | sí |
| combinatorio | global | 512 | 0.848 ms ± 0.008 ms | 1.827 ms ± 0.042 ms | - | sí |
| combinatorio | shared | 128 | 0.755 ms ± 0.029 ms | 1.777 ms ± 0.080 ms | - | sí |
| combinatorio | shared | 256 | 1.015 ms ± 0.004 ms | 1.984 ms ± 0.033 ms | - | sí |
| combinatorio | shared | 512 | 1.303 ms ± 0.043 ms | 2.324 ms ± 0.081 ms | - | sí |
| combinatorio | hash | 128 | 0.579 ms ± 0.064 ms | 2.723 ms ± 1.758 ms | - | sí |
| combinatorio | hash | 256 | 0.605 ms ± 0.062 ms | 1.796 ms ± 0.221 ms | - | sí |
| combinatorio | hash | 512 | 0.808 ms ± 0.034 ms | 1.924 ms ± 0.121 ms | - | sí |

| Estrategia | Memoria | Bloque | Cálculo | Total | Desbal. | OK |
|---|---:|---:|---:|---:|---:|---:|
| arista | global | 128 | 31.443 ms ± 4.347 ms | 32.588 ms ± 4.296 ms | - | sí |
| arista | global | 256 | 37.057 ms ± 7.326 ms | 38.093 ms ± 7.310 ms | - | sí |
| arista | global | 512 | 32.739 ms ± 4.566 ms | 33.955 ms ± 4.514 ms | - | sí |
| arista | shared | 128 | 19.038 ms ± 0.035 ms | 20.108 ms ± 0.062 ms | - | sí |
| arista | shared | 256 | 19.252 ms ± 0.035 ms | 20.390 ms ± 0.209 ms | - | sí |
| arista | shared | 512 | 19.419 ms ± 0.020 ms | 20.479 ms ± 0.053 ms | - | sí |
| arista | hash | 128 | 28.770 ms ± 3.887 ms | 30.031 ms ± 3.875 ms | - | sí |
| arista | hash | 256 | 27.279 ms ± 3.283 ms | 28.462 ms ± 3.303 ms | - | sí |
| arista | hash | 512 | 22.370 ms ± 3.600 ms | 23.608 ms ± 3.690 ms | - | sí |
| binaria | global | 128 | 30.436 ms ± 4.535 ms | 31.345 ms ± 4.553 ms | - | sí |
| binaria | global | 256 | 28.511 ms ± 3.336 ms | 29.426 ms ± 3.323 ms | - | sí |
| binaria | global | 512 | 30.273 ms ± 4.805 ms | 31.307 ms ± 4.726 ms | - | sí |
| binaria | shared | 128 | 21.034 ms ± 0.039 ms | 22.137 ms ± 0.181 ms | - | sí |
| **binaria** | shared | 256 | 16.691 ms ± 0.090 ms | 17.563 ms ± 0.073 ms | - | sí |
| binaria | shared | 512 | 19.815 ms ± 0.051 ms | 20.745 ms ± 0.084 ms | - | sí |
| binaria | hash | 128 | 24.446 ms ± 2.466 ms | 25.596 ms ± 2.400 ms | - | sí |
| binaria | hash | 256 | 23.580 ms ± 2.401 ms | 24.665 ms ± 2.392 ms | - | sí |
| binaria | hash | 512 | 20.867 ms ± 2.657 ms | 21.871 ms ± 2.642 ms | - | sí |
| balanceado | global | 128 | 27.585 ms ± 4.071 ms | 29.004 ms ± 4.045 ms | - | sí |
| balanceado | global | 256 | 30.272 ms ± 4.726 ms | 31.380 ms ± 4.763 ms | - | sí |
| balanceado | global | 512 | 28.034 ms ± 4.761 ms | 29.206 ms ± 4.806 ms | - | sí |
| balanceado | shared | 128 | 34.234 ms ± 0.058 ms | 35.426 ms ± 0.163 ms | - | sí |
| balanceado | shared | 256 | 23.437 ms ± 0.040 ms | 24.686 ms ± 0.142 ms | - | sí |
| balanceado | shared | 512 | 21.958 ms ± 0.023 ms | 23.117 ms ± 0.067 ms | - | sí |
| balanceado | hash | 128 | 27.027 ms ± 1.294 ms | 28.287 ms ± 1.331 ms | - | sí |
| balanceado | hash | 256 | 24.514 ms ± 1.953 ms | 25.835 ms ± 1.982 ms | - | sí |
| balanceado | hash | 512 | 23.344 ms ± 1.908 ms | 24.623 ms ± 1.901 ms | - | sí |

Mejor: combinatorio + global / binaria + shared (guardada en mejor_config_completo_np_n1000_L3_E2.json) | configuraciones incorrectas: 0 | censo completo con la mejor: 20.361 ms ± 0.278 ms, igual a njit: True


## 4. Censo completo: CPU (Python, njit 1 hilo, njit multihilo) vs GPU

Censo = caminos + triángulos + resta e inducido, con el grafo ya preparado. Preparación = en CPU, suma prefija y orientación (njit); en GPU, suma prefija en CPU + copia del grafo + orientación y fila, en GPU o en CPU según el preproceso. Extremo a extremo = preparación + censo; todo se mide en cada repetición. Media ± desviación de 5 repeticiones (njit de 1 hilo: 1 repetición en grafos grandes). La GPU usa la mejor configuración del barrido para ese grafo, si existe; si no, la configuración base, y se mide con los dos preprocesos. Aceleraciones sobre la media del censo contra el njit más rápido de cada tipo.


### ba_n50000_k3: 50.000 nodos, 149.991 aristas, W = 3.197.531

| Método | Caminos | Triángulos | Censo | Solo cálculo | Preparación | Extremo a extremo | vs njit 1 hilo | vs njit N hilos | = njit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| njit 1 hilo · enumeracion | 13.164 ms ± 0.091 ms | 4.412 ms ± 0.030 ms | 17.946 ms ± 0.092 ms | - | 5.044 ms ± 0.077 ms | 22.990 ms ± 0.066 ms | 0,46x | 0,17x | sí |
| njit 1 hilo · combinatorio | 3.581 ms ± 0.024 ms | 4.257 ms ± 0.080 ms | 8.175 ms ± 0.093 ms | - | 4.991 ms ± 0.049 ms | 13.166 ms ± 0.113 ms | 1,0x | 0,38x | sí |
| njit 6 hilos · enumeracion | 4.010 ms ± 0.377 ms | 1.360 ms ± 0.463 ms | 5.693 ms ± 0.370 ms | - | 5.036 ms ± 0.156 ms | 10.729 ms ± 0.370 ms | 1,4x | 0,54x | sí |
| njit 6 hilos · combinatorio | 1.512 ms ± 0.439 ms | 1.247 ms ± 0.197 ms | 3.079 ms ± 0.488 ms | - | 5.106 ms ± 0.106 ms | 8.186 ms ± 0.490 ms | 2,7x | 1,0x | sí |
| Python (referencia) | - | - | 2.579 s | - | - | 2.579 s | 0,00x | 0,00x | sí |
| GPU · entrada + shared / arista + shared · prep. gpu | 1.512 ms ± 0.098 ms | 2.711 ms ± 1.264 ms | 4.426 ms ± 1.314 ms | 1.071 ms ± 0.037 ms | 9.806 ms ± 1.269 ms | 14.233 ms ± 1.531 ms | 1,8x | 0,70x | sí |
| GPU · entrada + shared / arista + shared · prep. cpu | 1.930 ms ± 0.050 ms | 1.509 ms ± 0.049 ms | 3.651 ms ± 0.055 ms | 1.498 ms ± 0.041 ms | 11.992 ms ± 0.591 ms | 15.643 ms ± 0.634 ms | 2,2x | 0,84x | sí |
| GPU · combinatorio + shared / arista + shared · prep. gpu | 10.164 ms ± 0.530 ms | 2.640 ms ± 0.993 ms | 13.024 ms ± 0.757 ms | 10.165 ms ± 0.704 ms | 13.855 ms ± 3.119 ms | 26.880 ms ± 2.763 ms | 0,63x | 0,24x | sí |


### ba_np_n1000000_k8_L3_E2: 1.000.000 nodos, 7.999.103 aristas, W = 525.912.965

| Método | Caminos | Triángulos | Censo | Solo cálculo | Preparación | Extremo a extremo | vs njit 1 hilo | vs njit N hilos | = njit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| njit 1 hilo · enumeracion | 2.357 s | 1.112 s | 3.469 s | - | 591.795 ms | 4.061 s | 0,38x | 0,09x | sí |
| njit 1 hilo · combinatorio | 202.312 ms | 1.110 s | 1.313 s | - | 576.805 ms | 1.889 s | 1,0x | 0,23x | sí |
| njit 6 hilos · enumeracion | 554.445 ms ± 44.428 ms | 254.570 ms ± 15.565 ms | 809.370 ms ± 52.190 ms | - | 569.828 ms ± 38.080 ms | 1.379 s ± 84.974 ms | 1,6x | 0,37x | sí |
| njit 6 hilos · combinatorio | 51.137 ms ± 5.755 ms | 250.435 ms ± 25.299 ms | 301.903 ms ± 24.313 ms | - | 560.112 ms ± 21.674 ms | 862.014 ms ± 23.620 ms | 4,3x | 1,0x | sí |
| GPU · combinatorio + shared / binaria + global · prep. gpu | 8.358 ms ± 0.521 ms | 4.391 ms ± 0.054 ms | 12.982 ms ± 0.495 ms | 10.717 ms ± 0.339 ms | 67.214 ms ± 2.620 ms | 80.196 ms ± 2.939 ms | 101x | 23,3x | sí |
| GPU · combinatorio + shared / binaria + global · prep. cpu | 23.730 ms ± 19.556 ms | 4.331 ms ± 0.647 ms | 28.296 ms ± 19.412 ms | 25.506 ms ± 19.332 ms | 622.269 ms ± 53.435 ms | 650.565 ms ± 60.255 ms | 46,4x | 10,7x | sí |
| GPU · entrada + shared / binaria + global · prep. gpu | 31.549 ms ± 1.030 ms | 4.749 ms ± 0.558 ms | 36.534 ms ± 1.045 ms | 33.868 ms ± 0.940 ms | 72.929 ms ± 2.466 ms | 109.463 ms ± 3.062 ms | 35,9x | 8,3x | sí |


### aleatorio_np_n100000_m5000000_L3_E2: 100.000 nodos, 5.000.000 aristas, W = 499.989.843

| Método | Caminos | Triángulos | Censo | Solo cálculo | Preparación | Extremo a extremo | vs njit 1 hilo | vs njit N hilos | = njit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| njit 1 hilo · enumeracion | 1.941 s | 2.360 s | 4.302 s | - | 199.528 ms | 4.501 s | 0,53x | 0,11x | sí |
| njit 1 hilo · combinatorio | 47.388 ms | 2.226 s | 2.274 s | - | 183.793 ms | 2.458 s | 1,0x | 0,22x | sí |
| njit 6 hilos · enumeracion | 277.236 ms ± 10.359 ms | 520.337 ms ± 30.448 ms | 797.933 ms ± 25.341 ms | - | 203.197 ms ± 2.902 ms | 1.001 s ± 24.767 ms | 2,8x | 0,62x | sí |
| njit 6 hilos · combinatorio | 10.614 ms ± 1.038 ms | 482.510 ms ± 21.380 ms | 493.451 ms ± 21.561 ms | - | 188.837 ms ± 4.616 ms | 682.288 ms ± 25.163 ms | 4,6x | 1,0x | sí |
| GPU · combinatorio + global / arista + hash · prep. gpu | 2.871 ms ± 0.323 ms | 13.046 ms ± 0.230 ms | 16.150 ms ± 0.414 ms | 13.698 ms ± 0.260 ms | 37.035 ms ± 10.217 ms | 53.185 ms ± 10.597 ms | 141x | 30,6x | sí |
| GPU · combinatorio + global / arista + hash · prep. cpu | 5.640 ms ± 5.164 ms | 11.643 ms ± 0.713 ms | 17.496 ms ± 4.912 ms | 15.214 ms ± 4.775 ms | 229.056 ms ± 10.606 ms | 246.552 ms ± 14.806 ms | 130x | 28,2x | sí |
| GPU · entrada + global / arista + hash · prep. gpu | 57.992 ms ± 15.739 ms | 12.905 ms ± 0.549 ms | 71.135 ms ± 15.881 ms | 68.620 ms ± 15.955 ms | 32.600 ms ± 1.281 ms | 103.735 ms ± 16.057 ms | 32,0x | 6,9x | sí |


### completo_np_n1000_L3_E2: 1.000 nodos, 499.500 aristas, W = 498.501.000

| Método | Caminos | Triángulos | Censo | Solo cálculo | Preparación | Extremo a extremo | vs njit 1 hilo | vs njit N hilos | = njit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| njit 1 hilo · enumeracion | 1.790 s | 1.250 s | 3.040 s | - | 8.756 ms | 3.049 s | 0,32x | 0,06x | sí |
| njit 1 hilo · combinatorio | 2.707 ms | 966.295 ms | 969.350 ms | - | 8.770 ms | 978.121 ms | 1,0x | 0,20x | sí |
| njit 6 hilos · enumeracion | 227.555 ms ± 11.756 ms | 199.727 ms ± 19.357 ms | 427.620 ms ± 29.574 ms | - | 8.207 ms ± 0.080 ms | 435.827 ms ± 29.595 ms | 2,3x | 0,45x | sí |
| njit 6 hilos · combinatorio | 0.991 ms ± 0.094 ms | 190.857 ms ± 11.882 ms | 192.166 ms ± 11.887 ms | - | 8.224 ms ± 0.055 ms | 200.390 ms ± 11.907 ms | 5,0x | 1,0x | sí |
| GPU · combinatorio + global / binaria + shared · prep. gpu | 6.659 ms ± 0.478 ms | 19.692 ms ± 0.770 ms | 26.576 ms ± 0.616 ms | 23.568 ms ± 1.963 ms | 23.881 ms ± 5.603 ms | 50.457 ms ± 5.546 ms | 36,5x | 7,2x | sí |
| GPU · combinatorio + global / binaria + shared · prep. cpu | 5.203 ms ± 1.434 ms | 23.623 ms ± 2.876 ms | 29.051 ms ± 4.179 ms | 26.693 ms ± 4.008 ms | 21.547 ms ± 2.711 ms | 50.597 ms ± 6.512 ms | 33,4x | 6,6x | sí |
| GPU · entrada + global / binaria + shared · prep. gpu | 45.921 ms ± 14.321 ms | 16.220 ms ± 0.111 ms | 62.356 ms ± 14.240 ms | 60.310 ms ± 14.228 ms | 13.588 ms ± 2.484 ms | 75.943 ms ± 16.634 ms | 15,5x | 3,1x | sí |


## 5. Escalabilidad: tamaño, densidad y número de etiquetas

CPU = njit multihilo (6 hilos), la más rápida entre enumeración y combinatoria. GPU = configuración fija combinatorio + shared / binaria + global ('auto' o memoria no válida para un punto: se usa la primera válida entre shared, global y hash; si la estrategia no es válida, la estrategia por defecto). Media de 5 repeticiones; tiempos de censo (sin la preparación).


### Tamaño (Barabási–Albert, k fijo)

| Grafo | Aristas | W | T | Etiq. | P / PT | CPU njit | Estrategia CPU | GPU censo | GPU cálculo | Config. GPU | Aceleración | = njit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ba_np_n100000_k8_L3_E2 | 799.354 | 43.798.022 | 17.568 | 3×2 | 108 / 216 | 22.264 ms ± 8.084 ms | combinatorio | 15.193 ms ± 4.306 ms | 12.574 ms ± 4.199 ms | combinatorio + shared / binaria + global | 1,5x | sí |
| ba_np_n300000_k8_L3_E2 | 2.399.241 | 144.082.707 | 23.488 | 3×2 | 108 / 216 | 61.830 ms ± 4.023 ms | combinatorio | 7.123 ms ± 0.154 ms | 5.005 ms ± 0.043 ms | combinatorio + shared / binaria + global | 8,7x | sí |
| ba_np_n1000000_k8_L3_E2 | 7.999.103 | 525.912.965 | 30.899 | 3×2 | 108 / 216 | 329.376 ms ± 20.574 ms | combinatorio | 13.135 ms ± 0.294 ms | 10.714 ms ± 0.089 ms | combinatorio + shared / binaria + global | 25,1x | sí |
| ba_np_n3000000_k8_L3_E2 | 23.999.009 | 1.699.160.145 | 38.885 | 3×2 | 108 / 216 | 1.283 s ± 7.805 ms | combinatorio | 27.614 ms ± 0.485 ms | 25.033 ms ± 0.113 ms | combinatorio + shared / binaria + global | 46,5x | sí |


### Densidad (Erdős–Rényi, n fijo)

| Grafo | Aristas | W | T | Etiq. | P / PT | CPU njit | Estrategia CPU | GPU censo | GPU cálculo | Config. GPU | Aceleración | = njit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| aleatorio_np_n100000_m500000_L3_E2 | 500.000 | 5.002.935 | 152 | 3×2 | 108 / 216 | 30.307 ms ± 39.396 ms | combinatorio | 3.329 ms ± 0.159 ms | 1.257 ms ± 0.076 ms | combinatorio + shared / binaria + global | 9,1x | sí |
| aleatorio_np_n100000_m1000000_L3_E2 | 1.000.000 | 19.995.644 | 1.330 | 3×2 | 108 / 216 | 31.696 ms ± 6.876 ms | combinatorio | 15.284 ms ± 4.401 ms | 12.426 ms ± 4.897 ms | combinatorio + shared / binaria + global | 2,1x | sí |
| aleatorio_np_n100000_m2000000_L3_E2 | 2.000.000 | 80.003.819 | 10.754 | 3×2 | 108 / 216 | 112.085 ms ± 24.464 ms | combinatorio | 14.228 ms ± 0.710 ms | 11.673 ms ± 0.380 ms | combinatorio + shared / binaria + global | 7,9x | sí |
| aleatorio_np_n100000_m5000000_L3_E2 | 5.000.000 | 499.989.843 | 166.753 | 3×2 | 108 / 216 | 504.760 ms ± 31.454 ms | combinatorio | 12.290 ms ± 0.324 ms | 10.281 ms ± 0.257 ms | combinatorio + shared / binaria + global | 41,1x | sí |


### Número de etiquetas (Barabási–Albert fijo)

| Grafo | Aristas | W | T | Etiq. | P / PT | CPU njit | Estrategia CPU | GPU censo | GPU cálculo | Config. GPU | Aceleración | = njit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ba_np_n300000_k8_L1_E1 | 2.399.241 | 144.082.707 | 23.488 | 1×1 | 1 / 1 | 53.138 ms ± 1.694 ms | combinatorio | 19.237 ms ± 10.501 ms | 17.352 ms ± 10.210 ms | combinatorio + shared / binaria + global | 2,8x | sí |
| ba_np_n300000_k8_L2_E1 | 2.399.241 | 144.082.707 | 23.488 | 2×1 | 8 / 8 | 93.984 ms ± 47.939 ms | combinatorio | 5.843 ms ± 0.365 ms | 4.152 ms ± 0.329 ms | combinatorio + shared / binaria + global | 16,1x | sí |
| ba_np_n300000_k8_L4_E2 | 2.399.241 | 144.082.707 | 23.488 | 4×2 | 256 / 512 | 67.913 ms ± 7.463 ms | combinatorio | 6.422 ms ± 0.375 ms | 4.121 ms ± 0.384 ms | combinatorio + shared / binaria + global | 10,6x | sí |
| ba_np_n300000_k8_L8_E2 | 2.399.241 | 144.082.707 | 23.488 | 8×2 | 2.048 / 4.096 | 86.195 ms ± 35.591 ms | combinatorio | 18.380 ms ± 9.285 ms | 12.321 ms ± 9.130 ms | combinatorio + shared / binaria + global | 4,7x | sí |
| ba_np_n300000_k8_L16_E2 | 2.399.241 | 144.082.707 | 23.488 | 16×2 | 16.384 / 32.768 | 104.092 ms ± 2.138 ms | combinatorio | 45.207 ms ± 0.868 ms | 11.419 ms ± 0.112 ms | entrada + global / binaria + global | 2,3x | sí |
| ba_np_n300000_k8_L64_E2 | 2.399.241 | 144.082.707 | 23.488 | 64×2 | 1.048.576 / 2.097.152 | 1.853 s ± 238.215 ms | enumeracion | 910.567 ms ± 39.700 ms | 12.697 ms ± 3.128 ms | entrada + global / binaria + global | 2,0x | sí |


## 7. Resumen

Censo completo (media del censo, sin la preparación; aceleración contra el njit multihilo más rápido):

| Grafo | W | T | njit 1 hilo | njit 6 hilos | GPU censo | GPU extremo (prep. gpu) | GPU extremo (prep. cpu) | Aceleración | Config. GPU | Todos iguales |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ba_n50000_k3 | 3.197.531 | 857 | 8.175 ms | 3.079 ms | 4.426 ms | 14.233 ms | 15.643 ms | 0,70x | entrada + shared / arista + shared | sí |
| ba_np_n1000000_k8_L3_E2 | 525.912.965 | 30.899 | 1.313 s | 301.903 ms | 12.982 ms | 80.196 ms | 650.565 ms | 23,3x | combinatorio + shared / binaria + global | sí |
| aleatorio_np_n100000_m5000000_L3_E2 | 499.989.843 | 166.753 | 2.274 s | 493.451 ms | 16.150 ms | 53.185 ms | 246.552 ms | 30,6x | combinatorio + global / arista + hash | sí |
| completo_np_n1000_L3_E2 | 498.501.000 | 166.167.000 | 969.350 ms | 192.166 ms | 26.576 ms | 50.457 ms | 50.597 ms | 7,2x | combinatorio + global / binaria + shared | sí |


![cpu_vs_gpu.png](cpu_vs_gpu.png)


![escalabilidad_tamano.png](escalabilidad_tamano.png)


![escalabilidad_densidad.png](escalabilidad_densidad.png)


![escalabilidad_etiquetas.png](escalabilidad_etiquetas.png)


Duración total de la demo: 1236.399 s

Experimentos con error: validacion
