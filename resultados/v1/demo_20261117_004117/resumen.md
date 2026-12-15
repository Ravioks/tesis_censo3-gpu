# Demo: censo de 3 nodos — caminos inducidos y no inducidos, triángulos (CPU vs GPU)

Fecha: 2026-11-17 00:41 | escala: completa | repeticiones: 5 | experimentos: validacion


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


## 1. Validación de correctitud

Referencia: censo en Python (oráculo), validado contra fuerza bruta sobre cada trío de nodos en los tests.
Por grafo: exploración = centro; njit (enumeración y combinatoria, 1 hilo y multihilo) = referencia; todas las configuraciones GPU de caminos (estrategia × memoria) y de triángulos = referencia; censo completo GPU = referencia; IDs de cada camino emitidos por la GPU = conjunto de la CPU.

| Grafo | W | T | Inducidos | Etiq. L×E | P caminos | Invariantes | njit | GPU caminos | GPU triángulos | GPU censo3 (prep. GPU/CPU) | IDs GPU = CPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ejemplo | 13 | 2 | 7 | 3×2 | 108 | sí | 4/4 | 12/12 | 9/9 | 2/2 | OK (0 dup.) |
| triangulo | 3 | 1 | 0 | 1×1 | 1 | sí | 4/4 | 12/12 | 9/9 | 2/2 | OK (0 dup.) |
| estrella_n50 | 1.176 | 0 | 1.176 | 2×1 | 8 | sí | 4/4 | 12/12 | 9/9 | 2/2 | OK (0 dup.) |
| ba_n300_k2 | 4.472 | 31 | 4.379 | 3×2 | 108 | sí | 4/4 | 12/12 | 9/9 | 2/2 | OK (0 dup.) |
| aleatorio_n200_m600 | 3.590 | 38 | 3.476 | 4×3 | 576 | sí | 4/4 | 12/12 | 9/9 | 2/2 | OK (0 dup.) |
| completo_n30 | 12.180 | 4.060 | 0 | 3×2 | 108 | sí | 4/4 | 12/12 | 9/9 | 2/2 | OK (0 dup.) |
| etiquetas_L13_E1_n200 | 6.378 | 76 | 6.150 | 13×1 | 2.197 | sí | 4/4 | 8/8 | 6/6 | 2/2 | OK (0 dup.) |
| etiquetas_L260_E1_n600 | 19.055 | 82 | 18.809 | 260×1 | 17.576.000 | sí | no aplica (histograma denso) | 3/3 | 3/3 | 2/2 | OK (0 dup.) |


## 7. Resumen


Duración total de la demo: 36.972 s
