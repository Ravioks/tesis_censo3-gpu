import argparse
import json
import os
import re
import shutil
import subprocess
import time

import numpy as np

import censo_3n as c3
import censo_3n_ref as sec
import censo_3n2a_gpu as gpu
import censo_3n3a_gpu as tri

BIN = os.path.expanduser(os.path.join("~", "fsm-tesis", "g2miner", "bin"))


def sin_etiquetas(csr):
    return gpu.CSR(csr.offsets, csr.indices, np.zeros_like(csr.et_nodo), np.zeros_like(csr.et_arista),
                   list(csr.nombres_nodo[:1]), list(csr.nombres_arista[:1]), nombre=csr.nombre + "_sin_etiquetas")


def exportar_g2miner(csr, carpeta):
    os.makedirs(carpeta, exist_ok=True)
    prefijo = os.path.join(carpeta, "graph")
    csr.offsets.astype(np.int64).tofile(prefijo + ".vertex.bin")
    csr.indices.astype(np.int32).tofile(prefijo + ".edge.bin")
    dmax = int(np.diff(csr.offsets).max())
    with open(prefijo + ".meta.txt", "w") as f:
        f.write(f"{csr.n}\n{csr.nnz} 4 8 1 1\n{dmax} 0 0 0\n")
    return prefijo


def ejecutar_g2miner(binario, prefijo, timeout, env=None):
    t0 = time.perf_counter()
    r = subprocess.run([binario, prefijo, "3"], capture_output=True, text=True, timeout=timeout, env=env)
    pared = time.perf_counter() - t0
    m = re.search(r"runtime \[[^\]]+\] = ([0-9.eE+-]+)", r.stdout)
    if r.returncode != 0 or not m:
        raise RuntimeError(f"G2Miner falló (código {r.returncode}):\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")
    return float(m.group(1)), pared, [int(x) for x in re.findall(r"pattern \d+: (\d+)", r.stdout)]


def medir_g2miner(binario, prefijo, reps, timeout, env=None):
    ejecutar_g2miner(binario, prefijo, timeout, env)
    corridas = [ejecutar_g2miner(binario, prefijo, timeout, env) for _ in range(reps)]
    t = [c[0] for c in corridas]
    p = [c[1] for c in corridas]
    cuentas = {tuple(sorted(c[2])) for c in corridas}
    return {"tiempo_s": float(np.mean(t)), "tiempo_sd_s": float(np.std(t)), "pared_s": float(np.mean(p)),
            "cuentas": sorted(cuentas.pop()) if len(cuentas) == 1 else "distintas entre repeticiones"}


def medir_gpu(csr, cfg, reps, a):
    pre = c3.preparar(csr, orientar=False)
    cfg = c3.completar_memorias(cfg, pre["prep"])
    kw = dict(max_bloques=a.max_bloques, trabajo_max=a.trabajo_por_lanzamiento, preproceso="gpu")
    c3.censo3(csr, pre, cfg, **kw)
    corridas = [c3.censo3(csr, None, cfg, **kw) for _ in range(reps)]
    est = c3.estadisticas_corridas(corridas)
    kern = [c["tiempos"]["caminos"]["kernel_s"] + c["tiempos"]["triangulos"]["kernel_s"] for c in corridas]
    return corridas[-1], {"censo_s": est["censo"]["media"], "censo_sd_s": est["censo"]["desv"],
                          "kernels_s": float(np.mean(kern)), "kernels_sd_s": float(np.std(kern)),
                          "extremo_s": est["extremo"]["media"], "config": cfg}


def mejor_sin_etiquetas(csr, a):
    candidatos = []
    for mc in ("global", "shared"):
        for et in tri.ESTRATEGIAS:
            for mt in ("global", "shared"):
                cfg = c3.resolver_config(None, estrategia_caminos="combinatorio", memoria_caminos=mc,
                                         estrategia_tri=et, memoria_tri=mt)
                _, t = medir_gpu(csr, cfg, 2, a)
                candidatos.append((t["censo_s"], cfg))
    cfg = min(candidatos, key=lambda x: x[0])[1]
    return medir_gpu(csr, cfg, a.reps, a)


def medir_njit(csr, reps):
    import censo_3n_cpu_njit as cpu
    cpu.calentar()
    pre = c3.preparar(csr)
    cpu.censo3_njit(csr, pre, paralelo=True, estrategia_caminos="combinatorio")
    corridas = [cpu.censo3_njit(csr, pre, paralelo=True, estrategia_caminos="combinatorio") for _ in range(reps)]
    t = [r["tiempos"]["censo_s"] for r in corridas]
    return corridas[-1], {"censo_s": float(np.mean(t)), "censo_sd_s": float(np.std(t))}


def coincide(cuentas, W, T):
    return isinstance(cuentas, list) and sorted(cuentas) == sorted([W - 3 * T, T])


def crear_parser():
    p = argparse.ArgumentParser(description="Compara el censo de 3 nodos sin etiquetas con G2Miner (motif counting k=3)")
    c3.agregar_args_grafo(p)
    c3.agregar_args_config(p)
    p.add_argument("--g2miner-gpu", default=os.path.join(BIN, "motif_gpu_formula"))
    p.add_argument("--g2miner-cpu", default=os.path.join(BIN, "motif_omp_formula"))
    p.add_argument("--reps", type=int, default=5, help="Repeticiones medidas, tras 1 de calentamiento")
    p.add_argument("--timeout", type=float, default=1800, help="Segundos máximos por ejecución de G2Miner")
    p.add_argument("--cpu", action="store_true", help="Compara además G2Miner OpenMP con la CPU compilada propia")
    p.add_argument("--hilos", type=int, default=os.cpu_count(), help="Hilos OpenMP para G2Miner en CPU")
    p.add_argument("--sin-gpu", action="store_true", help="Omite todo lo que usa GPU")
    p.add_argument("--salida", default=os.path.join("resultados", "g2miner"))
    return p


def main():
    a = crear_parser().parse_args()
    usa_gpu = not a.sin_gpu and gpu.cuda.is_available()
    for usar, ruta in ((usa_gpu, a.g2miner_gpu), (a.cpu, a.g2miner_cpu)):
        if usar and not (os.path.isfile(ruta) and os.access(ruta, os.X_OK)):
            raise SystemExit(f"No se encontró el ejecutable de G2Miner: {ruta}")
    os.makedirs(a.salida, exist_ok=True)
    csr, _, _, _ = c3.cargar_grafo(a)
    plano = sin_etiquetas(csr)
    base = os.path.join(a.salida, csr.nombre.replace("/", "_"))
    res = {"grafo": csr.nombre, "n": int(csr.n), "m": int(csr.nnz // 2), "dmax": int(np.diff(csr.offsets).max()),
           "L": len(csr.nombres_nodo), "E": len(csr.nombres_arista)}
    print(f"{csr.nombre}: n={csr.n:,} m={csr.nnz // 2:,} L={res['L']} E={res['E']}")

    if usa_gpu:
        tri.calentar()
        r, t = mejor_sin_etiquetas(plano, a)
        W, T = r["W"], r["T"]
        res["propio_gpu_sin_etiquetas"] = t
        print(f"Propio GPU sin etiquetas: censo {sec.seg(t['censo_s'])}, kernels {sec.seg(t['kernels_s'])} "
              f"({t['config']['estrategia_tri']}, memorias {t['config']['memoria_caminos']}/{t['config']['memoria_tri']})")
        _, t = medir_gpu(csr, c3.config_desde_args(a), a.reps, a)
        res["propio_gpu_etiquetado"] = t
        print(f"Propio GPU etiquetado:    censo {sec.seg(t['censo_s'])}, kernels {sec.seg(t['kernels_s'])}")
    if a.cpu or not usa_gpu:
        r, t = medir_njit(plano, a.reps)
        W, T = r["W"], r["T"]
        res["propio_cpu_sin_etiquetas"] = t
        print(f"Propio CPU compilada sin etiquetas: censo {sec.seg(t['censo_s'])}")
    res["W"], res["T"], res["caminos_inducidos"] = W, T, W - 3 * T

    carpeta = base + "_g2miner_tmp"
    try:
        prefijo = exportar_g2miner(csr, carpeta)
        if usa_gpu:
            try:
                g = medir_g2miner(a.g2miner_gpu, prefijo, a.reps, a.timeout)
                g["correcto"] = coincide(g["cuentas"], W, T)
                res["g2miner_gpu"] = g
                pg = res["propio_gpu_sin_etiquetas"]
                res["aceleracion_gpu_kernels"] = g["tiempo_s"] / pg["kernels_s"]
                res["aceleracion_gpu_censo"] = g["tiempo_s"] / pg["censo_s"]
                print(f"G2Miner GPU: {sec.seg(g['tiempo_s'])} | correcto: {g['correcto']} | "
                      f"G2Miner / propio: {res['aceleracion_gpu_kernels']:.2f}x (kernels), "
                      f"{res['aceleracion_gpu_censo']:.2f}x (censo)")
            except (RuntimeError, subprocess.TimeoutExpired) as e:
                res["g2miner_gpu"] = {"error": str(e)[-3000:]}
                print(f"G2Miner GPU falló:\n{str(e)[-1500:]}")
        if a.cpu:
            env = dict(os.environ, OMP_NUM_THREADS=str(a.hilos))
            g = medir_g2miner(a.g2miner_cpu, prefijo, a.reps, a.timeout, env)
            g["correcto"] = coincide(g["cuentas"], W, T)
            g["hilos"] = a.hilos
            res["g2miner_cpu"] = g
            res["aceleracion_cpu"] = g["tiempo_s"] / res["propio_cpu_sin_etiquetas"]["censo_s"]
            print(f"G2Miner CPU ({a.hilos} hilos): {sec.seg(g['tiempo_s'])} | correcto: {g['correcto']} | "
                  f"G2Miner / propio: {res['aceleracion_cpu']:.2f}x")
    finally:
        shutil.rmtree(carpeta, ignore_errors=True)
    with open(base + "_g2miner.json", "w") as f:
        json.dump(res, f, indent=2, default=str)


if __name__ == "__main__":
    main()
