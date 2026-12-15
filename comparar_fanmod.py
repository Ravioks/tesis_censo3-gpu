import argparse
import json
import os
import re
import subprocess
import time

import numpy as np

import censo_3n as c3
import censo_3n_ref as sec
import censo_3n2a_gpu as gpu
import censo_3n3a_gpu as tri

MAX_COLOR_NODO = 15
MAX_COLOR_ARISTA = 7


def exportar_fanmod(csr, ruta):
    fila = np.repeat(np.arange(csr.n, dtype=np.int64), np.diff(csr.offsets))
    vecino = csr.indices.astype(np.int64)
    sel = vecino > fila
    u, v = fila[sel], vecino[sel]
    datos = np.column_stack((u + 1, v + 1, csr.et_nodo[u], csr.et_nodo[v], csr.et_arista[sel].astype(np.int64) + 1))
    np.savetxt(ruta, datos, fmt="%d", delimiter=" ")
    return len(u)


def ejecutar_fanmod(binario, entrada, salida, timeout):
    cmd = [binario, "-i", entrada, "-o", salida, "-s", "3", "-r", "0",
           "--vertex_colors", "--edge_colors", "--no_tree_estimate"]
    t0 = time.perf_counter()
    try:
        subprocess.run(cmd, check=True, timeout=timeout, stdout=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        return None, time.perf_counter() - t0
    return leer_tiempo_fanmod(salida), time.perf_counter() - t0


def leer_tiempo_fanmod(ruta):
    with open(ruta) as f:
        m = re.search(r"Enumeration took ([0-9.eE+-]+) seconds", f.read())
    return float(m.group(1)) if m else None


def leer_censo_fanmod(ruta, csr):
    nn, na = csr.nombres_nodo, csr.nombres_arista
    with open(ruta) as f:
        lineas = f.read().splitlines()
    i = lineas.index("ID,Adj-Matrix,Frequency") + 2
    inducidos, triangulos = {}, {}
    while i + 2 < len(lineas):
        if not lineas[i].strip():
            i += 1
            continue
        _, fila0, cuenta = lineas[i].split(",")
        filas = [fila0, lineas[i + 1].split(",")[1], lineas[i + 2].split(",")[1]]
        M = [[int(ch, 16) for ch in fila] for fila in filas]
        cuenta = int(cuenta)
        grado = [sum(1 for j in range(3) if j != k and M[k][j]) for k in range(3)]
        if sum(grado) == 6:
            clave = tuple(sorted((na[M[(k + 1) % 3][(k + 2) % 3] - 1], nn[M[k][k]]) for k in range(3)))
            triangulos[clave] = triangulos.get(clave, 0) + cuenta
        else:
            c = grado.index(2)
            e1, e2 = [j for j in range(3) if j != c]
            clave = (nn[M[c][c]],) + tuple(sorted(((na[M[c][e1] - 1], nn[M[e1][e1]]),
                                                   (na[M[c][e2] - 1], nn[M[e2][e2]]))))
            inducidos[clave] = inducidos.get(clave, 0) + cuenta
        i += 3
    return inducidos, triangulos


def diferencias(a, b):
    return sum(1 for k in set(a) | set(b) if a.get(k, 0) != b.get(k, 0))


def censo_gpu(csr, cfg, reps, a):
    tri.calentar()
    pre = c3.preparar(csr, orientar=False)
    cfg = c3.completar_memorias(cfg, pre["prep"])
    kw = dict(max_bloques=a.max_bloques, trabajo_max=a.trabajo_por_lanzamiento, preproceso="gpu")
    c3.censo3(csr, pre, cfg, **kw)
    corridas = [c3.censo3(csr, None, cfg, **kw) for _ in range(reps)]
    est = c3.estadisticas_corridas(corridas)
    return corridas[-1], {"censo_s": est["censo"]["media"], "censo_sd_s": est["censo"]["desv"],
                          "extremo_s": est["extremo"]["media"], "config": cfg}


def censo_njit(csr, paralelo, reps):
    import censo_3n_cpu_njit as cpu
    cpu.calentar()
    pre = c3.preparar(csr)
    cpu.censo3_njit(csr, pre, paralelo=paralelo, estrategia_caminos="combinatorio")
    corridas = [cpu.censo3_njit(csr, pre, paralelo=paralelo, estrategia_caminos="combinatorio") for _ in range(reps)]
    t = [r["tiempos"]["censo_s"] for r in corridas]
    return corridas[-1], {"censo_s": float(np.mean(t)), "censo_sd_s": float(np.std(t))}


def crear_parser():
    p = argparse.ArgumentParser(description="Compara el censo inducido de 3 nodos con FANMOD (enumeración ESU)")
    c3.agregar_args_grafo(p)
    c3.agregar_args_config(p)
    p.add_argument("--fanmod", default="fanmod_cmd", help="Ruta al ejecutable fanmod_cmd parchado")
    p.add_argument("--timeout", type=float, default=7200, help="Segundos máximos para FANMOD")
    p.add_argument("--reps", type=int, default=5, help="Repeticiones medidas del censo propio, tras 1 de calentamiento")
    p.add_argument("--sin-gpu", action="store_true", help="Usa solo la CPU compilada como censo propio")
    p.add_argument("--njit", action="store_true", help="Mide además la CPU compilada con 1 y con todos los hilos")
    p.add_argument("--salida", default=os.path.join("resultados", "fanmod"))
    return p


def main():
    a = crear_parser().parse_args()
    if not (os.path.isfile(a.fanmod) and os.access(a.fanmod, os.X_OK)):
        raise SystemExit(f"No se encontró el ejecutable de FANMOD: {a.fanmod}")
    os.makedirs(a.salida, exist_ok=True)
    csr, _, _, t_carga = c3.cargar_grafo(a)
    L, E = int(csr.et_nodo.max()) + 1, int(csr.et_arista.max()) + 1
    if L - 1 > MAX_COLOR_NODO or E > MAX_COLOR_ARISTA:
        raise SystemExit(f"FANMOD con k=3 admite hasta {MAX_COLOR_NODO + 1} etiquetas de nodo y "
                         f"{MAX_COLOR_ARISTA} de arista; este grafo tiene {L} y {E}.")
    base = os.path.join(a.salida, csr.nombre.replace("/", "_"))
    res = {"grafo": csr.nombre, "n": int(csr.n), "m": int(csr.nnz // 2), "L": L, "E": E, "t_carga_s": t_carga}

    if a.sin_gpu or not gpu.cuda.is_available():
        propio, t_propio = censo_njit(csr, True, a.reps)
        res["propio"] = dict(t_propio, dispositivo="cpu_njit")
    else:
        propio, t_propio = censo_gpu(csr, c3.config_desde_args(a), a.reps, a)
        res["propio"] = dict(t_propio, dispositivo="gpu")
    W, T = propio["W"], propio["T"]
    res["W"], res["T"], res["subgrafos_inducidos"] = W, T, W - 2 * T
    print(f"{csr.nombre}: n={csr.n:,} m={csr.nnz // 2:,} L={L} E={E} | subgrafos inducidos W-2T = {W - 2 * T:,}")
    print(f"Censo propio ({res['propio']['dispositivo']}): {sec.seg(res['propio']['censo_s'])}")

    if a.njit:
        for nombre, paralelo in (("njit_1", False), ("njit_todos", True)):
            r, t = censo_njit(csr, paralelo, 1 if not paralelo else a.reps)
            res[nombre] = t
            print(f"CPU compilada ({nombre}): {sec.seg(t['censo_s'])}")

    t0 = time.perf_counter()
    entrada = base + "_fanmod.txt"
    salida_fm = base + "_fanmod.out"
    try:
        exportar_fanmod(csr, entrada)
        res["t_exportar_s"] = time.perf_counter() - t0
        t_enum, t_pared = ejecutar_fanmod(a.fanmod, entrada, salida_fm, a.timeout)
    finally:
        if os.path.exists(entrada):
            os.remove(entrada)
    res["fanmod"] = {"enumeracion_s": t_enum, "pared_s": t_pared, "timeout": t_enum is None}
    if t_enum is None:
        res["aceleracion_minima_vs_fanmod"] = a.timeout / res["propio"]["censo_s"]
        print(f"FANMOD superó el límite de {sec.seg(a.timeout)} | "
              f"aceleración mínima: {res['aceleracion_minima_vs_fanmod']:.0f}x")
    else:
        ind_fm, tri_fm = leer_censo_fanmod(salida_fm, csr)
        res["fanmod"]["dif_inducidos"] = diferencias(ind_fm, propio["caminos_inducidos"])
        res["fanmod"]["dif_triangulos"] = diferencias(tri_fm, propio["triangulos"])
        res["fanmod"]["identico"] = res["fanmod"]["dif_inducidos"] == 0 and res["fanmod"]["dif_triangulos"] == 0
        res["fanmod"]["patrones"] = [len(ind_fm), len(tri_fm)]
        res["aceleracion_vs_fanmod"] = t_enum / res["propio"]["censo_s"]
        print(f"FANMOD: enumeración {sec.seg(t_enum)}, pared {sec.seg(t_pared)} | "
              f"idéntico al censo propio: {res['fanmod']['identico']} | "
              f"aceleración (enumeración / censo propio): {res['aceleracion_vs_fanmod']:.1f}x")
    with open(base + "_fanmod.json", "w") as f:
        json.dump(res, f, indent=2, default=str)


if __name__ == "__main__":
    main()
