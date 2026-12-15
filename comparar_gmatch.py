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

BIN = os.path.expanduser(os.path.join("~", "fsm-tesis", "gmatch", "bin", "gmatch_labeled"))
RE_UNICO = re.compile(r"unique count: (\d+)")
RE_ETAPA = re.compile(r"# ([^,\n]+), time \(ms\): ([0-9.]+)\(host\), ([0-9.]+)\(kernel\)")
RE_TRANSF = re.compile(r"# Transfer time of the data graph, time \(ms\): ([0-9.]+)\(host\), ([0-9.]+)\(kernel\)")


def sin_etiquetas_arista(csr):
    return gpu.CSR(csr.offsets, csr.indices, csr.et_nodo, np.zeros_like(csr.et_arista),
                   list(csr.nombres_nodo), list(csr.nombres_arista[:1]), nombre=csr.nombre + "_E1")


def exportar_gmatch(csr, ruta):
    m = csr.nnz // 2
    if m >= 2 ** 31:
        raise SystemExit("gMatch guarda el número de aristas en int32; el grafo es demasiado grande.")
    with open(ruta, "wb") as f:
        np.array([csr.n, m], dtype=np.int32).tofile(f)
        csr.offsets.astype(np.uint64).tofile(f)
        csr.et_nodo.astype(np.int32).tofile(f)
        csr.indices.astype(np.int32).tofile(f)


def consultas(L):
    for c in range(L):
        for a in range(L):
            for b in range(a, L):
                yield ("camino", (c, a, b)), f"t 3 2\nv 0 {c} 2\nv 1 {a} 1\nv 2 {b} 1\ne 0 1\ne 0 2\n"
    for a in range(L):
        for b in range(a, L):
            for c in range(b, L):
                yield ("triangulo", (a, b, c)), f"t 3 3\nv 0 {a} 2\nv 1 {b} 2\nv 2 {c} 2\ne 0 1\ne 0 2\ne 1 2\n"


def clave_censo(tipo, etq, nn, na0):
    if tipo == "camino":
        c, a, b = etq
        return (nn[c],) + tuple(sorted(((na0, nn[a]), (na0, nn[b]))))
    return tuple(sorted((na0, nn[x]) for x in etq))


def ejecutar_consulta(binario, grafo, consulta, timeout):
    t0 = time.perf_counter()
    r = subprocess.run([binario, "-b", grafo, "-q", consulta], capture_output=True, text=True, timeout=timeout,
                       cwd=os.path.dirname(binario))
    pared = time.perf_counter() - t0
    u, tr = RE_UNICO.search(r.stdout), RE_TRANSF.search(r.stdout)
    etapas = [(n, float(h), float(k)) for n, h, k in RE_ETAPA.findall(r.stdout) if not n.startswith("Transfer time")]
    if r.returncode != 0 or not u or not etapas:
        raise RuntimeError(f"gMatch falló (código {r.returncode}):\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
    total = [e for e in etapas if e[0] == "Processing"]
    host, kern = (total[-1][1], total[-1][2]) if total else (sum(e[1] for e in etapas), sum(e[2] for e in etapas))
    return {"cuenta": int(u.group(1)), "proc_kernel_ms": kern, "proc_host_ms": host,
            "transf_host_ms": float(tr.group(1)) if tr else None, "pared_s": pared, "atajo": not total}


def medir_gpu(csr, cfg, reps, a):
    pre = c3.preparar(csr, orientar=False)
    cfg = c3.completar_memorias(cfg, pre["prep"])
    kw = dict(max_bloques=a.max_bloques, trabajo_max=a.trabajo_por_lanzamiento, preproceso="gpu")
    c3.censo3(csr, pre, cfg, **kw)
    corridas = [c3.censo3(csr, None, cfg, **kw) for _ in range(reps)]
    est = c3.estadisticas_corridas(corridas)
    kern = [c["tiempos"]["caminos"]["kernel_s"] + c["tiempos"]["triangulos"]["kernel_s"] for c in corridas]
    return corridas[-1], {"censo_s": est["censo"]["media"], "censo_sd_s": est["censo"]["desv"],
                          "kernels_s": float(np.mean(kern)), "extremo_s": est["extremo"]["media"], "config": cfg}


def mejor_config(csr, a):
    candidatos = []
    for mc in ("global", "shared"):
        for et in tri.ESTRATEGIAS:
            for mt in ("global", "shared"):
                cfg = c3.resolver_config(None, estrategia_caminos="combinatorio", memoria_caminos=mc,
                                         estrategia_tri=et, memoria_tri=mt)
                _, t = medir_gpu(csr, cfg, 2, a)
                candidatos.append((t["censo_s"], cfg))
    return medir_gpu(csr, min(candidatos, key=lambda x: x[0])[1], a.reps, a)


def medir_njit(csr, reps):
    import censo_3n_cpu_njit as cpu
    cpu.calentar()
    pre = c3.preparar(csr)
    cpu.censo3_njit(csr, pre, paralelo=True, estrategia_caminos="combinatorio")
    corridas = [cpu.censo3_njit(csr, pre, paralelo=True, estrategia_caminos="combinatorio") for _ in range(reps)]
    t = [r["tiempos"]["censo_s"] for r in corridas]
    return corridas[-1], {"censo_s": float(np.mean(t)), "censo_sd_s": float(np.std(t))}


def crear_parser():
    p = argparse.ArgumentParser(description="Compara el censo etiquetado de 3 nodos con gMatch (una consulta por patrón)")
    c3.agregar_args_grafo(p)
    c3.agregar_args_config(p)
    p.add_argument("--gmatch", default=BIN, help="Ruta al ejecutable gmatch_labeled")
    p.add_argument("--reps", type=int, default=5, help="Repeticiones medidas del censo propio, tras 1 de calentamiento")
    p.add_argument("--reps-gmatch", type=int, default=3, help="Ejecuciones de gMatch por patrón")
    p.add_argument("--timeout", type=float, default=600, help="Segundos máximos por consulta de gMatch")
    p.add_argument("--sin-gpu", action="store_true", help="Usa la CPU compilada como censo propio y no ejecuta gMatch")
    p.add_argument("--salida", default=os.path.join("resultados", "gmatch"))
    return p


def main():
    a = crear_parser().parse_args()
    usa_gpu = not a.sin_gpu and gpu.cuda.is_available()
    if usa_gpu and not (os.path.isfile(a.gmatch) and os.access(a.gmatch, os.X_OK)):
        raise SystemExit(f"No se encontró el ejecutable de gMatch: {a.gmatch}")
    os.makedirs(a.salida, exist_ok=True)
    original, _, _, _ = c3.cargar_grafo(a)
    csr = sin_etiquetas_arista(original)
    L = len(csr.nombres_nodo)
    nn, na0 = csr.nombres_nodo, csr.nombres_arista[0]
    base = os.path.join(a.salida, original.nombre.replace("/", "_"))
    lista = list(consultas(L))
    res = {"grafo": original.nombre, "n": int(csr.n), "m": int(csr.nnz // 2), "L": L,
           "E_original": len(original.nombres_arista), "E": 1, "consultas": len(lista)}
    print(f"{original.nombre}: n={csr.n:,} m={csr.nnz // 2:,} L={L}, sin etiquetas de arista | "
          f"{len(lista)} patrones = {len(lista)} consultas a gMatch")

    if usa_gpu:
        tri.calentar()
        propio, t = mejor_config(csr, a)
        res["propio"] = dict(t, dispositivo="gpu")
    else:
        propio, t = medir_njit(csr, a.reps)
        res["propio"] = dict(t, dispositivo="cpu_njit")
    no_ind = propio["caminos_no_inducidos"]
    tris = propio["triangulos"]
    print(f"Censo propio ({res['propio']['dispositivo']}): {sec.seg(res['propio']['censo_s'])}"
          + (f", kernels {sec.seg(res['propio']['kernels_s'])}" if usa_gpu else ""))

    carpeta = base + "_gmatch_tmp"
    os.makedirs(carpeta, exist_ok=True)
    try:
        ruta_grafo = os.path.abspath(os.path.join(carpeta, "grafo.bin"))
        exportar_gmatch(csr, ruta_grafo)
        filas, errores = [], []
        for i, ((tipo, etq), texto) in enumerate(lista):
            ruta_q = os.path.abspath(os.path.join(carpeta, f"q{i}.graph"))
            with open(ruta_q, "w") as f:
                f.write(texto)
            clave = clave_censo(tipo, etq, nn, na0)
            esperado = (no_ind if tipo == "camino" else tris).get(clave, 0)
            if not usa_gpu:
                filas.append({"tipo": tipo, "etiquetas": etq, "propio": esperado})
                continue
            try:
                corr = [ejecutar_consulta(a.gmatch, ruta_grafo, ruta_q, a.timeout) for _ in range(a.reps_gmatch)]
            except (RuntimeError, subprocess.TimeoutExpired) as e:
                errores.append({"tipo": tipo, "etiquetas": etq, "error": str(e)[-1500:]})
                print(f"  {tipo} {etq}: gMatch falló")
                continue
            fila = {"tipo": tipo, "etiquetas": etq, "propio": esperado, "gmatch": corr[-1]["cuenta"],
                    "proc_kernel_ms": float(np.mean([c["proc_kernel_ms"] for c in corr])),
                    "proc_host_ms": float(np.mean([c["proc_host_ms"] for c in corr])),
                    "transf_host_ms": float(np.mean([c["transf_host_ms"] or 0.0 for c in corr])),
                    "pared_s": float(np.mean([c["pared_s"] for c in corr]))}
            fila["correcto"] = fila["gmatch"] == esperado
            filas.append(fila)
            if (i + 1) % 10 == 0 or i + 1 == len(lista):
                print(f"  {i + 1}/{len(lista)} consultas")
        res["filas"], res["errores"] = filas, errores
        if usa_gpu and filas:
            sum_k = sum(f["proc_kernel_ms"] for f in filas) / 1e3
            sum_h = sum(f["proc_host_ms"] for f in filas) / 1e3
            sum_t = sum(f["transf_host_ms"] for f in filas) / 1e3
            sum_p = sum(f["pared_s"] for f in filas)
            malas = sum(1 for f in filas if not f["correcto"])
            res["gmatch"] = {"suma_proc_kernel_s": sum_k, "suma_proc_host_s": sum_h, "suma_transf_s": sum_t,
                             "suma_pared_s": sum_p, "patrones_distintos": malas, "fallidas": len(errores)}
            res["aceleracion_proc"] = sum_h / res["propio"]["censo_s"]
            res["aceleracion_pared"] = sum_p / res["propio"]["extremo_s"]
            print(f"gMatch, suma de {len(filas)} consultas: procesamiento {sec.seg(sum_h)} "
                  f"(GPU {sec.seg(sum_k)}), con carga y filtrado {sec.seg(sum_h + sum_t)}, pared {sec.seg(sum_p)}")
            print(f"Patrones distintos del censo propio: {malas} | consultas fallidas: {len(errores)}")
            print(f"gMatch / propio: {res['aceleracion_proc']:.1f}x (procesamiento vs censo), "
                  f"{res['aceleracion_pared']:.1f}x (pared vs extremo a extremo)")
    finally:
        shutil.rmtree(carpeta, ignore_errors=True)
    with open(base + "_gmatch.json", "w") as f:
        json.dump(res, f, indent=2, default=str)


if __name__ == "__main__":
    main()
