import argparse
import glob
import json
import os

GRAFOS = {
    "ba_np_n1000000_k8_L3_E2": "BA",
    "aleatorio_np_n100000_m5000000_L3_E2": "ER",
    "completo_np_n1000_L3_E2": "KN",
    "com-LiveJournal": "LJ",
    "ogbn-mag": "MAG",
    "ogbn-products": "PROD",
}
PENDIENTE = r"\textbf{PENDIENTE}"


def t(s):
    if s < 1:
        v = s * 1e3
        return f"{v:.2f}\\,ms" if v < 100 else f"{v:.1f}\\,ms"
    if s < 1000:
        return f"{s:.3f}\\,s" if s < 10 else f"{s:.1f}\\,s"
    return f"{s:,.0f}\\,s"


def x(r):
    if r < 10:
        return f"{r:.2f}$\\times$"
    if r < 1000:
        return f"{r:.1f}$\\times$"
    return f"{r:,.0f}$\\times$"


def entero(n):
    return f"{n:,}"


def cargar(carpeta, sufijo):
    datos = {}
    for ruta in glob.glob(os.path.join(carpeta, f"*_{sufijo}.json")):
        with open(ruta) as f:
            d = json.load(f)
        if d["grafo"] in GRAFOS:
            datos[GRAFOS[d["grafo"]]] = d
    return datos


def consultas_gmatch(L):
    return L * L * (L + 1) // 2 + L * (L + 1) * (L + 2) // 6


def main():
    p = argparse.ArgumentParser(description="Macros LaTeX de la comparación con FANMOD, gMatch y G2Miner")
    p.add_argument("--raiz", default="resultados")
    p.add_argument("--salida", default=os.path.join("resultados", "cifras_comparacion.tex"))
    a = p.parse_args()
    fan = cargar(os.path.join(a.raiz, "fanmod"), "fanmod")
    gm = cargar(os.path.join(a.raiz, "gmatch"), "gmatch")
    g2 = cargar(os.path.join(a.raiz, "g2miner"), "g2miner")
    m = {}
    rangos = {k: [] for k in ("FanR", "FanRCpu", "FanT", "GmR", "GtGpuRNoHub", "GtCpuFast", "GtCpuOverGpu", "LabCost")}

    pat_fan = 0
    for g, d in fan.items():
        f = d["fanmod"]
        if f.get("timeout") or not f.get("identico"):
            continue
        r_gpu = f["enumeracion_s"] / d["propio"]["censo_s"]
        r_cpu = f["enumeracion_s"] / d["njit_1"]["censo_s"]
        m[f"{g}FanT"], m[f"{g}FanR"], m[f"{g}FanRCpu"] = t(f["enumeracion_s"]), x(r_gpu), x(r_cpu)
        m[f"{g}FanOwnT"], m[f"{g}FanOwnCpuT"] = t(d["propio"]["censo_s"]), t(d["njit_1"]["censo_s"])
        m[f"{g}FanSub"] = entero(d["subgrafos_inducidos"])
        rangos["FanR"].append(r_gpu)
        rangos["FanRCpu"].append(r_cpu)
        rangos["FanT"].append(f["enumeracion_s"])
        pat_fan += sum(f["patrones"])
    m["FanPatTotal"] = entero(pat_fan)
    m["FanGraphs"] = str(len(rangos["FanR"]))
    if "LJ" in fan and "MAG" in g2:
        tasa = fan["LJ"]["subgrafos_inducidos"] / fan["LJ"]["fanmod"]["enumeracion_s"]
        sub_mag = g2["MAG"]["W"] - 2 * g2["MAG"]["T"]
        m["FanRate"] = f"{tasa / 1e6:.2f}"
        m["MAGFanEstH"] = f"{sub_mag / tasa / 3600:.0f}"
        m["MAGSub"] = entero(sub_mag)

    q_ok = 0
    for g, d in gm.items():
        filas, errores = d.get("filas", []), d.get("errores", [])
        m[f"{g}GmQ"] = entero(d["consultas"])
        if errores or not filas or not all(f["correcto"] for f in filas):
            for k in ("GmT", "GmTF", "GmR", "GmOwnT"):
                m[f"{g}{k}"] = PENDIENTE
            continue
        s = d["gmatch"]
        r = s["suma_proc_host_s"] / d["propio"]["censo_s"]
        m[f"{g}GmT"], m[f"{g}GmTF"] = t(s["suma_proc_host_s"]), t(s["suma_proc_host_s"] + s["suma_transf_s"])
        m[f"{g}GmR"], m[f"{g}GmOwnT"] = x(r), t(d["propio"]["censo_s"])
        rangos["GmR"].append(r)
        q_ok += len(filas)
    m["GmQOk"] = entero(q_ok)
    m["GmGraphs"] = str(len(rangos["GmR"]))
    m["PRODGmQ"] = entero(consultas_gmatch(47))

    for g, d in g2.items():
        gg, gc = d["g2miner_gpu"], d["g2miner_cpu"]
        sin, con, cpu = d["propio_gpu_sin_etiquetas"], d["propio_gpu_etiquetado"], d["propio_cpu_sin_etiquetas"]
        r_k = gg["tiempo_s"] / sin["kernels_s"]
        r_cpu = gc["tiempo_s"] / cpu["censo_s"]
        sobre_gpu = gc["tiempo_s"] / sin["censo_s"]
        costo = con["censo_s"] / sin["censo_s"]
        m[f"{g}GtGpuT"], m[f"{g}GtOwnK"], m[f"{g}GtGpuR"] = t(gg["tiempo_s"]), t(sin["kernels_s"]), x(r_k)
        m[f"{g}GtCpuT"], m[f"{g}GtOwnCpu"], m[f"{g}GtCpuR"] = t(gc["tiempo_s"]), t(cpu["censo_s"]), x(r_cpu)
        m[f"{g}GtOwnC"], m[f"{g}OwnLab"], m[f"{g}LabCost"] = t(sin["censo_s"]), t(con["censo_s"]), x(costo)
        m[f"{g}GtOk"] = "yes" if gg["correcto"] and gc["correcto"] else "no"
        if g != "MAG":
            rangos["GtGpuRNoHub"].append(r_k)
        rangos["GtCpuFast"].append(1 / r_cpu)
        rangos["GtCpuOverGpu"].append(sobre_gpu)
        rangos["LabCost"].append(costo)
    m["GtGraphs"] = str(len(g2))
    m["GtAllOk"] = "yes" if all(d["g2miner_gpu"]["correcto"] and d["g2miner_cpu"]["correcto"] for d in g2.values()) else "no"

    for k, v in rangos.items():
        if v:
            f = t if k == "FanT" else x
            m[f"{k}Min"], m[f"{k}Max"] = f(min(v)), f(max(v))
    lineas = ["% Generado por cifras_comparacion.py a partir de resultados/{fanmod,gmatch,g2miner}. No editar a mano."]
    lineas += [f"\\newcommand{{\\numCmp{k}}}{{{v}}}" for k, v in sorted(m.items())]
    os.makedirs(os.path.dirname(a.salida) or ".", exist_ok=True)
    with open(a.salida, "w") as f:
        f.write("\n".join(lineas) + "\n")
    print("\n".join(lineas))


if __name__ == "__main__":
    main()
