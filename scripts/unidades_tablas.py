"""Genera cifras_tablas.tex a partir de las macros de cifras*.tex.

Para cada macro \\numX con unidad de tiempo, energía o razón define variantes
sin unidad, para que cada tabla use una sola unidad por columna:

  \\tMsX    tiempo en ms          \\tSX    tiempo en s
  \\tMsSdX  ms, 2 cifras signif.  \\tSSdX  s, 2 cifras signif.
  \\tJX     energía en J con separador de miles
  \\tXX     razón con a lo más 3 cifras significativas

La conversión s <-> ms solo corre la coma decimal, así que no cambia la
precisión de la macro original. El redondeo nunca agrega cifras.

Uso (desde la carpeta del artículo): python scripts/unidades_tablas.py
"""
import re
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

FUENTES = ["cifras.tex", "cifras_cugraph.tex", "cifras_energia.tex", "cifras_comparacion.tex"]
PATRON = re.compile(r"\\newcommand\{\\num([A-Za-z]+)\}\{([^}]*)\}")


def a_decimal(texto):
    return Decimal(texto.replace(",", ""))


def con_miles(d):
    signo = "-" if d < 0 else ""
    d = abs(d)
    texto = format(d, "f")
    entero, _, frac = texto.partition(".")
    entero = f"{int(entero):,}"
    return signo + entero + ("." + frac if frac else "")



def redondear(d, n):
    if d == 0:
        return d
    if len(d.as_tuple().digits) <= n:
        return d
    exp = d.adjusted() - n + 1
    q = Decimal(1).scaleb(exp)
    r = d.quantize(q, rounding=ROUND_HALF_UP)
    return r.quantize(Decimal(1)) if exp >= 0 else r


def main():
    raiz = Path(__file__).resolve().parent.parent
    salida = ["% Generado por scripts/unidades_tablas.py a partir de cifras*.tex; no editar a mano."]
    for nombre in FUENTES:
        for clave, valor in PATRON.findall((raiz / nombre).read_text(encoding="utf-8")):
            m = re.fullmatch(r"(-?[\d,]*\.?\d+)\\,(ms|s|J)", valor)
            if m:
                num, unidad = a_decimal(m.group(1)), m.group(2)
                if unidad == "J":
                    salida.append(f"\\newcommand{{\\tJ{clave}}}{{{con_miles(num)}}}")
                    continue
                ms = num if unidad == "ms" else num * 1000
                s = num if unidad == "s" else num / 1000
                s = s.normalize() if unidad == "ms" else s
                ms = ms.normalize() if unidad == "s" else ms
                if unidad == "s" and ms == ms.to_integral_value():
                    ms = ms.quantize(Decimal(1))
                salida.append(f"\\newcommand{{\\tMs{clave}}}{{{con_miles(ms)}}}")
                salida.append(f"\\newcommand{{\\tS{clave}}}{{{con_miles(s)}}}")
                salida.append(f"\\newcommand{{\\tMsSd{clave}}}{{{con_miles(redondear(ms, 2))}}}")
                salida.append(f"\\newcommand{{\\tSSd{clave}}}{{{con_miles(redondear(s, 2))}}}")
                continue
            m = re.fullmatch(r"(-?[\d,]*\.?\d+)\$\\times\$", valor)
            if m:
                d = a_decimal(m.group(1))
                salida.append(f"\\newcommand{{\\tX{clave}}}{{{con_miles(redondear(d, 3))}$\\times$}}")
    (raiz / "cifras_tablas.tex").write_text("\n".join(salida) + "\n", encoding="utf-8")
    print(f"cifras_tablas.tex: {len(salida) - 1} macros")


if __name__ == "__main__":
    main()
