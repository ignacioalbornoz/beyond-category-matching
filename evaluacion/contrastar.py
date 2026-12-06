"""Contraste pareado entre dos métodos del informe p123 en las clases con ambas medidas definidas."""
# Paired contrast between two methods of the p123 report on the classes with both measures defined.
import argparse
import json
from pathlib import Path

from p123_comun import boot


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("p123", type=Path)
    p.add_argument("metodo")
    p.add_argument("referencia")
    p.add_argument("--split", choices=("todo", "train", "test"), default="todo")
    p.add_argument("--lectura", default="principal")
    p.add_argument("--medida", default="P1_objeto_hit10")
    a = p.parse_args()
    filas = json.loads(a.p123.read_text())["splits"][a.split]["analisis"][a.lectura][a.medida]
    x, y = (filas[m]["por_clase"] for m in (a.metodo, a.referencia))
    comunes = sorted(c for c in x.keys() & y.keys() if x[c] is not None and y[c] is not None)
    contraste = boot(x, y) if comunes else {"d": None, "ic95": None, "n_clases": 0}
    print(json.dumps(dict(metodo=a.metodo, referencia=a.referencia, medida=a.medida, split=a.split,
                          lectura=a.lectura, clases=comunes, **contraste), ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
