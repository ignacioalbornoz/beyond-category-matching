"""Checks the two K rules, the per-frame scores and the reranking with synthetic vectors on the CPU."""
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

import indice
from muestreo import regla
from reranking import hibrido


def referencia(pc, cq, w, beta=0.05):
    """Raw sum and noisy-OR of one frame for one sketch, patch by patch; the regions come from a breadth-first search."""
    crudo = [max(a, 0.0) * max(b, 0.0) for a, b in zip(pc, cq)]
    p = {(i // w, i % w): min((x - beta) / (1 - beta), 1 - 1e-6) for i, x in enumerate(crudo) if x > beta}
    vistos, regiones = set(), []
    for inicio in p:
        if inicio in vistos:
            continue
        vistos.add(inicio)
        cola, mayor = [inicio], 0.0
        while cola:
            r, c = cola.pop()
            mayor = max(mayor, p[r, c])
            for v in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                if v in p and v not in vistos:
                    vistos.add(v)
                    cola.append(v)
        regiones.append(mayor)
    return sum(crudo), sum(-math.log(1 - x) for x in regiones), len(p) - len(regiones)


def main():
    rng = np.random.default_rng(27)

    def vectores(*dims):
        x = rng.standard_normal(dims).astype("float32")
        return x / np.linalg.norm(x, axis=-1, keepdims=True)

    p, c, q, b = vectores(6, 48, 32), vectores(6, 32), vectores(4, 32), vectores(8, 32)
    assert regla([0, .2, .4, .6, .8], np.array([[1, 0]] * 4 + [[0, 1]])) == [0, 3, 4]
    with TemporaryDirectory() as carpeta:
        base = Path(carpeta)
        np.savez(base / "entrada.npz", patches=p, cls=c, consultas=q, banco=b, grilla=[6, 8])
        for politica in ("largo", "fidelidad"):
            salida = base / (politica + ".npz")
            subprocess.run([sys.executable, str(Path(__file__).with_name("puntuar.py")),
                            str(base / "entrada.npz"), str(salida), "--regla", politica], check=True)
            with np.load(salida) as z:
                assert z["K"] == 16
                np.testing.assert_allclose(z["exact-patch"], (p @ q.T).max(1), atol=1e-6)
                np.testing.assert_allclose(z["cls-frame"], c @ q.T, atol=1e-6)
                esperado = z["centroid-max"].astype("float64") + 1e-6 * z["exact-patch"]
                np.testing.assert_allclose(z["c2f-rank"], esperado, rtol=0, atol=1e-12)
                top = np.argsort(-z["cls-frame"], axis=0, kind="stable")[:2]
                scores = hibrido(z["cls-frame"], z["exact-patch"], 2)
                np.testing.assert_array_equal(np.take_along_axis(scores, top, axis=0),
                                              np.take_along_axis(z["exact-patch"], top, axis=0))
                # The other scores need the index: it is rebuilt here and must give the same max over clusters.
                x = torch.from_numpy(p)
                if politica == "largo":
                    centros, grupos = indice.indice(x.reshape(-1, 32), indice.k_por_largo(6 * 48)[0])
                else:
                    res = indice.seleccionar(x, torch.from_numpy(b).T.contiguous(), 0.80)
                    centros, grupos = res["C"], res["lab"]
                centros, grupos, planos = centros.numpy().astype("float64"), grupos.numpy(), p.reshape(-1, 32).astype("float64")
                sim = centros @ q.T
                propia = (planos * centros[grupos]).sum(1)
                np.testing.assert_allclose(z["centroid-max"], sim[grupos].reshape(6, 48, -1).max(1), atol=1e-6)
                np.testing.assert_allclose(z["approx-max"], (propia[:, None] * sim[grupos]).reshape(6, 48, -1).max(1), atol=1e-6)
                mejores = np.argsort(-sim, axis=0, kind="stable")[:3]
                dentro = (grupos[:, None, None] == mejores[None]).any(1)
                fino = np.where(dentro, planos @ q.T, -1.0).reshape(6, 48, -1).max(1)
                np.testing.assert_allclose(z["c2f-M3"], fino, atol=1e-6)
                unidos = 0
                for f in range(6):
                    for j in range(4):
                        s, r, u = referencia(propia[f * 48:(f + 1) * 48], sim[grupos[f * 48:(f + 1) * 48], j], 8)
                        np.testing.assert_allclose([z["raw-sum"][f, j], z["noisy-or"][f, j]], [s, r], atol=1e-5)
                        unidos += u
                assert unidos and (z["noisy-or"] > 0).any()   # some regions have more than one patch
    print("OK: muestreo, las dos reglas de K y los puntajes por frame")


if __name__ == "__main__":
    main()
