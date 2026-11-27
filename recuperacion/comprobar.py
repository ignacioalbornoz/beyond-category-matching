"""Comprueba las dos reglas de K, el puntaje por frame y el reranking con vectores sintéticos en CPU."""
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from muestreo import regla
from reranking import hibrido


def main():
    rng = np.random.default_rng(27)

    def vectores(*dims):
        x = rng.standard_normal(dims).astype("float32")
        return x / np.linalg.norm(x, axis=-1, keepdims=True)

    p, c, q, b = vectores(6, 48, 32), vectores(6, 32), vectores(4, 32), vectores(8, 32)
    assert regla([0, .2, .4, .6, .8], np.array([[1, 0]] * 4 + [[0, 1]])) == [0, 3, 4]
    with TemporaryDirectory() as carpeta:
        base = Path(carpeta)
        np.savez(base / "entrada.npz", patches=p, cls=c, consultas=q, banco=b)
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
    print("OK: muestreo, las dos reglas de K y los puntajes por frame")


if __name__ == "__main__":
    main()
