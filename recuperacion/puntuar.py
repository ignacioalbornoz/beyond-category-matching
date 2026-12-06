"""Construye un índice para un video y puntúa los frames guardados desde tokens de imagen y de boceto."""
# Builds an index for a video and scores the saved frames from image and sketch tokens.
import argparse
from pathlib import Path

import numpy as np
import torch

import indice


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("entrada", type=Path, help="NPZ con cls, patches y consultas normalizados")
    parser.add_argument("salida", type=Path, help="nuevo NPZ de puntajes")
    parser.add_argument("--regla", choices=("largo", "fidelidad"), default="largo")
    parser.add_argument("--dispositivo", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()

    def tensor(archivo, clave, dimensiones):
        x = archivo[clave]
        if x.ndim != dimensiones or 0 in x.shape or x.dtype not in (np.float16, np.float32):
            parser.error(f"{clave}: dimensiones o tipo inválidos")
        if not np.isfinite(x).all():
            parser.error(f"{clave}: contiene un valor no finito")
        return torch.from_numpy(x.astype(np.float32, copy=False)).to(args.dispositivo)

    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    with np.load(args.entrada, allow_pickle=False) as datos, torch.no_grad():
        cls = tensor(datos, "cls", 2)
        patches = tensor(datos, "patches", 3)
        consultas = tensor(datos, "consultas", 2).T.contiguous()
        n, t, dim = patches.shape
        if cls.shape != (n, dim) or consultas.shape[0] != dim:
            parser.error("CLS, patches y consultas deben compartir las dimensiones de representación")
        if args.regla == "largo":
            k, _ = indice.k_por_largo(n * t)
            centros, grupos = indice.indice(patches.reshape(-1, dim), k)
        else:
            banco = tensor(datos, "banco", 2).T.contiguous()
            if banco.shape[0] != dim:
                parser.error("el banco de calibración tiene otra dimensión")
            res = indice.seleccionar(patches, banco, 0.80)
            k, centros, grupos = res["K"], res["C"], res["lab"]
        exacto = indice.exacto_banco(torch, patches, consultas)
        maximo = indice.puntuar(centros, grupos, n, t, consultas)
        salidas = {"K": np.array(k), "cls-frame": (cls @ consultas).cpu().numpy(),
                   "exact-patch": exacto.cpu().numpy(), "centroid-max": maximo.cpu().numpy(),
                   "c2f-rank": (maximo.double() + 1e-6 * exacto.double()).cpu().numpy()}
        with args.salida.open("xb") as f:
            np.savez(f, **salidas)


if __name__ == "__main__":
    main()
