"""Construye un índice para un video y puntúa los frames guardados desde tokens de imagen y de boceto."""
# Builds an index for a video and scores the saved frames from image and sketch tokens.
import argparse
from pathlib import Path

import numpy as np
import torch

import aditivas
import indice

M = 3   # clusters that coarse-to-fine keeps for each sketch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("entrada", type=Path, help="NPZ con cls, patches y consultas normalizados; grilla es opcional")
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
        consultas = tensor(datos, "consultas", 2).T   # a view, as in the archived runs: a copy changes the last bits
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
        planos = patches.reshape(-1, dim)
        sim = centros @ consultas                                    # centroids × sketches
        propia = (planos * centros[grupos]).sum(1, keepdim=True)     # each patch against its own centroid
        orden = sim.argsort(dim=0, descending=True, stable=True)
        rango = torch.empty_like(orden).scatter_(0, orden, torch.arange(len(sim), device=sim.device).unsqueeze(1).expand_as(sim))
        fino = (planos @ consultas).view(n, t, -1)                   # exact, only inside the M best clusters of each sketch
        fino = torch.where((rango[grupos] < M).view(n, t, -1), fino, torch.full_like(fino, -1.0)).amax(1)
        grilla = None
        if "grilla" in datos:
            forma = datos["grilla"]
            if forma.shape != (2,) or forma.dtype.kind not in "iu" or (forma <= 0).any():
                parser.error("grilla: se requieren dos enteros positivos (filas, columnas)")
            grilla = tuple(int(x) for x in forma)
            if grilla[0] * grilla[1] != t:
                parser.error("grilla: debe dar las filas y las columnas de los patches de cada frame")
        salidas = {"K": np.array(k), "cls-frame": (cls @ consultas).cpu().numpy(),
                   "exact-patch": exacto.cpu().numpy(), "centroid-max": maximo.cpu().numpy(),
                   "c2f-rank": (maximo.double() + 1e-6 * exacto.double()).cpu().numpy(),
                   "approx-max": (propia * sim[grupos]).view(n, t, -1).amax(1).cpu().numpy(), "c2f-M3": fino.cpu().numpy()}
        for nombre, x in aditivas.aditivas(planos, centros, grupos, n, t, consultas, grilla).items():
            salidas[nombre] = x.numpy()
        with args.salida.open("xb") as f:
            np.savez(f, **salidas)


if __name__ == "__main__":
    main()
