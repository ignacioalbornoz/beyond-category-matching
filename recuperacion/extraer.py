"""Extrae tokens skDINO-WS de los candidatos de un video y de sus consultas, manteniendo el orden de entrada."""
# Extracts skDINO-WS tokens from the candidates of a video and from its queries, keeping the input order.
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision.transforms import v2

from muestreo import regla

WS = "e5ac661248734b566fdd4df5a95118f6053057b568c4adff82a11bcbd186f87b"


def cargar(ruta, pesos, dispositivo):
    with pesos.open("rb") as f:
        digest = hashlib.sha256()
        for parte in iter(lambda: f.read(4 << 20), b""):
            digest.update(parte)
    if digest.hexdigest() != WS:
        raise ValueError("el checkpoint difiere de skDINO-WS")
    spec = importlib.util.spec_from_file_location("skdino_externo", ruta)
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    modelo = modulo.S3birDinov3()
    estado = torch.load(pesos, weights_only=False, map_location="cpu")
    modelo.load_state_dict(estado.get("state_dict", estado), strict=True)
    return modelo.eval().to(dispositivo)


def lienzo(ruta, modalidad):
    with Image.open(ruta) as im:
        rgb = im.convert("RGB")
    ancho, alto = rgb.size
    if modalidad == "sketch" and ancho != alto:
        raise ValueError("el banco de consultas usa bocetos cuadrados")
    escala = 224 / min(ancho, alto)
    w, h = round(ancho * escala), round(alto * escala)
    redim = rgb.resize((w, h), Image.Resampling.LANCZOS)
    cw, ch = 16 * ((w + 15) // 16), 16 * ((h + 15) // 16)
    salida = Image.new("RGB", (cw, ch), color="white")
    salida.paste(redim, ((cw - w) // 2, (ch - h) // 2))
    return salida


def codificar(modelo, rutas, modalidad, dispositivo):
    convertir = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True),
                            v2.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
    if not rutas:
        raise ValueError("se requiere al menos una entrada por modalidad")
    globales, patches = [], []
    for inicio in range(0, len(rutas), 64):
        lote = torch.stack([convertir(lienzo(p, modalidad)) for p in rutas[inicio:inicio + 64]])
        with torch.no_grad():
            out = modelo(lote.to(dispositivo), dtype=modalidad, is_training=True)
        g = F.normalize(out["x_norm_clstoken"].float(), dim=-1)
        globales.append((g.half() if modalidad == "image" else g).cpu())
        if modalidad == "image":
            patches.append(F.normalize(out["x_norm_patchtokens"].float(), dim=-1).half().cpu())
    return torch.cat(globales), torch.cat(patches) if patches else None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("lista", type=Path, help="JSON con candidatos de un video, bocetos y banco opcional")
    ap.add_argument("salida", type=Path)
    ap.add_argument("--modelo", required=True, type=Path, help="dinov3_model.py suministrado por sus autores")
    ap.add_argument("--pesos", required=True, type=Path)
    ap.add_argument("--dispositivo", default="cpu", choices=("cpu", "cuda"))
    a = ap.parse_args()
    config = json.loads(a.lista.read_text())
    base = a.lista.resolve().parent
    frames = config["frames"]
    tiempos = np.array([f["segundo"] for f in frames], dtype="float64")
    if not len(tiempos) or not np.isfinite(tiempos).all() or tiempos[0] < 0 or np.any(np.diff(tiempos) <= 0):
        ap.error("los tiempos de los candidatos deben ser finitos, crecientes y no negativos")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    modelo = cargar(a.modelo, a.pesos, a.dispositivo)
    cls, patches = codificar(modelo, [base / f["archivo"] for f in frames], "image", a.dispositivo)
    conservados = regla(tiempos, F.normalize(cls.float(), dim=-1).numpy())
    consultas, _ = codificar(modelo, [base / f for f in config["bocetos"]], "sketch", a.dispositivo)
    ancho, alto = lienzo(base / frames[0]["archivo"], "image").size
    if (alto // 16) * (ancho // 16) != patches.shape[1]:
        ap.error("la grilla de patches no corresponde al lienzo de los candidatos")
    out = dict(cls=cls[conservados].numpy(), patches=patches[conservados].numpy(), consultas=consultas.numpy(),
               posicion_candidata=np.asarray(conservados), segundos=tiempos[conservados],
               grilla=np.array([alto // 16, ancho // 16]))
    if "banco" in config:
        banco, _ = codificar(modelo, [base / f for f in config["banco"]], "sketch", a.dispositivo)
        out["banco"] = banco.numpy()
    with a.salida.open("xb") as f:
        np.savez(f, **out)


if __name__ == "__main__":
    main()
