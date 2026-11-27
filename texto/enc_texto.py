"""enc_texto.py: adenda 4 del miniprotocolo de encoders (ADENDA4.txt). Nombre de la clase como consulta (torres de texto de SigLIP 2
y CLIP) y fusión con skDINO-WS (RRF k = 60 y convexa min-max α = 0,85 sobre el texto). tesis-algoritmos, 27 nov 2026.
CPU, fp32. No recalcula imágenes: usa los vectores globales por frame ya admitidos (globales.npz de
siglip2-so y clip-l14) y los puntajes publicados de skDINO-WS (cls-frame y exact-patch de la semilla 0).
Control: con esos vectores globales y los de los bocetos (Qg), G·Qg repite los puntajes admitidos <e>-cls (|dif| ≤ 1e-5).
Uso: python -I enc_texto.py --salida DIR   (DIR nuevo; escribe texto.npz y registro.json)
"""
import argparse, hashlib, json, os, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

DATOS = Path(os.environ.get("TESIS_DATOS", "datos"))
W8 = DATOS / 'vidvrd_anotado/rehacer_encoder/ws/enm8'
BASE = W8 / 'encoders_20261126'
META330 = (W8 / 'eval_e1e2_v5' / 'L' / 'entradas' / 'meta330.json', '4ae06b8890912c6795a1b20fc022587a6e07376d46aadc70cca80f3e3db1afdf')
GR = (DATOS / 'vidvrd_anotado/muestreo/rehacer_ws_enm8v5_e1e2_L/semilla0/puntajes_G_R.npz',
      'c1d6a82db5a55ce821bc6d7d20a1c8dd21e2f194c6cbdfd3fa7afd90fd2d7035')
SIGLIP = BASE / 'recursos' / 'hf' / 'hub' / 'models--google--siglip2-so400m-patch16-naflex' / 'snapshots' / 'cc24074f717b612951c2dead130904ab9b65a81e'
CLIP = DATOS / 'cache/huggingface/hub/models--openai--clip-vit-large-patch14/snapshots/32bd64288804d66eefd0ccbe215aa642df71cc41'
ADENDA4 = '6cc56ec6941b56101d63e0807053288c56465c98ab1ae32ce7d6f2bcb4f12caa'   # ADENDA4.txt
INSUMOS = Path(__file__).with_name('insumos.json')
INSUMOS_SHA = '4ff159c8b71c4f0055608c5dd91c962e504c4bb05e6596e51d3bbd38d5a1895b'
K_RRF, ALFA = 60, 0.85
TORRES = {'siglip2': 'siglip2-so', 'clip': 'clip-l14'}


def sha(p, b=1 << 24):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for x in iter(lambda: f.read(b), b''):
            h.update(x)
    return h.hexdigest()


def plantilla(clase):
    n = clase.replace('_', ' ')
    return f"a photo of {'an' if n[0] in 'aeiou' else 'a'} {n}."


def textos(prompts):
    from transformers import AutoModel, AutoTokenizer, CLIPModel, CLIPTokenizer
    out = {}
    m = AutoModel.from_pretrained(str(SIGLIP), dtype=torch.float32).eval(); tok = AutoTokenizer.from_pretrained(str(SIGLIP))
    x = tok(prompts, padding='max_length', max_length=64, truncation=True, return_tensors='pt')
    with torch.no_grad():
        out['siglip2'] = F.normalize(m.get_text_features(**x).float(), dim=-1).numpy()
    m = CLIPModel.from_pretrained(str(CLIP), dtype=torch.float32).eval(); tok = CLIPTokenizer.from_pretrained(str(CLIP))
    x = tok(prompts, padding=True, return_tensors='pt')
    with torch.no_grad():
        out['clip'] = F.normalize(m.get_text_features(**x).float(), dim=-1).numpy()
    return out


def rangos(S):
    """Posición (desde 1) de cada fila en el ranking descendente de cada columna; empates por fila de G_R (orden estable)."""
    n, q = S.shape
    R = np.empty((n, q), np.int64)
    filas = np.arange(n)
    for j in range(q):
        o = np.lexsort((filas, -S[:, j]))
        R[o, j] = filas + 1
    return R


def minmax(S):
    lo, hi = S.min(0, keepdims=True), S.max(0, keepdims=True)
    if np.any(hi == lo):
        raise SystemExit('min-max indefinida en una consulta constante')
    return (S - lo) / (hi - lo)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--salida', required=True); a = ap.parse_args()
    out = Path(a.salida); out.mkdir(parents=False, exist_ok=False)
    t0 = time.time()
    if sha(META330[0]) != META330[1] or sha(GR[0]) != GR[1]:
        raise SystemExit('meta330 o puntajes_G_R distintos')
    q = json.loads(META330[0].read_bytes())['consultas']
    clases = [q['objeto_de_boceto'][b]['clase'] for b in q['bocetos']] + list(q['sketchy_clase'])
    if len(q['bocetos']) != 140 or len(q['sketchy_clase']) != 190 or len(set(clases)) != 33:
        raise SystemExit('consultas con otra forma')
    unicas = sorted(set(clases)); prompts = [plantilla(c) for c in unicas]; col = np.array([unicas.index(c) for c in clases])
    z0 = np.load(GR[0], allow_pickle=False)
    if sha(INSUMOS) != INSUMOS_SHA:
        raise SystemExit('insumos.json distinto del cotejado')
    insumos = json.loads(INSUMOS.read_bytes())
    for t, snapshot in [('siglip2', SIGLIP), ('clip', CLIP)]:
        ref = insumos[t]
        archivos = {**ref['tokenizador_y_config'], 'model.safetensors': ref['pesos']}
        if any(sha(snapshot / nombre) != esperado for nombre, esperado in archivos.items()):
            raise SystemExit(f'{t}: pesos, configuración o tokenizador distintos')
    T = textos(prompts)
    reg = {'insumos_sha256': INSUMOS_SHA, 'adenda4': ADENDA4, 'codigo_sha256': sha(__file__), 'plantillas': dict(zip(unicas, prompts)), 'k_rrf': K_RRF, 'alfa_texto': ALFA,
           'pesos': {f'{t}_model_safetensors': insumos[t]['pesos'] for t in TORRES},
           'globales': {}, 'control_globales': {}}
    M = {}
    for t, e in TORRES.items():
        d = BASE / e
        control_sha = sha(d / 'control.json')
        if control_sha != insumos[t]['control']:
            raise SystemExit(f'{e}: control distinto del informe de imagen admitido')
        ctl = json.loads((d / 'control.json').read_bytes())
        if sha(d / 'globales.npz') != ctl['salidas']['globales.npz'] or sha(d / 'puntajes.npz') != ctl['salidas']['puntajes.npz']:
            raise SystemExit(f'{e}: globales o puntajes distintos de control.json')
        g = np.load(d / 'globales.npz', allow_pickle=False); z = np.load(d / 'puntajes.npz', allow_pickle=False)
        if not (np.array_equal(z['video_id'], z0['video_id']) and np.array_equal(z['idx'], z0['idx'])):
            raise SystemExit(f'{e}: filas distintas de G_R')
        G = g['G'].astype(np.float64)
        texto = T[t]
        if (texto.dtype != np.float32 or texto.shape != (len(unicas), G.shape[1])
                or not np.isfinite(texto).all()
                or not np.allclose(np.linalg.norm(texto.astype(np.float64), axis=1), 1, atol=1e-5, rtol=0)):
            raise SystemExit(f'{t}: forma, tipo, finitud o norma de vectores de texto')
        dif = float(np.abs(G @ g['Qg'].astype(np.float64).T - z[f'{e}-cls']).max())
        reg['control_globales'][e] = {'max_abs_G_Qg_menos_cls_admitido': dif, 'conforme': dif <= 1e-5}
        if not np.isfinite(dif) or dif > 1e-5:
            raise SystemExit(f'{e}: los vectores globales no repiten los puntajes admitidos ({dif})')
        reg['globales'][e] = {'globales_npz': ctl['salidas']['globales.npz'], 'control_json': control_sha}
        M[f'texto-{t}'] = (G @ T[t].astype(np.float64).T)[:, col]
    B = {'cls': z0['cls-frame'].astype(np.float64), 'fb': z0['exact-patch'].astype(np.float64)}
    RB = {k: rangos(v) for k, v in B.items()}
    for t in TORRES:
        St = M[f'texto-{t}']; Rt = rangos(St)
        for b in B:
            M[f'rrf-{b}-{t}'] = 1.0 / (K_RRF + RB[b]) + 1.0 / (K_RRF + Rt)
            M[f'convexa-{b}-{t}'] = ALFA * minmax(St) + (1 - ALFA) * minmax(B[b])
    for k, v in M.items():
        if v.shape != (len(z0['idx']), 330) or not np.isfinite(v).all():
            raise SystemExit(f'{k}: forma o finitud')
    arr = M  # p123 y ambas fusiones reciben los mismos cosenos de texto en float64.
    np.savez(out / 'texto.npz', video_id=z0['video_id'], idx=z0['idx'], **arr)
    reg['metodos'] = sorted(arr); reg['salida'] = {'texto.npz': sha(out / 'texto.npz')}; reg['segundos'] = time.time() - t0
    (out / 'registro.json').write_text(json.dumps(reg, indent=1, ensure_ascii=False, allow_nan=False)); os.chmod(out / 'registro.json', 0o444)
    os.chmod(out / 'texto.npz', 0o444)
    print('LISTO', json.dumps({k: reg[k] for k in ('control_globales', 'salida', 'segundos')}), flush=True)


if __name__ == '__main__':
    main()
