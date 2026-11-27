"""Kappa de Cohen propio para la anotación a ciegas del lector 8 — tesis-revision (Claude). BORRADOR: se fija contra el protocolo de
tesis-dataset antes del sorteo (categorías, orden, pesos, unidad de remuestreo y exclusiones); no se corre sobre anotaciones hasta entonces.

Definiciones (estándar):
- Matriz de confusión O (k × k) entre la etiqueta en uso (filas) y la de la anotadora (columnas), sobre los ítems con las dos definidas.
- Esperada E = (marginal de filas ⊗ marginal de columnas) / n.
- Pesos de desacuerdo: nominal w_ij = 1[i ≠ j]; lineal w_ij = |i − j| / (k − 1); cuadrático w_ij = ((i − j) / (k − 1))^2.
- κ_w = 1 − Σ w·O / Σ w·E (con pesos nominales es el κ de Cohen sin ponderar).
- IC 95 %: bootstrap percentil sobre ítems (o sobre la unidad que fije el protocolo), B remuestras con numpy default_rng(semilla).
Uso: python3 -I kappa_claude.py <items.json> <salida.json>
  items.json: {"categorias": [...en orden...], "unidad": "item"|<campo>, "B": 2000, "semilla": 0,
               "items": [{"id": ..., "ref": <cat>, "anot": <cat>, <campo de unidad opcional>}]}
"""
import hashlib, json, sys
from pathlib import Path

import numpy as np


def matriz(ref, anot, k):
    O = np.zeros((k, k), dtype=np.float64)
    np.add.at(O, (ref, anot), 1.0)
    return O


def kappa(O, w):
    n = O.sum()
    if n == 0:
        return None
    E = np.outer(O.sum(1), O.sum(0)) / n
    den = (w * E).sum()
    return None if den == 0 else float(1.0 - (w * O).sum() / den)


def pesos(k):
    i, j = np.indices((k, k))
    lin = np.abs(i - j) / (k - 1) if k > 1 else np.zeros((k, k))
    return {'sin_ponderar': (i != j).astype(np.float64), 'lineal': lin, 'cuadratico': lin ** 2}


def main():
    raw = Path(sys.argv[1]).read_bytes(); P = json.loads(raw)
    cats = list(P['categorias']); k = len(cats); idx = {c: i for i, c in enumerate(cats)}
    its = [x for x in P['items'] if x.get('ref') in idx and x.get('anot') in idx]
    excl = len(P['items']) - len(its)
    ref = np.array([idx[x['ref']] for x in its]); anot = np.array([idx[x['anot']] for x in its])
    unidad = P.get('unidad', 'item')
    grupos = (np.arange(len(its)) if unidad == 'item'
              else np.unique([str(x[unidad]) for x in its], return_inverse=True)[1])
    ng = grupos.max() + 1 if len(its) else 0
    miembros = [np.flatnonzero(grupos == g) for g in range(ng)]
    W = pesos(k); O = matriz(ref, anot, k)
    R = {'entrada_sha256': hashlib.sha256(raw).hexdigest(), 'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
         'categorias': cats, 'n_items': len(its), 'excluidos_sin_par_definido': excl, 'unidad_remuestreo': unidad, 'n_unidades': int(ng),
         'matriz': O.astype(int).tolist(), 'acuerdo_observado': float(np.trace(O) / O.sum()) if O.sum() else None}
    rng = np.random.default_rng(int(P.get('semilla', 0))); B = int(P.get('B', 2000))
    boot = {m: [] for m in W}
    for _ in range(B):
        sel = np.concatenate([miembros[g] for g in rng.integers(0, ng, ng)]) if ng else np.array([], dtype=int)
        Ob = matriz(ref[sel], anot[sel], k)
        for m, w in W.items():
            boot[m].append(kappa(Ob, w))
    for m, w in W.items():
        bs = np.array([x for x in boot[m] if x is not None])
        R[m] = {'kappa': kappa(O, w), 'ic95': [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))] if len(bs) else None,
                'remuestras_validas': int(len(bs))}
    Path(sys.argv[2]).write_text(json.dumps(R, ensure_ascii=False, indent=1))
    print(json.dumps({m: R[m] for m in W}, ensure_ascii=False))


if __name__ == '__main__':
    main()
