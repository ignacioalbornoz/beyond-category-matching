"""
Métricas y agregación comunes de la enmienda 2 v6 (tesis-algoritmos, 5 nov 2026).
- ap_grupos: AP con empates agrupados = la de benchmarks/bbc_retrieval_eval_v1/metrics.py (ap_grouped) y la de
  muestreo_eval_v2.ap_unidades: suma sobre grupos de empate de aciertos·(aciertos acumulados)/(vistos acumulados), dividida
  por n_rel (que en el tiempo incluye las unidades relevantes sin frames guardados).
- auc: P(positivo > negativo) con empate = 1/2 (rangos promedio). −∞ es un valor válido (unidad positiva sin frames).
- ndcg10: ganancia 2^g − 1; dentro de un grupo de empate cada posición recibe la ganancia media del grupo; ideal = las 10
  mayores ganancias de TODAS las unidades del universo (ideal fijo), aunque no tengan frames guardados.
- hit10: probabilidad esperada de al menos un relevante entre los 10 primeros, con empates (= muestreo_eval_v2.hit10).
- Agregación: consulta → objeto (media) → clase (media) → macro. boot: d por clase, IC 95 % percentil, B = 2.000,
  np.random.default_rng(0) nuevo en cada comparación (= muestreo_eval_v2.boot). comparar: frente al mejor por macro
  (= exp8_eval.comparar).
"""
import collections, math
import numpy as np
from scipy.stats import rankdata

B = 2000


def _grupos(v):
    """inicios y fines de los grupos de empate de un vector ya ordenado (sirve con −∞)"""
    cut = np.nonzero(v[1:] != v[:-1])[0] + 1
    return np.r_[0, cut], np.r_[cut, len(v)]


def ap_grupos(sc, rel, n_rel=None):
    n_rel = int(rel.sum()) if n_rel is None else int(n_rel)
    if n_rel == 0 or len(sc) == 0:
        return None if n_rel == 0 else 0.0
    o = np.argsort(-sc, kind="stable"); v = sc[o]; r = rel[o].astype(np.int64)
    a, b = _grupos(v); hits = np.add.reduceat(r, a); width = b - a
    return float((hits * np.cumsum(hits) / np.cumsum(width)).sum() / n_rel)


def auc(pos, neg):
    if len(pos) == 0 or len(neg) == 0:
        return None
    rk = rankdata(np.r_[pos, neg]); n1, n0 = len(pos), len(neg)
    return float((rk[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ndcg10(sc, grado, k=10):
    """sc: puntaje por unidad (−∞ = sin frames guardados); grado: entero ≥ 0 por unidad."""
    gn = 2.0 ** grado.astype(float) - 1
    ideal_g = np.sort(gn)[::-1][:k]; d = 1 / np.log2(np.arange(2, k + 2))
    ideal = float((ideal_g * d[:len(ideal_g)]).sum())
    if ideal <= 0:
        return None
    o = np.argsort(-sc, kind="stable"); v = sc[o]; g = gn[o]; out = []
    a, b = _grupos(v)
    for i, j in zip(a, b):
        out += [float(g[i:j].mean())] * (j - i)
        if len(out) >= k:
            break
    out = np.array(out[:k])
    return float((out * d[:len(out)]).sum() / ideal)


def hit10(sc, rel, k=10):
    o = np.argsort(-sc, kind="stable"); v = sc[o]; r = rel[o]; n = 0
    a, b = _grupos(v)
    for i, j in zip(a, b):
        w = j - i; rr = int(r[i:j].sum())
        if n + w <= k:
            if rr:
                return 1.0
            n += w; continue
        m = k - n
        return 1.0 - math.comb(w - rr, m) / math.comb(w, m)
    return 0.0


def media(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return float(np.mean(xs)) if xs else None


def por_clase(filas, clave):
    """filas: [{"objeto", "clase", "m": {clave: valor}}] → {clase: media de las medias por objeto} (None si indefinida)"""
    obj = collections.defaultdict(list)
    for f in filas:
        obj[(f["clase"], f["objeto"])].append(f["m"].get(clave))
    cls = collections.defaultdict(list)
    for (c, _), v in obj.items():
        cls[c].append(media(v))
    return {c: media(v) for c, v in cls.items()}


def por_objeto(filas, clave):
    obj = collections.defaultdict(list)
    for f in filas:
        obj[f["objeto"]].append(f["m"].get(clave))
    return {o: media(v) for o, v in obj.items()}


def resumen(filas, clave):
    pc = por_clase(filas, clave); po = por_objeto(filas, clave)
    return {"macro": media(list(pc.values())), "por_clase": pc,
            "n_objetos_definidos": sum(1 for x in po.values() if x is not None), "n_objetos": len(po),
            "n_clases_definidas": sum(1 for x in pc.values() if x is not None)}


def boot(a, b):
    """d = a − b por clase (clases definidas en ambos), IC 95 % percentil, B = 2.000, default_rng(0)."""
    cl = sorted(c for c in set(a) & set(b) if a[c] is not None and b[c] is not None)
    d = np.array([a[c] - b[c] for c in cl])
    ix = np.random.default_rng(0).integers(0, len(cl), size=(B, len(cl))); bs = d[ix].mean(1)
    return {"d": float(d.mean()), "ic95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "n_clases": len(cl)}


def comparar(pc_por_metodo):
    """pc_por_metodo: {metodo: {clase: valor}} → mejor por macro (clases definidas en todos) y d frente al mejor."""
    clases = sorted(set.intersection(*(set(v) for v in pc_por_metodo.values())))
    clases = [c for c in clases if all(pc_por_metodo[m][c] is not None for m in pc_por_metodo)]
    macro = {m: float(np.mean([pc_por_metodo[m][c] for c in clases])) for m in pc_por_metodo}
    mejor = max(macro, key=macro.get)
    idx = np.random.default_rng(0).integers(0, len(clases), size=(B, len(clases)))
    vb = np.array([pc_por_metodo[mejor][c] for c in clases]); res = {"n_clases": len(clases), "mejor": mejor, "macro": macro,
                                                                      "frente_al_mejor": {}}
    for m in pc_por_metodo:
        if m == mejor:
            continue
        d = vb - np.array([pc_por_metodo[m][c] for c in clases]); bs = d[idx].mean(1)
        res["frente_al_mejor"][m] = {"diferencia": float(d.mean()), "ic95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                                     "clases_a_favor_del_mejor": int((d > 0).sum()), "empates": int((d == 0).sum())}
    return res


def autoprueba():
    # AP agrupada contra la definición de metrics.py, con empates
    sc = np.array([0.9, 0.8, 0.8, 0.7, 0.7, 0.7]); rel = np.array([0, 1, 0, 1, 1, 0], bool)
    esperado = (1 * 1 / 3 + 2 * 3 / 6) / 3
    assert abs(ap_grupos(sc, rel) - esperado) < 1e-12, ap_grupos(sc, rel)
    assert abs(ap_grupos(np.array([0.5, 0.5]), np.array([1, 0], bool)) - 0.5) < 1e-12
    assert ap_grupos(np.array([0.5]), np.array([1], bool), n_rel=2) == 0.5      # una relevante sin frames guardados
    assert auc(np.array([1.0, 0.5]), np.array([0.5, 0.0])) == (1 + 1 + 0.5 + 1) / 4
    assert auc(np.array([-np.inf]), np.array([0.0])) == 0.0 and auc(np.array([-np.inf]), np.array([-np.inf])) == 0.5
    assert auc(np.array([]), np.array([1.0])) is None
    g = np.array([2, 0, 1]); s = np.array([0.1, 0.9, 0.5])
    dd = 1 / np.log2(np.arange(2, 5)); ideal = 3 * dd[0] + 1 * dd[1]
    assert abs(ndcg10(s, g) - (0 * dd[0] + 1 * dd[1] + 3 * dd[2]) / ideal) < 1e-12
    assert abs(ndcg10(np.array([-np.inf, 0.2, 0.1]), g) - (0 * dd[0] + 1 * dd[1] + 3 * dd[2]) / ideal) < 1e-12
    assert hit10(np.arange(20.0), np.r_[np.zeros(19), 1].astype(bool)) == 1.0
    assert hit10(np.zeros(20), np.r_[np.zeros(19), 1].astype(bool)) == 0.5
    b = boot({"a": 0.5, "b": 0.7}, {"a": 0.5, "b": 0.6}); assert abs(b["d"] - 0.05) < 1e-12
    filas = [{"objeto": "o1", "clase": "c", "m": {"x": 1.0}}, {"objeto": "o1", "clase": "c", "m": {"x": 0.0}},
             {"objeto": "o2", "clase": "c", "m": {"x": None}}, {"objeto": "o3", "clase": "d", "m": {"x": 1.0}}]
    r = resumen(filas, "x"); assert r["por_clase"] == {"c": 0.5, "d": 1.0} and r["macro"] == 0.75 and r["n_objetos_definidos"] == 2
    print("autoprueba de métricas OK")


if __name__ == "__main__":
    autoprueba()
