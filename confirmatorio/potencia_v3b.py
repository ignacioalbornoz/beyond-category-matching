"""potencia_v3.py (tesis-dataset, 26 nov 2026). Potencia del confirmatorio v3 (sin anotación nueva; constancia 4cfde3be...), calculada
en el banco con los mismos 140 bocetos y la regla v3 de positivos (tramo propio del objeto en ImageNet-VidVRD; tramo_propio.py).

C1 v3: fuerza bruta (exact-patch) menos índice con la regla por largo (centroid-max, fila L de la enmienda 8, semilla 0) en Hit@10
del tramo propio. Agregación: bocetos -> objeto (media) -> clase (media) -> macro; bootstrap pareado por clase (B = 2.000).
Holm: familia C1 y C3 (m = 2, z = 2,241); si C3 pasa a descriptiva, m = 1 (z = 1,960). Se dan las dos.

Reparto: lizard y whale 5 cada una (recortes hechos); el resto lo más parejo posible entre las clases del banco con objetos libres,
con tope en lo libre; lo que sobra va a las clases con más libres (empate por nombre). Libres: pares_completos (a0acf15c...).
Proyección: (i) aproximación normal con componentes de varianza del banco; (ii) simulación del análisis completo: objetos
remuestreados dentro de su clase del banco (residuos inflados por sqrt(n/(n-1))), las clases de reserva toman el perfil de una
clase del banco sorteada; IC percentil por bootstrap al nivel de Holm; «mitad» = todos los valores corridos en -efecto/2.
Supuesto conservador: los 2 bocetos por objeto no reducen la varianza (en el banco casi todos los objetos tienen 1 boceto).
v3b (26 nov): la v3 sumaba dos veces la varianza dentro de la clase en la simulación (las medias por clase del banco ya llevan el
ruido de promediar 5 objetos, y se le agregaba el ruido nuevo). Modo «corregido»: las medias verdaderas por clase se acercan a la
media general para que su varianza sea la varianza entre clases estimada (v_entre); modo «sin_corregir»: la simulación de la v3,
conservadora, que se informa como sensibilidad.

Uso: python -I potencia_v3.py <filas_v3.json> <pares_completos.json> <holm_dataset.json> <salida.json>
"""
import hashlib
import json
import sys
from collections import defaultdict
from math import sqrt
from statistics import NormalDist

import numpy as np

SHA = {"pares": "a0acf15c129613be7e790672f456f4dcda1c127d3efc1256a22375c3c46d18e8",
       "holm": "01f44bacb12f6982a766d1d6e5c45d918af73c3ccc4685749d9b6d6de304830d"}
FB, L = "exact-patch", "centroid-max"
METODOS = ('cls-frame', 'exact-patch', 'centroid-max', 'approx-max', 'c2f-M3', 'c2f-rank')
B, S_SIM = 2000, 2000
ND = NormalDist()
Z = {m: ND.inv_cdf(1 - 0.05 / (2 * m)) for m in (1, 2)}
Q = {m: (100 * 0.05 / (2 * m), 100 * (1 - 0.05 / (2 * m))) for m in (1, 2)}
RESERVA = ("lizard", "whale")
TAMANOS = (74, 120, 180, 270)
SEMILLA_DATOS, SEMILLA_BOOT = 20261126, 20261127


def sha(p):
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def r3(x):
    from decimal import Decimal, ROUND_HALF_UP
    return str(Decimal(float(x)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))


def por_objeto(filas, metodo, medida):
    acc = defaultdict(list)
    for f in filas:
        acc[(f["clase"], f["objeto"])]
        v = f["m"][metodo][medida]
        if v is not None:
            acc[(f["clase"], f["objeto"])].append(float(v))
    return {k: (sum(v) / len(v) if v else None) for k, v in acc.items()}


def dif_objetos(filas, medida, a=FB, b=L):
    oa, ob = por_objeto(filas, a, medida), por_objeto(filas, b, medida)
    assert oa.keys() == ob.keys() and all((oa[k] is None) == (ob[k] is None) for k in oa)
    return {k: oa[k] - ob[k] for k in oa if oa[k] is not None}


def por_clase(d):
    g = defaultdict(list)
    for (c, _), v in d.items():
        g[c].append(v)
    return {c: np.array(g[c]) for c in sorted(g)}


def ic_clase(grupos, semilla=0):
    m = np.array([g.mean() for g in grupos.values()])
    idx = np.random.default_rng(semilla).integers(0, len(m), size=(B, len(m)))
    lo, hi = np.percentile(m[idx].mean(axis=1), [2.5, 97.5])
    return float(m.mean()), float(lo), float(hi)


def componentes(grupos):
    gs = list(grupos.values())
    medias = np.array([g.mean() for g in gs]); n = np.array([len(g) for g in gs])
    v_w = float(sum(((g - g.mean()) ** 2).sum() for g in gs) / (n.sum() - len(gs)))
    v_m = float(medias.var(ddof=1)); v_b = max(0.0, v_m - v_w * float(np.mean(1.0 / n)))
    todos = np.concatenate(gs)
    return dict(n_objetos=int(n.sum()), n_clases=len(gs), efecto_clase=float(medias.mean()), efecto_objeto=float(todos.mean()),
                v_dentro=v_w, v_medias_clase=v_m, v_entre=v_b, icc=v_b / (v_b + v_w), de_objeto=float(todos.std(ddof=1)))


def reparto(total, libres):
    asign = {c: 5 for c in RESERVA}
    tope = {c: v for c, v in libres.items() if v > 0}
    for c in tope:
        asign[c] = 0
    resto = total - 5 * len(RESERVA)
    while resto > 0:
        ab = [c for c in tope if asign[c] < tope[c]]
        assert ab, "no caben"
        q = resto // len(ab)
        if q == 0:
            for c in sorted(ab, key=lambda c: (-tope[c], c))[:resto]:
                asign[c] += 1
            break
        for c in ab:
            dar = min(q, tope[c] - asign[c]); asign[c] += dar; resto -= dar
    return asign


def main():
    rf, rq, rh, rs = sys.argv[1:5]
    for p, k in ((rq, "pares"), (rh, "holm")):
        assert sha(p) == SHA[k], f"huella distinta en {p}"
    F = json.load(open(rf)); filas = F["filas"]; holm = json.load(open(rh)); pares = json.load(open(rq))
    sal = {"autor": "tesis-dataset (Claude), implementación propia", "script_sha256": sha(__file__),
           "entradas": {"filas_v3": [rf, sha(rf)], "pares": [rq, SHA["pares"]], "holm": [rh, SHA["holm"]]},
           "numpy": np.__version__, "python": sys.version.split()[0], "z": Z, "B": B, "S_sim": S_SIM,
           "semillas": {"control_e_ic": 0, "datos": SEMILLA_DATOS, "bootstrap_simulado": SEMILLA_BOOT}}

    # control: Hit@10 del objeto con las etiquetas del banco reproduce el IC publicado (índice menos fuerza bruta)
    pub = next(c for c in holm["contrastes"] if c["medida_json"] == "P1_objeto_hit10")
    g = por_clase({k: -v for k, v in dif_objetos(filas, "hit_banco").items()})
    dif, lo, hi = ic_clase(g)
    err = max(abs(dif - pub["diferencia_cm_menos_ep"]), abs(lo - pub["ic95"][0]), abs(hi - pub["ic95"][1]))
    assert err <= 1e-12, err
    sal["control_ic_publicado_hit_banco"] = {"dif_L_menos_FB": dif, "ic95": [lo, hi], "max_dif": err}

    # banco con la regla v3
    banco = {}
    for medida in ("hit_tramo", "ap_tramo", "hit_banco", "ap_banco"):
        g = por_clase(dif_objetos(filas, medida))
        d_, lo, hi = ic_clase(g)
        banco[medida] = dict(componentes(g), fb_menos_L=d_, ic95=[lo, hi], r3=[r3(d_), r3(lo), r3(hi)])
    macro = {}
    for medida in ("hit_tramo", "hit_banco", "ap_tramo", "ap_banco"):
        macro[medida] = {}
        for m in METODOS:
            pc = defaultdict(list)
            for (c, _), v in por_objeto(filas, m, medida).items():
                if v is not None:
                    pc[c].append(v)
            macro[medida][m] = float(np.mean([np.mean(v) for v in pc.values()]))
    obj = F["objetos"]
    banco["macro_por_metodo"] = macro
    banco["objetos_con_positivos_del_banco_fuera_del_tramo"] = sum(1 for o in obj.values() if o["frames_guardados_positivos_banco_fuera_del_tramo"] > 0)
    banco["objetos_sin_frames_guardados_del_tramo"] = sum(1 for o in obj.values() if o["frames_guardados_tramo_propio"] == 0)
    banco["frames_tramo_mediana_min_max"] = np.percentile([o["frames_guardados_tramo_propio"] for o in obj.values()], [50, 0, 100]).tolist()
    sal["banco"] = banco

    # reparto
    dib = {(q["dibujado_video_id"], q["dibujado_tid"]) for q in pares}
    cand, excl = defaultdict(set), set()
    for q in pares:
        o = (q["video_id"], q["tid"]); cand[q["clase"]].add(o)
        if q["categoria"] in ("mismo", "modelo_otro_color", "dudoso"):
            excl.add(o)
    libres = {c: len(cand[c] - dib - excl) for c in sorted(cand)}
    assert sum(libres.values()) == 1740
    sal["libres"] = libres
    reps = {n: reparto(n, libres) for n in TAMANOS}
    sal["repartos"] = reps

    # proyección
    b = banco["hit_tramo"]
    theta = b["efecto_clase"]
    analitica, simulada = {}, {"corregido": {}, "sin_corregir": {}}
    encoger = sqrt(b["v_entre"] / b["v_medias_clase"])
    por_cl = {c: v for c, v in por_clase(dif_objetos(filas, "hit_tramo")).items()}
    clases_banco = sorted(por_cl)
    for n, rep in reps.items():
        nc = np.array([v for v in rep.values() if v > 0], float); K = len(nc)
        se_c = sqrt((b["v_entre"] + b["v_dentro"] * float(np.mean(1 / nc))) / K)
        se_o = b["de_objeto"] / sqrt(n)
        analitica[n] = {f"{u}_m{m}": dict(se=se, semiancho=Z[m] * se, potencia_banco=ND.cdf(theta / se - Z[m]),
                                          potencia_mitad=ND.cdf(theta / 2 / se - Z[m]))
                        for u, se in (("clase", se_c), ("objeto", se_o)) for m in (1, 2)}
        analitica[n]["n_clases"] = K
        for modo, k_enc in (("corregido", encoger), ("sin_corregir", 1.0)):
            rng = np.random.default_rng([SEMILLA_DATOS, n]); rngb = np.random.default_rng([SEMILLA_BOOT, n])
            lo = {(u, m): [] for u in ("clase", "objeto") for m in (1, 2)}; hi = {k: [] for k in lo}
            for _ in range(S_SIM):
                cls_m, obj_v = [], []
                for c, n_c in rep.items():
                    if n_c == 0:
                        continue
                    pool = por_cl[c] if c in por_cl else por_cl[clases_banco[rng.integers(len(clases_banco))]]
                    mu = pool.mean(); f = sqrt(len(pool) / (len(pool) - 1))
                    x = theta + k_enc * (mu - theta) + f * (pool[rng.integers(len(pool), size=n_c)] - mu)
                    cls_m.append(x.mean()); obj_v.extend(x.tolist())
                for u, v in (("clase", np.array(cls_m)), ("objeto", np.array(obj_v))):
                    bs = v[rngb.integers(0, len(v), size=(B, len(v)))].mean(axis=1)
                    for m in (1, 2):
                        a_, b_ = np.percentile(bs, Q[m]); lo[(u, m)].append(a_); hi[(u, m)].append(b_)
            simulada[modo][n] = {}
            for (u, m), l_ in lo.items():
                l_ = np.array(l_); h_ = np.array(hi[(u, m)])
                pb, pm = float(np.mean(l_ > 0)), float(np.mean(l_ - theta / 2 > 0))
                simulada[modo][n][f"{u}_m{m}"] = dict(potencia_banco=pb, potencia_mitad=pm, ee_mc=[sqrt(pb * (1 - pb) / S_SIM), sqrt(pm * (1 - pm) / S_SIM)],
                                               semiancho_mediana=float(np.median((h_ - l_) / 2)))
    sal["efecto_banco_usado"] = theta
    sal["analitica"] = analitica
    sal["simulada"] = simulada
    sal["factor_encoger_medias_clase"] = encoger
    with open(rs, "x") as f:
        json.dump(sal, f, ensure_ascii=False, indent=1)
    print(json.dumps({"banco_hit_tramo": banco["hit_tramo"], "macro": macro, "analitica": analitica, "simulada": simulada},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
