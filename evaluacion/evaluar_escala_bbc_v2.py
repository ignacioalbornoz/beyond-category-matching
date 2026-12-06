"""evaluar_escala_bbc_v2.py (tesis-dataset, 27 Nov 2026). v2, per Codex's observations (docs/EVALUADOR_ESCALA_BBC_REVISION_CODEX_20261127/,
DICTAMEN 2653acf3…) on v1 (3e925ab0…):
 (1) inputs validated before measuring: prefijos_bbc.json by fingerprint (9d0c31df…); bbc.npz with video_id, idx, rango_video, consultas
     and the three finite float32 matrices n_bbc × 140; each video at its assigned position in the frozen order; (video_id, idx) keys unique and in
     prefix and frame order; prefix videos without frames, reported. A PRODUCER MANIFEST (manifiesto_productor.json)
     identifies by fingerprint bbc.npz and each union_sq8_<t>.npz and fixes the fingerprints of the sequence of the 140 queries, of the keys of
     G_R and of the BBC keys of each size. Each union_sq8_<t>.npz carries its keys (gr_video_id, gr_idx, bbc_video_id, bbc_idx)
     and its queries, and they are checked against those sequences. A permutation of an identified file changes its fingerprint and is rejected;
 (2) full intrusion: simple fraction (numerator and denominator) of «BBC above the first positive» together with the macro, and paired
     contrasts among the four methods also for the two intrusion measures, with the same resamples;
 (3) +0 h always included; mandatory control against filas_v3.json; 140 distinct queries per method and size; pose support
     132/128/27; non-finite values rejected when serializing; the report separates inputs checked when read from expected fingerprints.
v1: evaluar_escala_bbc.py (tesis-dataset, 27 Nov 2026). Scale measures with real BBC distractors, without new annotation.
Frozen mini-protocol with its addenda 1 and 2: docs/MINIPROTOCOLO_ESCALA_BBC_SIN_ANOTACION_DATASET_20261126/ (442e45fb…),
ADENDA1 (1d528720…), ADENDA2 (20a49ede…); Codex's CONFORME in docs/ESCALA_BBC_SIN_ANOTACION_REVISION_CODEX_20261126/.

Inputs:
- G_R (16,702 saved frames), published scores of the L row (puntajes_G_R.npz c1d6a82d…): exact-patch, centroid-max and
  cls-frame; and hq-SQ8-1000 at +0 h from prueba.npz (1c41d0ab…), with the same keys and the same order.
- BBC (from tesis-algoritmos), optional: bbc.npz with video_id, idx, rango_video (position of the video in prefijos_bbc.json) and, per
  method, one matrix (n_bbc × 140) for exact-patch, centroid-max and cls-frame. hq-SQ8-1000, instead, is recomposed on the union
  at each size (addendum 2, §3): union_sq8_<size>.npz with «gr» (16,702 × 140) and «bbc» (n_bbc of the size × 140), in the row order
  of addendum 2.
Measures per sketch (140 sketches by drawers, columns 0 to 139), per method and size:
- object: positive = frame with a box of the drawn tid in its video; excluded = another frame of that video; negative = the rest, including
  BBC. Hit@10 over saved frames without excluded ones (C.hit10, ties); AP by runs over the full chronology (C.ap_grupos), each
  BBC video a single negative unit, denominator with all the relevant runs;
- same pose: positive = box of the tid with level «misma» (pose_tiempo_v4d); in the own video, a box with «parecida» or «otra» is
  negative and without a box or without a level, excluded; the rest, negative. Support: sketches with at least one saved «misma» frame;
- intrusion: BBC frames among the first 10 of the raw list (before exclusions), with expected value for the tie at the
  cutoff; and whether any BBC frame strictly exceeds the best saved positive of the object.
Aggregation sketch -> object -> class -> macro; percentile CI by class bootstrap (B = 2,000, seed 0, the same resamples for
all methods and sizes): each value, the change against +0 h and the differences between methods. Everything is descriptive.
Control: at +0 h, the object Hit@10 and AP of exact-patch, centroid-max and cls-frame must match per sketch with
filas_v3.json (268a44d0…).
Usage: python -I evaluar_escala_bbc_v2.py --salida X.json --filas-v3 filas_v3.json
For BBC prefixes, also pass --bbc bbc.npz --sq8-union-dir DIR --prefijos prefijos_bbc.json
--manifiesto manifiesto_productor.json --tamanos +1h,+5h,+20h,+60h.
"""
import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p123_etiquetas as E  # noqa: E402
import p123_comun as C  # noqa: E402

VA = E.VA
DIR_L = VA / "muestreo/rehacer_ws_enm8v5_e1e2_L/semilla0"
PRUEBA = VA / "muestreo/hq_eval_v3_20261126_prueba_eval/prueba.npz"
SHA = {"npz": "c1d6a82db5a55ce821bc6d7d20a1c8dd21e2f194c6cbdfd3fa7afd90fd2d7035",
       "prueba": "1c41d0abd23d712fd4fff6753b0f0d061fce6a3a9840b8486899be6ec9170df7",
       "p123_etiquetas.py": "11e2f3148392b61a051aa8fa27b5ce9cf72f6e6f1a4356ef17c11c3d2c264d1f",
       "p123_comun.py": "67cb5ebf8c7942de3e5ae30f02f39c7dd1a119d2d2504b294bcc1d6dc28e0ec5",
       "filas_v3": "268a44d053bbe880e13fd9b594d3cae3ab1675a1edcc6ded92c76631a05bc2a9",
       "prefijos": "9d0c31dfab662752ce3a99067aef69da66e91bfdaeabbb5c53ff07279d2d8d92"}
METODOS = ("exact-patch", "centroid-max", "cls-frame", "hq-SQ8-1000")
PREFIJOS = {"+1h": 58, "+5h": 271, "+20h": 1033, "+60h": 3139}
B = 2000


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def unidades(etq, tramo):
    """Literal copy from p123_regla.py: unit = run of the same value within the clip; -1 excluded."""
    ok = etq >= 0; nueva = np.ones(len(etq), bool)
    nueva[1:] = (tramo[1:] != tramo[:-1]) | (etq[1:] != etq[:-1]) | ~ok[:-1]
    nueva &= ok; u = np.cumsum(nueva) - 1; u[~ok] = -1
    val = np.full(int(nueva.sum()), -1, np.int64); val[u[ok]] = etq[ok]
    return u, val


class Rechazo(Exception):
    pass


def exigir(cond, msg):
    if not cond:
        raise Rechazo(msg)


def vector(npz, clave, tipo, n=None):
    exigir(clave in npz.files, f"falta el vector {clave}")
    v = npz[clave]
    exigir(v.ndim == 1 and (n is None or v.shape == (n,)), f"{clave}: forma inesperada {v.shape}")
    if tipo == "entero":
        exigir(v.dtype.kind in "iu" and (v >= 0).all(), f"{clave}: se esperan enteros no negativos")
        return v
    exigir(v.dtype.kind in "US", f"{clave}: se espera texto")
    return np.char.decode(v, "utf-8") if v.dtype.kind == "S" and len(v) else v.astype(str, copy=False)


def seccion(manifiesto, nombre):
    valor = manifiesto.get(nombre)
    exigir(isinstance(valor, dict), f"falta o es inválida la sección {nombre} del manifiesto")
    return valor


def huella_secuencia(items):
    return hashlib.sha256("\n".join(items).encode()).hexdigest()


def intrusion(sc, es_bbc, k=10):
    """BBC frames expected among the first k (tie at the cutoff by expected value)."""
    if len(sc) <= k:
        return float(es_bbc.sum())
    v = np.partition(-sc, k - 1)[k - 1] * -1                      # score at position k
    arriba = sc > v; empate = sc == v
    resto = k - int(arriba.sum())
    return float(es_bbc[arriba].sum() + resto * es_bbc[empate].sum() / empate.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida", required=True); ap.add_argument("--bbc"); ap.add_argument("--sq8-union-dir")
    ap.add_argument("--prefijos"); ap.add_argument("--tamanos", default="+0h"); ap.add_argument("--filas-v3", required=True)
    ap.add_argument("--manifiesto")
    a = ap.parse_args()
    try:
        correr(a)
    except (Rechazo, OSError, ValueError, EOFError, BadZipFile) as e:
        print("RECHAZO:", e); sys.exit(20)


def correr(a):
    exigir(not Path(a.salida).exists(), f"la salida ya existe: {a.salida}")
    verificados = {}
    aqui = Path(__file__).resolve().parent
    for f in ("p123_etiquetas.py", "p123_comun.py"):
        exigir(sha(aqui / f) == SHA[f], f"{f} con otra huella")
    exigir(sha(DIR_L / "puntajes_G_R.npz") == SHA["npz"] and sha(PRUEBA) == SHA["prueba"], "otras matrices del banco")
    tamanos = ["+0h"] + [t for t in a.tamanos.split(",") if t and t != "+0h"]
    exigir(all(t in PREFIJOS for t in tamanos[1:]), f"tamaño desconocido en {tamanos}")
    exigir(len(tamanos) == 1 or a.bbc, "faltan las entradas de BBC")
    datos = E.Datos()
    clips = json.load(open(VA / "clips_anotados.json"))["clips"]
    vids, idxs, tramo = [], [], []
    for c in clips:
        n = c["f1"] - c["f0"] + 1; vids += [c["video_id"]] * n; idxs += list(range(c["f0"], c["f1"] + 1)); tramo += [c["clip"]] * n
    vids = np.array(vids); idxs = np.array(idxs); tramo = np.array(tramo)
    gidx = {(v, int(i)): g for g, (v, i) in enumerate(zip(vids, idxs))}
    porv = collections.defaultdict(list)
    for g, v in enumerate(vids):
        porv[v].append(g)
    q = json.load(open(DIR_L / "meta.json"))["consultas"]; assert q["n_humanos"] == 140
    z = np.load(DIR_L / "puntajes_G_R.npz"); zp = np.load(PRUEBA)
    assert (z["video_id"] == zp["video_id"]).all() and (z["idx"] == zp["idx"]).all()
    g_kept = np.array([gidx[(v, int(i))] for v, i in zip(z["video_id"], z["idx"])])
    GR = {m: z[m][:, :140].astype(np.float64) for m in METODOS[:3]}
    GR["hq-SQ8-1000"] = zp["hq-SQ8-1000"][:, :140].astype(np.float64)
    consultas140 = list(q["bocetos"])
    exigir(sha(a.filas_v3) == SHA["filas_v3"], "filas_v3.json con otra huella")
    verificados["filas_v3"] = {"archivo": a.filas_v3, "sha256": SHA["filas_v3"]}
    f3 = sorted(json.load(open(a.filas_v3))["filas"], key=lambda fila: fila["j"])
    exigir([f["j"] for f in f3] == list(range(140)) and
           [f["boceto"] for f in f3] == consultas140, "nombres u orden de consultas de meta.json distintos de filas_v3")
    claves_gr = [f"{v}\t{int(i)}" for v, i in zip(z["video_id"], z["idx"])]
    bbc = None; sin_frames = {}
    if a.bbc:
        exigir(a.manifiesto and a.prefijos and a.sq8_union_dir, "faltan el manifiesto del productor, los prefijos o las uniones SQ8")
        exigir(sha(a.prefijos) == SHA["prefijos"], "prefijos_bbc.json con otra huella")
        verificados["prefijos"] = {"archivo": a.prefijos, "sha256": SHA["prefijos"]}
        pref = json.load(open(a.prefijos))
        exigir(all(pref["prefijos"][t]["n_videos"] == n for t, n in PREFIJOS.items()), "recuentos de prefijos distintos")
        rango_de = {v: k for k, v in enumerate(pref["orden"])}
        man = json.load(open(a.manifiesto)); verificados["manifiesto_productor"] = {"archivo": a.manifiesto, "sha256": sha(a.manifiesto)}
        exigir(isinstance(man, dict), "el manifiesto debe ser un objeto JSON")
        bbc_npz = seccion(man, "bbc_npz")
        bbc_claves = seccion(man, "bbc_claves_sha256")
        uniones = seccion(man, "union_sq8")
        exigir(man.get("prefijos_sha256") == SHA["prefijos"], "el manifiesto cita otros prefijos")
        exigir(man.get("consultas_sha256") == huella_secuencia(consultas140), "el manifiesto cita otras consultas")
        exigir(man.get("gr_claves_sha256") == huella_secuencia(claves_gr), "el manifiesto cita otras claves de G_R")
        hb = sha(a.bbc); exigir(bbc_npz.get("sha256") == hb, "bbc.npz no es el del manifiesto")
        verificados["bbc_npz"] = {"archivo": a.bbc, "sha256": hb}
        bz = np.load(a.bbc)
        for k in ("video_id", "idx", "rango_video", "consultas", *METODOS[:3]):
            exigir(k in bz.files, f"bbc.npz sin «{k}»")
        exigir(vector(bz, "consultas", "texto", 140).tolist() == consultas140, "bbc.npz con otras consultas o en otro orden")
        vid = vector(bz, "video_id", "texto")
        n = len(vid)
        idx_b = vector(bz, "idx", "entero", n)
        rg = vector(bz, "rango_video", "entero", n)
        for m in METODOS[:3]:
            exigir(bz[m].dtype == np.float32 and bz[m].shape == (n, 140), f"{m}: tipo o forma inesperados")
            exigir(np.isfinite(bz[m]).all(), f"{m}: puntajes no finitos")
        exigir(all(v in rango_de and rango_de[v] == r for v, r in zip(vid, rg)), "un video no está en el orden congelado o no tiene su rango")
        orden_ok = all((rg[k], idx_b[k]) < (rg[k + 1], idx_b[k + 1]) for k in range(n - 1))
        exigir(orden_ok, "claves de BBC repetidas o fuera del orden de prefijo y frame")
        bbc = {"rango": np.array(rg), "video": np.array(vid), "idx": np.array(idx_b), **{m: bz[m] for m in METODOS[:3]}}
        presentes = set(vid)
        for t in tamanos[1:]:
            sin_frames[t] = [v for v in pref["orden"][:PREFIJOS[t]] if v not in presentes]
            claves_t = [f"{v}\t{i}" for v, i, r in zip(vid, idx_b, rg) if r < PREFIJOS[t]]
            exigir(bbc_claves.get(t) == huella_secuencia(claves_t), f"{t}: el manifiesto cita otras claves de BBC")
    consultas = collections.defaultdict(list)
    for j, n in enumerate(q["bocetos"]):
        consultas[n.rsplit("__", 1)[0]].append(j)
    kept = np.zeros(len(vids), bool); kept[g_kept] = True

    # labels per drawn object (they do not depend on the size or the method)
    etiquetas = {}
    for d in sorted(datos.dib):
        v0, t0, c = datos.dib[d]
        obj = np.zeros(len(vids), np.int8); pose = np.zeros(len(vids), np.int8)
        niv = datos.niv[(d, v0, t0)]
        for g in porv[v0]:
            i = int(idxs[g]); caja = t0 in datos.cajas(v0, i)
            obj[g] = 1 if caja else -1
            n = niv.get(i, -1) if caja else -1
            pose[g] = 1 if n == 2 else (0 if n in (0, 1) else -1)
        etiquetas[d] = {"clase": c, "obj": unidades(obj, tramo), "pose": unidades(pose, tramo),
                        "obj_f": obj, "pose_f": pose, "con_pose": bool((kept & (pose == 1)).any())}

    filas = []
    for t in tamanos:
        if t == "+0h":
            sel = np.zeros(0, int)
        else:
            sel = np.flatnonzero(bbc["rango"] < PREFIJOS[t])
        nb = len(sel)
        bvid = bbc["video"][sel] if nb else np.zeros(0, str)
        _, bunit = np.unique(bvid, return_inverse=True) if nb else (None, np.zeros(0, int))
        nbu = int(bunit.max()) + 1 if nb else 0
        S = {}
        for m in METODOS:
            if m == "hq-SQ8-1000" and t != "+0h":
                ru = Path(a.sq8_union_dir) / f"union_sq8_{t}.npz"; hu = sha(ru)
                exigir(seccion(uniones, t).get("sha256") == hu, f"union_sq8_{t}.npz no es la del manifiesto")
                verificados[f"union_sq8_{t}"] = {"archivo": str(ru), "sha256": hu}
                uz = np.load(ru)
                for k in ("gr", "bbc", "gr_video_id", "gr_idx", "bbc_video_id", "bbc_idx", "consultas"):
                    exigir(k in uz.files, f"union_sq8_{t}.npz sin «{k}»")
                exigir(vector(uz, "consultas", "texto", 140).tolist() == consultas140, f"union_sq8_{t}: otras consultas u otro orden")
                for parte, videos, indices in (("gr", z["video_id"], z["idx"]), ("bbc", bvid, bbc["idx"][sel])):
                    n_filas = len(indices)
                    ids_union = vector(uz, f"{parte}_video_id", "texto", n_filas)
                    idx_union = vector(uz, f"{parte}_idx", "entero", n_filas)
                    exigir(np.array_equal(ids_union, videos) and np.array_equal(idx_union, indices),
                           f"union_sq8_{t}: claves de {parte} distintas")
                exigir(uz["gr"].dtype == np.float32 and uz["bbc"].dtype == np.float32, f"union_sq8_{t}: tipo inesperado")
                exigir(uz["gr"].shape == (len(g_kept), 140) and uz["bbc"].shape == (nb, 140), f"union_sq8_{t}: forma inesperada")
                exigir(np.isfinite(uz["gr"]).all() and np.isfinite(uz["bbc"]).all(), f"union_sq8_{t}: puntajes no finitos")
                S[m] = (uz["gr"].astype(np.float64), uz["bbc"].astype(np.float64))
            else:
                S[m] = (GR[m], bbc[m][sel].astype(np.float64) if nb else np.zeros((0, 140)))
        for d in sorted(etiquetas):
            et = etiquetas[d]
            for j in consultas[d]:
                for m in METODOS:
                    sg, sb = S[m][0][:, j], S[m][1][:, j]
                    r = {"tamano": t, "metodo": m, "objeto": d, "clase": et["clase"], "j": j}
                    for med in ("obj", "pose"):
                        if med == "pose" and not et["con_pose"]:
                            r[f"hit_{med}"] = r[f"ap_{med}"] = None; continue
                        u, val = et[med]; uu = u[g_kept]; ok = uu >= 0
                        rel = np.r_[val[uu[ok]] == 1, np.zeros(nb, bool)]
                        sc = np.r_[sg[ok], sb]
                        r[f"hit_{med}"] = C.hit10(sc, rel) if rel.any() else (0.0 if (val == 1).any() else None)
                        s_u = np.full(len(val), -np.inf); np.maximum.at(s_u, uu[ok], sg[ok])
                        s_b = np.full(nbu, -np.inf)
                        if nb:
                            np.maximum.at(s_b, bunit, sb)
                        pres = np.isfinite(s_u)
                        scu = np.r_[s_u[pres], s_b]; relu = np.r_[val[pres] == 1, np.zeros(nbu, bool)]
                        nrel = int((val == 1).sum())
                        r[f"ap_{med}"] = C.ap_grupos(scu, relu, nrel) if nrel else None
                    raw = np.r_[sg, sb]; es_b = np.r_[np.zeros(len(sg), bool), np.ones(nb, bool)]
                    r["intrusion_top10"] = intrusion(raw, es_b)
                    posit = et["obj_f"][g_kept] == 1
                    r["bbc_sobre_primer_positivo"] = float(nb > 0 and posit.any() and sb.max() > sg[posit].max())
                    filas.append(r)
        print(t, "listo", len(filas), flush=True)

    # coverage: 140 distinct queries per method and size
    for t in tamanos:
        for m in METODOS:
            js = [r["j"] for r in filas if r["tamano"] == t and r["metodo"] == m]
            exigir(len(js) == 140 and len(set(js)) == 140, f"{t} {m}: no hay 140 consultas distintas")
    sop_b = {r["j"] for r in filas if r["hit_pose"] is not None}
    sop_o = {e for e, x in etiquetas.items() if x["con_pose"]}
    sop_c = {x["clase"] for x in etiquetas.values() if x["con_pose"]}
    exigir((len(sop_b), len(sop_o), len(sop_c)) == (132, 128, 27), f"soporte de pose {len(sop_b)}/{len(sop_o)}/{len(sop_c)}, no 132/128/27")
    # +0 h control against filas_v3.json (mandatory)
    ctrl = None
    if a.filas_v3:
        ref = {}
        for x in f3:
            for m in METODOS[:3]:
                ref[(m, x["objeto"], x["j"])] = (x["m"][m]["hit_tramo"], x["m"][m]["ap_tramo"])
        dif = max(max(abs(r["hit_obj"] - ref[(r["metodo"], r["objeto"], r["j"])][0]),
                      abs(r["ap_obj"] - ref[(r["metodo"], r["objeto"], r["j"])][1]))
                  for r in filas if r["tamano"] == "+0h" and r["metodo"] in METODOS[:3])
        claves_v3 = {(x["objeto"], x["j"]) for x in f3}
        exigir(len(claves_v3) == 140 and claves_v3 == {(r["objeto"], r["j"]) for r in filas if r["tamano"] == "+0h" and r["metodo"] == METODOS[0]},
               "filas_v3 y +0 h no cubren las mismas 140 consultas")
        ctrl = {"max_dif_por_boceto": dif, "consultas": 140}
        exigir(dif <= 1e-12, f"control de +0 h falló: {dif}")

    # aggregation and bootstrap by class
    medidas = ("hit_obj", "ap_obj", "hit_pose", "ap_pose", "intrusion_top10", "bbc_sobre_primer_positivo")
    clases = sorted({r["clase"] for r in filas})
    rng = np.random.default_rng(0); idx = rng.integers(0, len(clases), size=(B, len(clases)))

    def por_clase(t, m, med):
        po = collections.defaultdict(list)
        for r in filas:
            if r["tamano"] == t and r["metodo"] == m and r[med] is not None:
                po[(r["clase"], r["objeto"])].append(r[med])
        pc = collections.defaultdict(list)
        for (c, _), v in po.items():
            pc[c].append(np.mean(v))
        return np.array([np.mean(pc[c]) if c in pc else np.nan for c in clases])

    def resumen(vec):
        ok = ~np.isnan(vec); bs = np.nanmean(np.where(ok[idx], vec[idx], np.nan), axis=1)
        lo, hi = np.nanpercentile(bs, [2.5, 97.5])
        return {"macro": float(np.nanmean(vec)), "ic95": [float(lo), float(hi)], "n_clases": int(ok.sum())}

    agg = {}
    for t in tamanos:
        for m in METODOS:
            for med in medidas:
                vec = por_clase(t, m, med); agg[f"{t}|{m}|{med}"] = resumen(vec)
                if t != "+0h":
                    agg[f"cambio {t}-+0h|{m}|{med}"] = resumen(vec - por_clase("+0h", m, med))
            sp = [r["bbc_sobre_primer_positivo"] for r in filas if r["tamano"] == t and r["metodo"] == m and r["bbc_sobre_primer_positivo"] is not None]
            agg[f"{t}|{m}|bbc_sobre_primer_positivo|fraccion_simple"] = {"numerador": int(sum(sp)), "denominador": len(sp),
                                                                        "fraccion": (sum(sp) / len(sp)) if sp else None}
            for m2 in METODOS:
                if m2 > m:
                    for med in ("hit_obj", "ap_obj", "hit_pose", "ap_pose", "intrusion_top10", "bbc_sobre_primer_positivo"):
                        agg[f"{t}|{m}-{m2}|{med}"] = resumen(por_clase(t, m, med) - por_clase(t, m2, med))
    verificados["puntajes_G_R.npz"] = {"sha256": SHA["npz"]}; verificados["prueba.npz"] = {"sha256": SHA["prueba"]}
    sal = {"script_sha256": sha(__file__), "insumos_comprobados_al_leer": verificados, "huellas_esperadas_constantes": dict(SHA),
           "tamanos": tamanos, "videos_del_prefijo_sin_frames": {t: v for t, v in sin_frames.items()}, "control_0h": ctrl,
           "soporte_pose": {"bocetos": sum(1 for r in filas if r["tamano"] == tamanos[0] and r["metodo"] == METODOS[0] and r["hit_pose"] is not None),
                            "objetos": len(sop_o), "clases": len(sop_c)},
           "agregado": agg, "filas": filas}
    texto = json.dumps(sal, ensure_ascii=False, allow_nan=False)   # rejects NaN and infinities
    with open(a.salida, "x") as f:
        f.write(texto)
    for t in tamanos:
        print(t, {m: round(agg[f"{t}|{m}|hit_obj"]["macro"], 6) for m in METODOS})
    print("control +0h:", ctrl, "| soporte pose:", sal["soporte_pose"])


if __name__ == "__main__":
    main()
