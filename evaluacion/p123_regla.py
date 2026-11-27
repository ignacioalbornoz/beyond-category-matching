"""
Enmienda 2 v6, §3.1 y §4: evaluación en el TIEMPO de una galería de la regla de muestreo (tesis-algoritmos, 5 nov 2026).
Línea de tiempo = los 2.059 tramos anotados (120.705 frames nativos, clips_anotados.json). Unidades = rachas de frames
consecutivos del mismo tramo con la misma etiqueta (un excluido corta); puntaje de unidad = máximo de los frames que la
regla guardó en ella; unidad sin frames guardados = −∞.
- AP (P1_clase_V2, P1_clase_V3, P1_objeto_AP, AP_misma): solo unidades con frames guardados; se divide por TODAS las
  unidades relevantes del split (también las que no tienen frames). Hit@10 de P1-objeto: sobre los frames guardados.
- AUC (P2, P2_v, P3): unidades positivas sin frames = −∞ (al final; empates 1/2); unidades negativas sin frames, fuera.
- nDCG@10 (nDCG10_5, nDCG10_3): todas las unidades del universo; las que no tienen frames guardados = −∞ (al final);
  ideal fijo = las 10 mayores ganancias entre TODAS las unidades del universo.
- P1-clase: relevante = frame con caja de la clase; excluido = frame de un video que lista la clase pero sin su caja
  (como V2/V3 del protocolo base); sensibilidad 6: también los frames cuyas cajas de la clase son todas de clase mal puesta.
- En «dudoso_como_mismo» los dudosos son positivos SIN nivel: cuentan en P1-objeto y P3, no en P2.
Splits: los tramos de train, de test o todos. Medidas del objeto (P1-objeto, P2, P3, orden fino): los objetos (y sus
bocetos) del split. P1-clase (V2 y V3): todas las consultas, con la galería del split, como en el protocolo base. Cobertura C1/C2 (§4 iii): solo con
los frames del tid dibujado en v (pose_tiempo_v4d), sin bocetos.
Uso: python p123_regla.py --dir <muestreo/sello> --regla <nombre> --salida <resultado-nuevo.json>
"""
import argparse, collections, hashlib, json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p123_etiquetas as E  # noqa: E402
import p123_comun as C  # noqa: E402

VA = E.VA; D = E.D
SK2VID = {"car_(sedan)": "car", "cat": "domestic_cat", "cow": "cattle"}
METODOS = ("centroid-max", "c2f-rank", "exact-patch", "cls-frame")
SHA_ENM2 = "80286c3eeff67c8519160116fba2601e2ba392e646b5137c4535505ee44ecad2"
SHA_CLIPS = "395aad01b7bf98ad681409199beabcf3b0ac3bc0418d941241ec6e96302c1dff"


def unidades(etq, tramo):
    """etq entero por frame (−1 excluido). Unidad = racha del mismo valor dentro del tramo. → (u por frame, valor por unidad)"""
    ok = etq >= 0; nueva = np.ones(len(etq), bool)
    nueva[1:] = (tramo[1:] != tramo[:-1]) | (etq[1:] != etq[:-1]) | ~ok[:-1]
    nueva &= ok; u = np.cumsum(nueva) - 1; u[~ok] = -1
    val = np.full(int(nueva.sum()), -1, np.int64); val[u[ok]] = etq[ok]
    return u, val


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", required=True); ap.add_argument("--regla", required=True); ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--metodos", nargs="+", default=METODOS)
    a = ap.parse_args()
    metodos = tuple(a.metodos)
    if len(set(metodos)) != len(metodos) or "centroid-max" not in metodos:
        ap.error("incluir centroid-max como referencia y cada método una sola vez")
    t0 = time.time(); Dd = VA / "muestreo" / a.dir
    assert E.sha(VA / "ENMIENDA2_PROTOCOLO_REGLA_MUESTREO_20261105.txt") == SHA_ENM2 and E.sha(VA / "clips_anotados.json") == SHA_CLIPS
    datos = E.Datos()
    clips = json.load(open(VA / "clips_anotados.json"))["clips"]
    vids, idxs, tramo, spl = [], [], [], []
    for c in clips:
        n = c["f1"] - c["f0"] + 1; vids += [c["video_id"]] * n; idxs += list(range(c["f0"], c["f1"] + 1))
        tramo += [c["clip"]] * n; spl += [c["split"]] * n
    vids = np.array(vids); idxs = np.array(idxs); tramo = np.array(tramo); spl = np.array(spl); N = len(vids)
    minutos = {s: sum(c["n_frames"] / c["fps"] for c in clips if s == "todo" or c["split"] == s) / 60 for s in ("train", "test", "todo")}
    gidx = {(v, int(i)): g for g, (v, i) in enumerate(zip(vids, idxs))}
    # cajas por frame de la línea de tiempo
    cats = [None] * N; mal_c = [None] * N
    for g in range(N):
        bs = datos.cajas(vids[g], int(idxs[g])); cs = collections.defaultdict(list)
        for t in bs:
            cs[datos.cat[vids[g]][t]].append((vids[g], t) in datos.mal)
        cats[g] = set(cs); mal_c[g] = {c for c, ms in cs.items() if all(ms)}
    listadas = {v: set(tc.values()) for v, tc in datos.cat.items()}
    meta = json.load(open(Dd / "meta.json")); q = meta["consultas"]; nh = q["n_humanos"]; assert nh == 140
    info = meta["reglas"][a.regla]; z = np.load(Dd / info["archivo"])
    g_kept = np.array([gidx[(v, int(i))] for v, i in zip(z["video_id"], z["idx"])])
    assert len(set(g_kept.tolist())) == len(g_kept), "frames repetidos"
    print(f"{a.regla}: {len(g_kept)} frames guardados | datos {time.time() - t0:.0f}s", flush=True)
    SC = {m: z[m].astype(np.float64) for m in metodos}

    def puntaje_u(u, nu, sc):
        s = np.full(nu, -np.inf); uu = u[g_kept]; ok = uu >= 0; np.maximum.at(s, uu[ok], sc[ok]); return s

    # unidades de clase (P1-clase) para principal y sensibilidad 6
    UC = {}
    for c in sorted({c for cs in cats for c in cs}):
        tiene = np.array([c in cs for cs in cats]); lista = np.array([c in listadas[v] for v in vids])
        etq = np.where(tiene, 1, np.where(lista, -1, 0)); UC[("principal", c)] = unidades(etq, tramo)
        malf = np.array([c in mc for mc in mal_c]); UC[("mal", c)] = unidades(np.where(malf, -1, etq), tramo)
    usplit = {}

    def split_de_unidades(u, nu):
        s = np.full(nu, "", object); ok = u >= 0; s[u[ok]] = spl[ok]; return s

    res = {"enmienda2_sha256": SHA_ENM2, "regla": a.regla, "dir": str(Dd), "archivo": info["archivo"], "archivo_sha256": E.sha(Dd / info["archivo"]),
           "meta_sha256": E.sha(Dd / "meta.json"), "bocetos_sha256_png": hashlib.sha256(json.dumps(q["sha256_png"]).encode()).hexdigest(),
           "codigo_sha256": {f: E.sha(Path(__file__).parent / f) for f in ("p123_regla.py", "p123_etiquetas.py", "p123_comun.py")},
           "entradas_sha256": dict(E.SHA), "splits": {}}
    filas = {sp: {s: {m: collections.defaultdict(list) for m in metodos} for s in E.SENS} for sp in ("train", "test", "todo")}
    kept_set = set(g_kept.tolist())
    cobertura = {}
    dibs = sorted(datos.dib)
    consultas = collections.defaultdict(list)
    for j, n in enumerate(q["bocetos"]):
        consultas[n.rsplit("__", 1)[0]].append(j)
    assert set(consultas) == set(dibs)
    for di, d in enumerate(dibs):
        v0, t0_, c = datos.dib[d]
        # cobertura (solo el tid en v)
        fr = {gidx[(v0, i)]: nv for i, nv in datos.niv[(d, v0, t0_)].items() if (v0, i) in gidx}
        kn = [nv for g, nv in fr.items() if g in kept_set]
        cobertura[d] = {"split": datos.split[d], "C1": bool(kn), "C2": any(x >= 1 for x in kn), "mejor_nivel": max(kn) if kn else -2,
                        "frames_del_tid_en_tramos": len(fr)}
        for s in E.SENS:
            e = E.etiquetar(datos, d, vids, idxs, s); comp = s == "principal"
            U = {"P1": unidades(e["p1"], tramo), "P3": unidades(e["p3"], tramo),
                 "P2": unidades(np.where(e["niv"] >= 1, 1, np.where(e["niv"] == 0, 0, -1)), tramo)}
            if comp:
                U["P2_v"] = unidades(np.where(e["nivv"] >= 1, 1, np.where(e["nivv"] == 0, 0, -1)), tramo)
                U["g5"] = unidades(e["g5"].astype(np.int64), tramo)
                cod3 = np.where((e["p1"] == 1) & (e["niv"] >= 0), 100 + e["niv"], np.where(e["p1"] == 0, 0, -1))
                U["g3"] = unidades(cod3.astype(np.int64), tramo)
                U["misma"] = unidades(np.where((e["p1"] == 1) & (e["niv"] == 2), 1, np.where((e["p1"] == -1) | ((e["p1"] == 1) & (e["niv"] < 0)), -1, 0)), tramo)
            US = {k: split_de_unidades(u, len(val)) for k, (u, val) in U.items()}
            ucl = UC[("mal" if s == "clase_mal_puesta_excluida" else "principal", c)]; ucl_s = split_de_unidades(ucl[0], len(ucl[1]))
            if s in ("principal", "clase_mal_puesta_excluida"):
                # P1-clase V2 (como V2 del protocolo base, muestreo_eval_v2): TODAS las consultas humanas en cada split, con
                # la galería del split; no se filtra por el split del objeto dibujado (corrección del 5 nov, hallazgo de Codex)
                for sp in ("train", "test", "todo"):
                    selc = (ucl_s == sp) if sp != "todo" else np.ones(len(ucl_s), bool); nr = int(((ucl[1] == 1) & selc).sum())
                    for m in metodos:
                        for j in consultas[d]:
                            if nr == 0:
                                v2 = None
                            else:
                                s_u = puntaje_u(ucl[0], len(ucl[1]), SC[m][:, j]); pres = np.isfinite(s_u) & selc
                                v2 = C.ap_grupos(s_u[pres], ucl[1][pres] == 1, nr)
                            filas[sp][s][m]["P1_clase_V2"].append({"objeto": d, "clase": c, "m": {"P1_clase_V2": v2}})
            for sp in ("train", "test", "todo"):
                if sp != "todo" and datos.split[d] != sp:
                    continue
                selu = {k: (US[k] == sp) if sp != "todo" else np.ones(len(US[k]), bool) for k in U}
                for m in metodos:
                    for j in consultas[d]:
                        sc = SC[m][:, j]; mm = {}
                        u, val = U["P1"]; s_u = puntaje_u(u, len(val), sc); w = selu["P1"]; pres = np.isfinite(s_u) & w
                        mm["P1_objeto_AP"] = C.ap_grupos(s_u[pres], val[pres] == 1, int(((val == 1) & w).sum())) if ((val == 1) & w).any() else None
                        for k in ("P3", "P2") + (("P2_v",) if comp else ()):
                            u, val = U[k]; s_u = puntaje_u(u, len(val), sc); w = selu[k]
                            mm[k] = C.auc(s_u[(val == 1) & w], s_u[(val == 0) & w & np.isfinite(s_u)])
                        if comp:
                            u, val = U["P1"]; uu = u[g_kept]; ok = (uu >= 0) & selu["P1"][np.maximum(uu, 0)]
                            mm["P1_objeto_hit10"] = C.hit10(sc[ok], val[uu[ok]] == 1) if ok.any() and (val[uu[ok]] == 1).any() else (0.0 if ((val == 1) & selu["P1"]).any() else None)
                            u, val = U["g5"]; s_u = puntaje_u(u, len(val), sc); w = selu["g5"]; mm["nDCG10_5"] = C.ndcg10(s_u[w], val[w])
                            u, val = U["g3"]; s_u = puntaje_u(u, len(val), sc); w = selu["g3"]; gr = np.where(val >= 100, val - 100, 0)
                            mm["nDCG10_3"] = C.ndcg10(s_u[w], gr[w])
                            u, val = U["misma"]; s_u = puntaje_u(u, len(val), sc); w = selu["misma"]; pres = np.isfinite(s_u) & w; nr = int(((val == 1) & w).sum())
                            mm["AP_misma"] = C.ap_grupos(s_u[pres], val[pres] == 1, nr) if nr else None
                        for k, v in mm.items():
                            filas[sp][s][m][k].append({"objeto": d, "clase": c, "m": {k: v}})
        if (di + 1) % 15 == 0:
            print(f"[{di + 1}/{len(dibs)}] {time.time() - t0:.0f}s", flush=True)
    # V3 (Sketchy): por clase, principal y sensibilidad 6
    for j, cs in enumerate(q["sketchy_clase"]):
        cv = SK2VID.get(cs, cs)
        for s, key in (("principal", "principal"), ("clase_mal_puesta_excluida", "mal")):
            if (key, cv) not in UC:
                continue
            u, val = UC[(key, cv)]; us = split_de_unidades(u, len(val))
            for sp in ("train", "test", "todo"):
                w = (us == sp) if sp != "todo" else np.ones(len(us), bool); nr = int(((val == 1) & w).sum())
                for m in metodos:
                    s_u = puntaje_u(u, len(val), SC[m][:, nh + j]); pres = np.isfinite(s_u) & w
                    filas[sp][s][m]["P1_clase_V3"].append({"objeto": q["sketchy_files"][j], "clase": cv,
                                                           "m": {"P1_clase_V3": C.ap_grupos(s_u[pres], val[pres] == 1, nr) if nr else None}})
    for sp in ("train", "test", "todo"):
        R = {"minutos": minutos[sp], "n_frames": int((spl[g_kept] == sp).sum()) if sp != "todo" else len(g_kept)}
        R["frames_por_minuto"] = R["n_frames"] / minutos[sp]
        cob = {d: x for d, x in cobertura.items() if sp == "todo" or x["split"] == sp}
        R["cobertura"] = {"n_objetos": len(cob), "C1": sum(x["C1"] for x in cob.values()), "C2": sum(x["C2"] for x in cob.values()),
                          "mejor_nivel_por_objeto": {d: x["mejor_nivel"] for d, x in cob.items()}}
        R["analisis"] = {s: {k: {m: C.resumen(filas[sp][s][m][k], k) for m in metodos} for k in sorted(filas[sp][s][metodos[0]])} for s in E.SENS}
        res["splits"][sp] = R
        pr = R["analisis"]["principal"]
        print(sp, {"f/min": round(R["frames_por_minuto"], 2), "C1": R["cobertura"]["C1"], "C2": R["cobertura"]["C2"]},
              {k: round(pr[k]["centroid-max"]["macro"], 4) for k in pr if pr[k]["centroid-max"]["macro"] is not None}, flush=True)
    json.dump(res, open(a.salida, "x"), indent=1, ensure_ascii=False)
    print("guardado", a.salida, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
