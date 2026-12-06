"""tramo_propio.py (tesis-dataset, 26 Nov 2026). Measures of the confirmatory study v3 recomputed on the bank (140 sketches by drawers,
gallery G_R, split todo, main labels), for the power of the design without new annotation (record 4cfde3be...).

Rule v3 for positives (only what the original ImageNet-VidVRD annotation gives):
  - in the video of the drawn object (v0): frame with a box of the drawn tid (t0) -> positive; frame without that box -> excluded
    (same as rule «a» of the bank for the video with the positive);
  - in any other video: negative, without exclusions, even if the bank labels a track in that video «mismo»,
    «modelo_otro_color» or «dudoso».
Measures per sketch, with the same implementation as p123_regla.py (copies of p123_etiquetas and p123_comun audited by fingerprint):
  hit_tramo  Hit@10 of the own segment (form of P1_objeto_hit10, saved frames, ties as in C.hit10);
  ap_tramo   AP of the own segment (form of P1_objeto_AP: units = runs within each clip, maximum of the score per unit);
  hit_banco, ap_banco  the measures of the bank with the main labels (control: they must give the published values per class).
Descriptive counts per object: saved positives under v3 and saved bank positives that v3 excludes in the source video
or counts as negative in another video.

Usage: python -I tramo_propio.py --dir rehacer_ws_enm8v5_e1e2_L/semilla0 --regla G_R --salida filas_v3.json
"""
import argparse
import collections
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p123_etiquetas as E  # noqa: E402
import p123_comun as C  # noqa: E402

VA = E.VA
METODOS = ('cls-frame', 'exact-patch', 'centroid-max', 'approx-max', 'c2f-M3', 'c2f-rank')
SHA_MODULOS = {"p123_etiquetas.py": "11e2f3148392b61a051aa8fa27b5ce9cf72f6e6f1a4356ef17c11c3d2c264d1f",
               "p123_comun.py": "67cb5ebf8c7942de3e5ae30f02f39c7dd1a119d2d2504b294bcc1d6dc28e0ec5"}
SHA_NPZ = "c1d6a82db5a55ce821bc6d7d20a1c8dd21e2f194c6cbdfd3fa7afd90fd2d7035"
SHA_P123 = "ca5cee60b514a4cd401e336ea8d06d19e0639bc5894e29a7a52d1843c08fd946"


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True); ap.add_argument("--regla", required=True); ap.add_argument("--salida", required=True)
    a = ap.parse_args()
    assert not Path(a.salida).exists(), "salida ya existe"
    for f, h in SHA_MODULOS.items():
        assert sha(Path(__file__).resolve().parent / f) == h, f"{f} distinto del auditado"
    t0 = time.time(); Dd = VA / "muestreo" / a.dir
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
    meta = json.load(open(Dd / "meta.json")); q = meta["consultas"]; assert q["n_humanos"] == 140
    info = meta["reglas"][a.regla]
    assert sha(Dd / info["archivo"]) == SHA_NPZ and sha(Dd / "p123_G_R.json") == SHA_P123
    z = np.load(Dd / info["archivo"])
    g_kept = np.array([gidx[(v, int(i))] for v, i in zip(z["video_id"], z["idx"])])
    assert len(set(g_kept.tolist())) == len(g_kept)
    SC = {m: z[m].astype(np.float64) for m in METODOS}
    print(f"{len(g_kept)} frames guardados | datos {time.time() - t0:.0f}s", flush=True)

    def puntaje_u(u, nu, sc):
        s = np.full(nu, -np.inf); uu = u[g_kept]; ok = uu >= 0; np.maximum.at(s, uu[ok], sc[ok]); return s

    def medidas(U, sc):
        u, val = U
        s_u = puntaje_u(u, len(val), sc); pres = np.isfinite(s_u); nrel = int((val == 1).sum())
        ap_ = C.ap_grupos(s_u[pres], val[pres] == 1, nrel) if nrel else None
        uu = u[g_kept]; ok = uu >= 0
        if ok.any() and (val[uu[ok]] == 1).any():
            hit = C.hit10(sc[ok], val[uu[ok]] == 1)
        else:
            hit = 0.0 if nrel else None
        return hit, ap_

    consultas = collections.defaultdict(list)
    for j, n in enumerate(q["bocetos"]):
        consultas[n.rsplit("__", 1)[0]].append(j)
    assert set(consultas) == set(datos.dib)
    filas, objetos = [], {}
    kept = np.zeros(len(vids), bool); kept[g_kept] = True
    for di, d in enumerate(sorted(datos.dib)):
        v0, t0_, c = datos.dib[d]
        e = E.etiquetar(datos, d, vids, idxs, "principal")
        p1v3 = np.zeros(len(vids), np.int8)
        for g in porv[v0]:
            p1v3[g] = 1 if t0_ in datos.cajas(v0, int(idxs[g])) else -1
        U_b, U_3 = unidades(e["p1"], tramo), unidades(p1v3, tramo)
        otros_pos = (e["p1"] == 1) & (p1v3 != 1)
        objetos[d] = {"clase": c, "frames_guardados_tramo_propio": int((kept & (p1v3 == 1)).sum()),
                      "frames_guardados_positivos_banco_fuera_del_tramo": int((kept & otros_pos).sum()),
                      "frames_guardados_positivos_banco": int((kept & (e["p1"] == 1)).sum())}
        for j in consultas[d]:
            mm = {}
            for m in METODOS:
                hb, ab = medidas(U_b, SC[m][:, j]); h3, a3 = medidas(U_3, SC[m][:, j])
                mm[m] = {"hit_banco": hb, "ap_banco": ab, "hit_tramo": h3, "ap_tramo": a3}
            filas.append({"objeto": d, "clase": c, "j": j, "boceto": q["bocetos"][j], "m": mm})
        if (di + 1) % 15 == 0:
            print(f"[{di + 1}/135] {time.time() - t0:.0f}s", flush=True)

    # control: the measures of the bank, per sketch -> object -> class, must give the published values per class
    pub = json.load(open(Dd / "p123_G_R.json"))["splits"]["todo"]["analisis"]["principal"]
    ctrl = {}
    for clave, k in (("hit_banco", "P1_objeto_hit10"), ("ap_banco", "P1_objeto_AP")):
        for m in METODOS:
            po = collections.defaultdict(list)
            for f in filas:
                if f["m"][m][clave] is not None:
                    po[(f["clase"], f["objeto"])].append(f["m"][m][clave])
            pc = collections.defaultdict(list)
            for (cl, _), v in po.items():
                pc[cl].append(sum(v) / len(v))
            dif = max(abs(sum(v) / len(v) - pub[k][m]["por_clase"][cl]) for cl, v in pc.items())
            assert set(pc) == {cl for cl, v in pub[k][m]["por_clase"].items() if v is not None}
            ctrl[f"{clave}_{m}"] = dif
    assert max(ctrl.values()) <= 1e-12, ctrl
    out = {"regla": a.regla, "dir": str(Dd), "npz_sha256": SHA_NPZ, "p123_sha256": SHA_P123, "script_sha256": sha(__file__),
           "modulos_sha256": SHA_MODULOS, "n_frames_guardados": int(len(g_kept)), "control_max_dif_por_clase": ctrl,
           "objetos": objetos, "filas": filas}
    with open(a.salida, "x") as f:
        json.dump(out, f, ensure_ascii=False)
    print("control por clase, máx. diferencia:", max(ctrl.values()))
    print("guardado", a.salida, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
