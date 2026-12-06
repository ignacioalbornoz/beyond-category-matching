"""elegir_confirmatorio_v2.py (tesis-dataset, 26 Nov 2026). v2, with Codex's observations on protocol 0f18b526...:
(a) the crop frame is a FILTER, not a preference: the object is eligible only if it has a saved frame with a non-interpolated box
    that does not touch the border; among those, the one with the largest area and, if tied, the lowest idx; (b) the draw goes through
    the classes from the scarcest to the most abundant (distinct eligible videos, tie broken by name), so that scarce classes do not lose
    slots to videos already taken by another class; (c) the rescue of a missing slot counts only the candidates whose video is still free.
v1: Eligible objects, draw and crop frame of the confirmatory set v3, N = 120.
Protocol: docs/PROTOCOLO_CONFIRMATORIO_V3_DATASET_20261126/PROTOCOLO.txt (§2). It uses no method scores: from
puntajes_G_R.npz it only reads which frames the sampling rule saves (video_id, idx).

Without --semilla: it computes the eligible objects and does not draw. With --semilla S: it draws the 110 new objects and includes the 10 reserve objects
(lizard and whale) from the 155-object package. The protocol fixed S = 20261127 before the official draw, which followed review.

Usage: python -I elegir_confirmatorio_v2.py <pares_completos.json> <ranking_v3.json> <manifest_paquete.json>
                          <salida.json> [--semilla S]
"""
import collections
import hashlib
import json
import random
import sys
import os
from pathlib import Path

import numpy as np

R = Path(os.environ.get("TESIS_DATOS", "datos"))
NPZ = R / "vidvrd_anotado/muestreo/rehacer_ws_enm8v5_e1e2_L/semilla0/puntajes_G_R.npz"
CLIPS = R / "vidvrd_anotado/clips_anotados.json"
ANOT = R / "external/vidvrd/vidvrd-dataset"
SHA = {"pares": "a0acf15c129613be7e790672f456f4dcda1c127d3efc1256a22375c3c46d18e8",
       "ranking": "44859f5d1660e7bc54ede39dbed4ed4728b62485a6245dd748e4ed1526c47d09",
       "manifest": "9e0052f8498d6f99e7dba4b13ea5cc5b3e0ac38a524d64be0f4600c1813833a7",
       "npz": "c1d6a82db5a55ce821bc6d7d20a1c8dd21e2f194c6cbdfd3fa7afd90fd2d7035",
       "clips": "395aad01b7bf98ad681409199beabcf3b0ac3bc0418d941241ec6e96302c1dff"}
RESERVA = ("lizard", "whale")
# Planned allocation of N = 120 (potencia_v3b.json, «repartos», 83d36c43...), capped at what is free. The allocation used is rebuilt
# with the same rule and capped at what is ELIGIBLE (distinct videos with eligible objects): design v3, §2.
N_NUEVOS = 110
PLANEADO = {"airplane": 4, "antelope": 5, "bear": 4, "bicycle": 5, "bird": 5, "bus": 4, "car": 5, "cattle": 5, "dog": 5,
           "domestic_cat": 4, "elephant": 4, "fox": 4, "giant_panda": 2, "horse": 4, "lion": 4, "monkey": 4, "motorcycle": 4,
           "person": 5, "rabbit": 4, "sheep": 4, "sofa": 4, "squirrel": 4, "train": 4, "turtle": 4, "watercraft": 5, "zebra": 4}
SKETCHY = {"car": "car_(sedan)", "domestic_cat": "cat", "cattle": "cow"}   # class names in ranking_v3.json
LADO_MIN = 32       # px: minimum short side of the box in the crop frame
BORDE = 2           # px: a box closer than this to the border «touches the border»


def sha(p):
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    args = sys.argv[1:]
    semilla = None
    if "--semilla" in args:
        i = args.index("--semilla"); semilla = int(args[i + 1]); del args[i:i + 2]
    rp, rr, rm, rs = args
    for p, k in ((rp, "pares"), (rr, "ranking"), (rm, "manifest"), (NPZ, "npz"), (CLIPS, "clips")):
        assert sha(p) == SHA[k], f"huella distinta: {p}"
    assert sum(PLANEADO.values()) == N_NUEVOS
    pares = json.load(open(rp)); rank = json.load(open(rr)); man = json.load(open(rm))

    # free: objects of its class (full table of the bank), minus the drawn ones and those marked same / other color / doubtful
    dib = {(q["dibujado_video_id"], q["dibujado_tid"]) for q in pares}
    cand, excl = collections.defaultdict(set), set()
    for q in pares:
        o = (q["video_id"], q["tid"]); cand[q["clase"]].add(o)
        if q["categoria"] in ("mismo", "modelo_otro_color", "dudoso"):
            excl.add(o)
    libres = {c: sorted(cand[c] - dib - excl) for c in sorted(cand)}
    assert sum(len(v) for v in libres.values()) == 1740 and set(PLANEADO) | {"red_panda"} == set(libres)

    # frames saved by the rule (only video_id and idx) and boxes of the original annotation in those frames
    z = np.load(NPZ)
    guardados = collections.defaultdict(list)
    for v, i in zip(z["video_id"].tolist(), z["idx"].tolist()):
        guardados[v].append(int(i))
    en_linea = set()
    for c in json.load(open(CLIPS))["clips"]:
        en_linea.update((c["video_id"], i) for i in range(c["f0"], c["f1"] + 1))
    anot = {}

    def cajas(v):
        if v not in anot:
            f = next(p for sp in ("train", "test") for p in [ANOT / sp / f"{v}.json"] if p.exists())
            anot[v] = json.load(open(f))
        return anot[v]

    def frames_del_tid(v, t):
        a = cajas(v); W, H = a["width"], a["height"]; out = []
        for i in sorted(guardados.get(v, [])):
            assert (v, i) in en_linea
            for b in a["trajectories"][i] if i < len(a["trajectories"]) else []:
                if b["tid"] == t:
                    x0, y0, x1, y1 = (b["bbox"][k] for k in ("xmin", "ymin", "xmax", "ymax"))
                    toca = x0 < BORDE or y0 < BORDE or x1 > W - 1 - BORDE or y1 > H - 1 - BORDE
                    out.append({"idx": i, "box_xyxy": [x0, y0, x1, y1], "generada": int(b.get("generated", 0)), "toca_borde": toca,
                                "area": (x1 - x0) * (y1 - y0), "lado_menor": min(x1 - x0, y1 - y0), "W": W, "H": H})
        return out

    def frame_recorte(fs):
        """Crop frame rule (filter): only non-interpolated boxes that do not touch the border; among them, the one with the largest area;
        if tied, the lowest idx. With none, the object is not eligible."""
        limpios = [f for f in fs if f["generada"] == 0 and not f["toca_borde"]]
        return min(limpios, key=lambda f: (-f["area"], f["idx"])) if limpios else None

    elegibles, motivos = {}, collections.Counter()
    for c in sorted(PLANEADO):
        lista = []
        for v, t in libres[c]:
            r = rank.get(f"{SKETCHY.get(c, c)}__{v}__tid{t}")
            if r is None:
                motivos["sin_ranking_v3"] += 1; continue
            if r["cal"] not in ("A", "B"):
                motivos["calidad_C"] += 1; continue
            if r["corte"] == "m":
                motivos["corte_grave"] += 1; continue
            fs = frames_del_tid(v, t)
            if not fs:
                motivos["sin_frames_guardados"] += 1; continue
            fr = frame_recorte(fs)
            if fr is None:
                motivos["sin_frame_limpio"] += 1; continue
            if fr["lado_menor"] < LADO_MIN:
                motivos["caja_chica"] += 1; continue
            lista.append({"clase": c, "video_id": v, "tid": t, "calidad": r["cal"], "puesto_v3": r["r"], "corte": r["corte"],
                          "n_frames_guardados": len(fs), "frame_recorte": fr})
        elegibles[c] = lista
    reserva = []
    for e in man["instancias"]:
        if e["clase"] in RESERVA:
            fs = frames_del_tid(e["video_id"], e["tid"])
            reserva.append({"clase": e["clase"], "video_id": e["video_id"], "tid": e["tid"], "id_paquete": e["id"],
                            "n_frames_guardados": len(fs), "frame_recorte_paquete_guardado": any(f["idx"] == e["idx"] for f in fs),
                            "idx_recorte_paquete": e["idx"]})
    assert len(reserva) == 10 and all(x["n_frames_guardados"] > 0 for x in reserva)

    # allocation with the design rule: as even as possible, capped at the distinct eligible videos; what is left goes to the classes
    # with more free objects (tie broken by name)
    tope = {c: len({x["video_id"] for x in v}) for c, v in elegibles.items()}
    REPARTO = {c: 0 for c in tope if tope[c] > 0}; resto = N_NUEVOS
    while resto > 0:
        ab = [c for c in REPARTO if REPARTO[c] < tope[c]]
        assert ab, "no alcanzan los elegibles"
        q = resto // len(ab)
        if q == 0:
            for c in sorted(ab, key=lambda c: (-len(libres[c]), c))[:resto]:
                REPARTO[c] += 1
            break
        for c in ab:
            d = min(q, tope[c] - REPARTO[c]); REPARTO[c] += d; resto -= d
    assert sum(REPARTO.values()) == N_NUEVOS
    sal = {"autor": "tesis-dataset (Claude)", "script_sha256": sha(__file__), "entradas_sha256": SHA, "planeado": PLANEADO, "reparto": REPARTO,
           "reglas": {"calidad": ["A", "B"], "corte_excluido": "m", "lado_min_px": LADO_MIN, "borde_px": BORDE,
                      "frame_recorte": "filtro: caja no interpolada que no toca el borde; entre esas, mayor área; empate: idx menor",
                      "orden_del_sorteo": "de la clase más escasa a la más abundante (videos distintos elegibles), empate por nombre"},
           "libres_por_clase": {c: len(v) for c, v in libres.items()}, "motivos_de_exclusion": dict(motivos),
           "elegibles_por_clase": {c: len(v) for c, v in elegibles.items()},
           "videos_distintos_por_clase": {c: len({x["video_id"] for x in v}) for c, v in elegibles.items()},
           "reserva": reserva, "elegibles": elegibles}
    sal["clases_que_no_alcanzan_lo_planeado"] = {c: PLANEADO[c] - tope[c] for c in PLANEADO if tope[c] < PLANEADO[c]}

    if semilla is not None:
        usados = {x["video_id"] for x in reserva}
        orden = {}
        for c in sorted(REPARTO):
            ids = sorted(elegibles[c], key=lambda x: (x["video_id"], x["tid"]))
            random.Random(f"{semilla}|{c}").shuffle(ids)
            orden[c] = ids
        elegido = collections.defaultdict(list); pos = {c: 0 for c in REPARTO}

        def tomar(c):
            while pos[c] < len(orden[c]):
                x = orden[c][pos[c]]; pos[c] += 1
                if x["video_id"] not in usados:
                    usados.add(x["video_id"]); elegido[c].append(x); return True
            return False

        deficit, faltaron = 0, collections.Counter()
        for c in sorted(REPARTO, key=lambda c: (tope[c], c)):
            for _ in range(REPARTO[c]):
                if not tomar(c):
                    deficit += 1; faltaron[c] += 1

        def libres_en_cola(c):
            return sum(1 for x in orden[c][pos[c]:] if x["video_id"] not in usados)

        reasignado = collections.Counter()
        while deficit:
            c = min(REPARTO, key=lambda c: (-libres_en_cola(c), c))
            if libres_en_cola(c) == 0:
                sys.exit("no alcanzan los elegibles")
            assert tomar(c)
            reasignado[c] += 1; deficit -= 1
        sel = [x for c in sorted(elegido) for x in elegido[c]]
        vs = {x["video_id"] for x in sel}
        assert len(sel) == 110 and len(vs) == 110 and not vs & {x["video_id"] for x in reserva}
        sal["semilla"] = semilla
        sal["reasignado"] = dict(reasignado)
        sal["faltaron"] = dict(faltaron)
        sal["seleccion"] = sel
    with open(rs, "x") as f:
        json.dump(sal, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: sal[k] for k in ("motivos_de_exclusion", "elegibles_por_clase", "videos_distintos_por_clase",
                                          "clases_que_no_alcanzan_lo_planeado", "reparto")}, ensure_ascii=False))
    print("reserva:", [(x["clase"], x["n_frames_guardados"], x["frame_recorte_paquete_guardado"]) for x in reserva])
    if semilla is not None:
        print("seleccionados:", len(sal["seleccion"]), "faltaron:", sal["faltaron"], "reasignado:", sal["reasignado"])


if __name__ == "__main__":
    main()
