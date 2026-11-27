"""
Etiquetas de la ENMIENDA 2 (versión 6) de la regla de muestreo y de exp8 (tesis-algoritmos, 5 nov 2026).
Para cada objeto dibujado A (video v, tid, clase c) y cada frame de una galería (lista de (video, idx)) devuelve:
  p1  utilidad por objeto: 1 relevante, 0 no relevante, −1 excluido
  p3  objeto frente a clase: 1 positivo, 0 negativo (caja de c de un objeto «neg» en un video de la regla c), −1 fuera
  niv nivel de pose del frame (máximo sobre los objetos positivos presentes con nivel): 2 misma, 1 parecida, 0 otra, −1 sin
  nivv el mismo nivel, pero solo con el tid dibujado en v (P2 secundaria)
  g5  escala de 5 grados: 4/3/2 positivo con nivel misma/parecida/otra, 1 caja de c de un «neg» (regla c), 0 resto, −1 fuera
Papeles de los objetos de la clase c frente a A (lista «mismo objeto» v3; lo no listado vale «distinto»):
  pos (positivo) · exc (excluido) · neg (negativo). El tid dibujado es siempre pos.
Reglas por video w (enmienda 2 §2): a) w tiene algún pos: frames con caja de un pos = 1, el resto de w = −1;
  b) sin pos y con algún exc: w entero = −1; c) si no: frames = 0 (con caja de c: grado 1; sin caja de c: grado 0).
Sensibilidades: SENS[nombre] cambia el papel de (categoria, base) o marca las cajas de clase mal puesta.
"""
import collections, glob, hashlib, json, math
import os
from pathlib import Path
import numpy as np

D = Path(os.environ.get("TESIS_DATOS", "datos")); VA = D / "vidvrd_anotado"; A = D / "external/vidvrd/vidvrd-dataset"
LISTA = VA / "mismo_objeto_20261104/mismo_objeto_v3_20261105.json"
PARES = VA / "mismo_objeto_20261104/mismo_objeto_v3_pares_completos_20261105.json"
POSE = VA / "pose_tiempo_v4d_20261105.json"
POSE_IG = VA / "pose_iguales_tiempo_v2_20261105.json"
SHA = {"lista": "3e86eae656c1c42542128e5cf5d7d1197e0c3fdb0debc402af9ae620f1b560e9",
       "pose": "4de5aebe8433e058672ce3117008836969b83e164b7430445e260052bf5cbbdf",
       "pose_iguales": "dce26f759a5349f94fc6c2d496dbc6cb7503e167733edde4f8df95e8af73a882"}
NIVEL = {"misma": 2, "parecida": 1, "otra": 0, "sin_nivel": -1}
PRINCIPAL = {("mismo", "individuo"): "pos", ("mismo", "apariencia"): "pos", ("mismo", "modelo"): "pos",
             ("modelo_otro_color", None): "exc", ("dudoso", None): "exc", ("distinto", None): "neg"}
SENS = {   # enmienda 2 §2.4: descriptivas
    "principal": {},
    "sin_apariencia": {("mismo", "apariencia"): "exc"},
    "otro_color_como_mismo": {("modelo_otro_color", None): "pos"},
    "otro_color_como_distinto": {("modelo_otro_color", None): "neg"},
    "dudoso_como_mismo": {("dudoso", None): "pos"},
    "dudoso_como_distinto": {("dudoso", None): "neg"},
    "clase_mal_puesta_excluida": {},           # caso especial: ver papeles()
}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


class Datos:
    """Anotaciones de VidVRD, lista v3 (tabla completa) y pautas de pose, con sus comprobaciones."""

    def __init__(self):
        for k, p in (("lista", LISTA), ("pose", POSE), ("pose_iguales", POSE_IG)):
            assert sha(p) == SHA[k], f"{p.name} cambió"
        self.ann = {}
        for sp in ("train", "test"):
            for f in glob.glob(str(A / sp / "*.json")):
                self.ann[Path(f).stem] = json.load(open(f))
        assert len(self.ann) == 1000
        self.cat = {v: {o["tid"]: o["category"] for o in a["subject/objects"]} for v, a in self.ann.items()}
        self.obj_de_clase = collections.defaultdict(list)          # clase -> [(video, tid)]
        for v, tc in self.cat.items():
            for t, c in tc.items():
                self.obj_de_clase[c].append((v, t))
        L = json.load(open(LISTA)); pares = json.load(open(PARES))
        self.dib = {o["dibujado_id"]: (o["video_id"], o["tid"], o["clase"]) for o in L["objetos"]}
        assert len(self.dib) == 135
        self.mal = {(x["video_id"], x["tid"]) for x in L["clase_mal_puesta_en_vidvrd"]}
        assert len(self.mal) == len(L["clase_mal_puesta_en_vidvrd"]) == 45
        for v, t in self.mal:
            assert t in self.cat[v], (v, t)
        # tabla completa: un par por dibujado × objeto de su clase en todo VidVRD (sin el propio), sin repetir
        self.cat_par = {}
        for p in pares:
            k = (p["dibujado_id"], p["video_id"], p["tid"]); assert k not in self.cat_par, k
            v0, t0, c0 = self.dib[p["dibujado_id"]]
            assert (p["dibujado_video_id"], p["dibujado_tid"], p["clase"]) == (v0, t0, c0), p
            assert self.cat[p["video_id"]].get(p["tid"]) == c0, ("objeto de otra clase", p)
            assert (p["categoria"], p["base"]) in PRINCIPAL, p
            self.cat_par[k] = (p["categoria"], p["base"])
        esperado = {(d, v, t) for d, (v0, t0, c) in self.dib.items() for v, t in self.obj_de_clase[c] if (v, t) != (v0, t0)}
        assert set(self.cat_par) == esperado, ("tabla incompleta o con sobrantes", len(set(self.cat_par) ^ esperado))
        # la lista resumida (iguales) coincide con los no «distinto» de la tabla
        ig = {(o["dibujado_id"], i["video_id"], i["tid"]): (i["categoria"], i["base"]) for o in L["objetos"] for i in o["iguales"]}
        assert ig == {k: x for k, x in self.cat_par.items() if x[0] != "distinto"}, "iguales ≠ tabla completa"
        # pautas de pose
        P = json.load(open(POSE))["objetos"]; assert set(P) == set(self.dib)
        self.niv = {}                                   # (dibujado, video, tid) -> {idx: nivel}
        for d, o in P.items():
            assert (o["video_id"], o["tid"]) == self.dib[d][:2]
            self.niv[(d, o["video_id"], o["tid"])] = {int(i): NIVEL[n] for i, n in o["frames"].items()}
        PI = json.load(open(POSE_IG))["objetos"]
        con_pose = {k for k, x in self.cat_par.items() if x[0] in ("mismo", "modelo_otro_color")}
        claves = set()
        for k, o in PI.items():
            kk = (o["dibujado_id"], o["video_id"], o["tid"]); claves.add(kk)
            assert self.cat_par[kk] == (o["categoria"], o["base"]), kk
            self.niv[kk] = {int(i): NIVEL[n] for i, n in o["frames"].items()}
        assert claves == con_pose, ("pose de iguales distinta de mismo + modelo_otro_color", len(claves ^ con_pose))
        self.split = {}
        for d, o in P.items():
            self.split[d] = o["split"]

    def cajas(self, v, i):
        tr = self.ann[v]["trajectories"]
        return [b["tid"] for b in tr[i]] if i < len(tr) else []

    def papeles(self, d, sens="principal"):
        """{(video, tid): papel} para los objetos de la clase del dibujado d; y el conjunto de objetos de clase mal puesta."""
        v0, t0, c = self.dib[d]; mapa = dict(PRINCIPAL); mapa.update(SENS[sens])
        pap = {(v0, t0): "pos"}
        for v, t in self.obj_de_clase[c]:
            if (v, t) != (v0, t0):
                pap[(v, t)] = mapa[self.cat_par[(d, v, t)]]
        return pap, (self.mal if sens == "clase_mal_puesta_excluida" else set())


def etiquetar(datos, d, vids, idxs, sens="principal"):
    """Etiquetas de los frames (vids[g], idxs[g]) para las consultas del dibujado d. Devuelve dict de arrays int8."""
    v0, t0, c = datos.dib[d]; pap, mal = datos.papeles(d, sens)
    N = len(vids); p1 = np.zeros(N, np.int8); p3 = np.full(N, -1, np.int8); niv = np.full(N, -1, np.int8)
    nivv = np.full(N, -1, np.int8); g5 = np.zeros(N, np.int8)
    porv = collections.defaultdict(list)
    for g, v in enumerate(vids):
        porv[v].append(g)
    vids_c = {v for v, _ in pap}
    regla = {}
    for v in vids_c:
        ps = [p for (w, t), p in pap.items() if w == v]
        regla[v] = "a" if "pos" in ps else ("b" if "exc" in ps else "c")
    for v, gs in porv.items():
        if v not in vids_c:
            continue                                      # video sin objetos de c: p1 = 0, p3 fuera, g5 = 0
        r = regla[v]
        for g in gs:
            i = int(idxs[g]); bs = [t for t in datos.cajas(v, i) if (v, t) in pap]
            pos = [t for t in bs if pap[(v, t)] == "pos"]
            if r == "a":
                if pos:
                    p1[g] = 1; p3[g] = 1
                    ls = [datos.niv.get((d, v, t), {}).get(i, -1) for t in pos]   # sin pauta (p. ej. dudoso como mismo): sin nivel
                    ls = [x for x in ls if x >= 0]
                    niv[g] = max(ls) if ls else -1
                    if v == v0 and t0 in pos:
                        nivv[g] = datos.niv[(d, v0, t0)].get(i, -1)
                    g5[g] = 2 + niv[g] if niv[g] >= 0 else -1
                else:
                    p1[g] = -1; g5[g] = -1
            elif r == "b":
                p1[g] = -1; g5[g] = -1
            else:
                negs = [t for t in bs if pap[(v, t)] == "neg" and (v, t) not in mal]
                if any((v, t) in mal for t in bs) and not negs:
                    p1[g] = -1; g5[g] = -1                  # sensibilidad: el frame solo tiene cajas de clase mal puesta
                elif negs:
                    p3[g] = 0; g5[g] = 1
    return {"p1": p1, "p3": p3, "niv": niv, "nivv": nivv, "g5": g5, "reglas": collections.Counter(regla.values())}


def autoprueba():
    """Casos chicos a mano, sin datos reales."""
    class F:   # datos falsos: clase c con objetos (v,0) dibujado, (v,1) distinto, (w,0) mismo, (x,0) dudoso, (y,0) distinto
        dib = {"A": ("v", 0, "c")}; mal = set()
        cat_par = {("A", "v", 1): ("distinto", None), ("A", "w", 0): ("mismo", "apariencia"), ("A", "x", 0): ("dudoso", None),
                   ("A", "y", 0): ("distinto", None)}
        obj_de_clase = {"c": [("v", 0), ("v", 1), ("w", 0), ("x", 0), ("y", 0)]}
        niv = {("A", "v", 0): {0: 2, 1: 0}, ("A", "w", 0): {0: 1}}
        caj = {("v", 0): [0, 1], ("v", 1): [0, 1], ("v", 2): [], ("w", 0): [0], ("w", 1): [], ("x", 0): [0], ("x", 1): [],
               ("y", 0): [0], ("y", 1): [], ("z", 0): []}

        def cajas(self, v, i):
            return self.caj[(v, i)]
        papeles = Datos.papeles
    f = F()
    vids = ["v", "v", "v", "w", "w", "x", "x", "y", "y", "z"]; idxs = [0, 1, 2, 0, 1, 0, 1, 0, 1, 0]
    e = etiquetar(f, "A", vids, idxs)
    assert e["p1"].tolist() == [1, 1, -1, 1, -1, -1, -1, 0, 0, 0], e["p1"]
    assert e["p3"].tolist() == [1, 1, -1, 1, -1, -1, -1, 0, -1, -1], e["p3"]
    assert e["niv"].tolist() == [2, 0, -1, 1, -1, -1, -1, -1, -1, -1], e["niv"]
    assert e["nivv"].tolist() == [2, 0, -1, -1, -1, -1, -1, -1, -1, -1], e["nivv"]
    assert e["g5"].tolist() == [4, 2, -1, 3, -1, -1, -1, 1, 0, 0], e["g5"]
    e = etiquetar(f, "A", vids, idxs, "dudoso_como_distinto")
    assert e["p1"].tolist()[5:7] == [0, 0] and e["p3"].tolist()[5:7] == [0, -1]
    e = etiquetar(f, "A", vids, idxs, "dudoso_como_mismo")
    assert e["p1"].tolist()[5:7] == [1, -1] and e["niv"].tolist()[5] == -1
    e = etiquetar(f, "A", vids, idxs, "sin_apariencia")
    assert e["p1"].tolist()[3:5] == [-1, -1] and e["p3"].tolist()[3] == -1
    f.mal = {("y", 0)}; e = etiquetar(f, "A", vids, idxs, "clase_mal_puesta_excluida")
    assert e["p1"].tolist()[7:9] == [-1, 0] and e["p3"].tolist()[7] == -1
    print("autoprueba de etiquetas OK")


if __name__ == "__main__":
    autoprueba()
