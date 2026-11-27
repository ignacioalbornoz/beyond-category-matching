"""Índice por video. Los argumentos son tokens normalizados de los frames guardados y de las consultas."""
import math
import numpy as np
import torch
import torch.nn.functional as F

G = (16, 32, 64, 128, 256, 512)
BLOQUE_FR = 256

def spherical_kmeans(X, k, iters=40, seed=0):   # copia literal de exp8_scores.py / exp2_frame_retrieval.py
    g = torch.Generator(device=X.device).manual_seed(seed)
    C = X[torch.randperm(X.shape[0], generator=g, device=X.device)[:k]].clone()
    for _ in range(iters):
        lab = (X @ C.T).argmax(1)
        S = torch.zeros_like(C).index_add_(0, lab, X)
        cnt = torch.bincount(lab, minlength=k).unsqueeze(1).float()
        C = F.normalize(torch.where(cnt > 0, S / cnt.clamp(min=1), C), dim=1)
    return C, (X @ C.T).argmax(1)


def cerca_log2(adm, x):
    return min(adm, key=lambda k: (abs(math.log2(k) - math.log2(x)), k))


def admisibles(P):
    if P <= 0:
        raise SystemExit('P = 0: se rechaza (§2.2)')
    return [k for k in G if k <= P // 16]


def k_por_largo(P):
    """Regla por largo (sec:eleccion-k), con las funciones congeladas de enm7_comun."""
    Gv = admisibles(P)
    if not Gv:
        return max(1, P // 16), 'G_v vacía: excepción del §2.2'
    return cerca_log2(Gv, math.sqrt(P)), 'L'


def indice(Xs, K):
    """k-means esférico congelado (semilla 0, 40 iteraciones) y la reasignación del adaptador (pasada 42)."""
    C, _ = spherical_kmeans(Xs, K, seed=0)
    lab = (Xs @ C.T).argmax(1)
    return C, lab


def exacto_banco(torch, Pr, Qbt):
    """Máximo exacto del banco por frame GUARDADO: Pr (n × T × D, float32, GPU), bloques de 256 frames."""
    n, T, D = Pr.shape; NB = Qbt.shape[1]
    return torch.cat([(Pr[x:x + BLOQUE_FR].reshape(-1, D) @ Qbt).view(-1, T, NB).amax(1) for x in range(0, n, BLOQUE_FR)])


def r_fidelidad(x, y):
    """v7 §2.5: r*, fidelidad basada en Spearman con valor 0 por CONVENIO cuando solo el máximo sobre clusters es
    constante (el índice empata todos los frames para ese boceto). x: máximo sobre clusters del banco por frame; y: exacto.
    Casos: menos de 3 frames o exacto constante → indefinido; solo x constante → 0 por convenio; si no, el Spearman
    (rangos medios), indefinido si no es finito. Devuelve (valor o None, tipo)."""
    from scipy.stats import spearmanr
    if len(x) < 3 or np.all(y == y[0]):
        return None, 'indefinido'
    if np.all(x == x[0]):
        return 0.0, 'cero_por_empate_total'
    r = spearmanr(x, y).correlation
    return (float(r), 'spearman') if math.isfinite(r) else (None, 'indefinido')


def fidelidad_de(Gb, Eb):
    """§2.5 desde las matrices frames × banco (numpy float32): F = mediana de los r* válidos si hay al menos ceil(|B|/2);
    devuelve (F, conteos, r*). Las dos matrices tienen que ser finitas (si no, se detiene)."""
    if not (np.isfinite(Gb).all() and np.isfinite(Eb).all()):
        raise SystemExit('matrices del banco no finitas: se detiene (EN7V6-4)')
    NB = Eb.shape[1]
    res = [r_fidelidad(Gb[:, j], Eb[:, j]) for j in range(NB)]
    val = [v for v, _ in res if v is not None]
    cuenta = {'n_spearman_definidos': sum(t == 'spearman' for _, t in res),
              'n_ceros_por_empate_total': sum(t == 'cero_por_empate_total' for _, t in res),
              'n_indefinidos': sum(t == 'indefinido' for _, t in res), 'n_validos_para_F': len(val)}
    F = float(np.median(val)) if len(val) >= math.ceil(NB / 2) else None
    return F, cuenta, [v for v, _ in res]


def fidelidad(C, lab, n, T, Qbt, Eb):
    NB = Qbt.shape[1]
    Gb = (C @ Qbt)[lab].view(n, T, NB).amax(1).cpu().numpy()
    return fidelidad_de(Gb, Eb)


def busqueda(Gv, i0, F, phi):
    """§2.4: heurística determinista. F(i) → valor o None. Devuelve (índice, motivo, recorrido)."""
    rec = []

    def f(i):
        v = F(i); rec.append([Gv[i], v]); return v
    v0 = f(i0)
    if v0 is None:
        return i0, 'F indefinida', rec
    if v0 >= phi:
        lo, hi = 0, i0
    else:
        lo, hi = i0 + 1, len(Gv) - 1
        if lo > hi:
            return i0, 'sin K mayor admisible', rec
        vh = f(hi)
        if vh is None or vh < phi:
            return hi, 'no alcanza phi en el máximo admisible', rec
    while lo < hi:
        mid = (lo + hi) // 2
        vm = f(mid)
        if vm is not None and vm >= phi:
            hi = mid
        else:
            lo = mid + 1
    return lo, 'menor K del recorrido con F >= phi', rec


def seleccionar(Pr, Qbt, phi):
    """La función de selección por video (§2.2 a §2.5), completa: entra Pr (frames guardados, n × T × D, GPU) y el banco;
    sale K, C y lab del K DEVUELTO, con recorrido (K, F, Spearman definidos) y motivo. Caché interna por K del mismo
    recorrido, vacía al entrar (EN7-v3-2). Es la función de despliegue para cualquier video (incluida la excepción de
    G_v vacía); el constructor de mapas del estudio no lo es (rechaza P < 4 por F64)."""
    n, T, D = Pr.shape; Xs = Pr.reshape(-1, D); P = Xs.shape[0]
    if n == 0:
        raise SystemExit('video sin frames guardados: se rechaza (§2.2)')
    Gv = admisibles(P)
    if not Gv:
        ke = max(1, P // 16); C, lab = indice(Xs, ke)
        return {'K': ke, 'C': C, 'lab': lab, 'motivo': 'G_v vacía: excepción del §2.2', 'recorrido': []}
    Eb = exacto_banco(torch, Pr, Qbt).cpu().numpy()
    cache = {}

    def F(i):
        K = Gv[i]
        if K not in cache:
            C, lab = indice(Xs, K); f, cu, _ = fidelidad(C, lab, n, T, Qbt, Eb); cache[K] = (C, lab, f, cu['n_validos_para_F'])
        return cache[K][2]
    i0 = Gv.index(cerca_log2(Gv, math.sqrt(P)))
    i, motivo, rec = busqueda(Gv, i0, F, phi)
    K = Gv[i]
    if K not in cache:
        raise RuntimeError('la búsqueda devolvió un K no visitado')
    return {'K': K, 'C': cache[K][0], 'lab': cache[K][1], 'motivo': motivo,
            'recorrido': [[k, f, cache[k][3]] for k, f in rec]}


def puntuar(C, lab, n, T, Qt):
    """Máximo sobre clusters: Qt es D × NQ en la GPU; devuelve n × NQ."""
    return (C @ Qt)[lab].view(n, T, Qt.shape[1]).amax(1)
