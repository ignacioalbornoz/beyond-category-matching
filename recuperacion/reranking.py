"""Reranking sobre las matrices completas, antes de aplicar exclusiones por consulta."""
import numpy as np

def densos(x):
    return np.unique(x, return_inverse=True)[1]


def hibrido(cls, ex, n_cand, cota=1.0001):
    n, nq = cls.shape
    if ex.shape != (n, nq) or cls.dtype != np.float32 or ex.dtype != np.float32:
        raise SystemExit('cls-frame o exact-patch con forma o tipo inesperados')
    if not (np.isfinite(cls).all() and np.isfinite(ex).all() and np.abs(cls).max() <= 1.0001 and np.abs(ex).max() <= cota):
        raise SystemExit('puntajes fuera de [−1; 1] o no finitos')
    filas = np.arange(n)
    out = np.empty((n, nq), dtype=np.float32)
    for j in range(nq):
        c = cls[:, j].astype(np.float64); e = ex[:, j].astype(np.float64)
        orden = np.lexsort((filas, -c))
        h = -2.0 - densos(-c) / 32768.0
        cand = orden[:n_cand]
        h[cand] = e[cand]
        h32 = h.astype(np.float32)
        if not np.array_equal(densos(h), densos(h32.astype(np.float64))):
            raise SystemExit(f'N = {n_cand}, consulta {j}: float32 cambia el orden o los empates del híbrido')
        if n_cand and n_cand < n and not (h[cand].min() > np.delete(h, cand).max()):
            raise SystemExit(f'N = {n_cand}, consulta {j}: los candidatos no quedan sobre el resto')
        out[:, j] = h32
    return out
