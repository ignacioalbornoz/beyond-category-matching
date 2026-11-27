"""Reproducción propia de los puntajes del híbrido «CLS por frame con reranking exacto» — tesis-revision (Claude), 24 nov 2026.

Implementación PROPIA desde el miniprotocolo (1e8f38b4…, punto 3) y la adenda 2 (cf965806…), sin importar hibrido_calidad.py:
  - por consulta j: orden del CLS con argsort estable de −cls (los empates quedan por número de fila ascendente);
  - C_N = las N primeras de ese orden; dentro, h = exact-patch; fuera, h = −2 − r/32768, con r el rango denso del CLS
    calculado con searchsorted sobre los valores distintos (0 = el mayor); h en float64, guardado en float32.
Compara por bytes con cada hib-N de hibrido.npz de la producción y las referencias con la semilla 0.
Además, para las 60 consultas del costo (plan.json), calcula con los T por frame de la exportación de X2 producción los bytes que
se leen con los N primeros del CLS, para cotejar los MB leídos de tiempos.json.
Solo lee; escribe un JSON nuevo.
Uso: python -I repro_hibrido_puntajes_claude.py <puntajes_G_R.npz> <hibrido.npz> <exportacion_x2> <plan.json> <salida.json>
"""
import hashlib, json, sys, time
from pathlib import Path

import numpy as np

SEMILLA0 = 'c1d6a82db5a55ce821bc6d7d20a1c8dd21e2f194c6cbdfd3fa7afd90fd2d7035'
HIBRIDO = '2d7a4b611c9fcd64a7e9a391f0f1dda6f5a93819dd1934c6e03777c4550a10cb'
GRILLA = (30, 100, 300, 1000, 3000)
DIM = 768


def sha(p, b=1 << 26):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for x in iter(lambda: f.read(b), b''):
            h.update(x)
    return h.hexdigest()


def orden_cls(c):
    return np.argsort(-c.astype(np.float64), kind='stable')


def rango_denso(c):
    asc = np.unique(c)                       # valores distintos, ascendente
    return (len(asc) - 1) - np.searchsorted(asc, c)


def hibrido_propio(cls, ex, N):
    n, nq = cls.shape
    out = np.empty((n, nq), dtype=np.float32)
    for j in range(nq):
        c = cls[:, j]
        h = -2.0 - rango_denso(c).astype(np.float64) / 32768.0
        cand = orden_cls(c)[:N]
        h[cand] = ex[cand, j].astype(np.float64)
        out[:, j] = h.astype(np.float32)
    return out


def main():
    p0, ph, de, pplan, salida = (Path(x) for x in sys.argv[1:6])
    t0 = time.time()
    R = {'script_sha256': sha(__file__), 'semilla0': [str(p0), sha(p0)], 'hibrido_npz': [str(ph), sha(ph)]}
    if R['semilla0'][1] != SEMILLA0 or R['hibrido_npz'][1] != HIBRIDO:
        raise SystemExit('huellas de entrada distintas de las esperadas')
    z0 = np.load(p0, allow_pickle=False); zh = np.load(ph, allow_pickle=False)
    cls = np.ascontiguousarray(z0['cls-frame']); ex = np.ascontiguousarray(z0['exact-patch'])
    n, nq = cls.shape
    R['forma'] = [n, nq]; R['claves_hibrido_npz'] = sorted(zh.files)
    comp = {}
    for N in (*GRILLA, 0, n):
        mio = hibrido_propio(cls, ex, N)
        suyo = zh[f'hib-{N}']
        comp[f'hib-{N}'] = {'dtype_suyo': str(suyo.dtype), 'forma_suya': list(suyo.shape),
                            'igual_por_bytes': bool(suyo.dtype == mio.dtype and suyo.shape == mio.shape and suyo.tobytes() == mio.tobytes()),
                            'n_celdas_distintas': int((suyo != mio).sum()) if suyo.shape == mio.shape else None}
    comp['hib-n_igual_exact_patch_bytes'] = bool(zh[f'hib-{n}'].tobytes() == ex.tobytes())
    for k in ('video_id', 'idx', 'cls-frame', 'exact-patch', 'centroid-max'):
        if k in zh.files:
            comp[f'{k}_igual_semilla0'] = bool(np.array_equal(zh[k], z0[k]) and zh[k].dtype == z0[k].dtype)
    R['puntajes'] = comp
    # ---- bytes leídos por consulta del costo ----
    offs = np.load(de / 'offsets.npy'); cl = np.load(de / 'claves.npz')
    Tf = np.diff(offs).astype(np.int64)
    R['exportacion'] = {'offsets_sha256': sha(de / 'offsets.npy'), 'claves_sha256': sha(de / 'claves.npz'), 'claves': sorted(cl.files),
                        'n_frames': int(len(Tf)), 'suma_T': int(Tf.sum()), 'bytes_float32': int(Tf.sum()) * DIM * 4}
    kv = [k for k in cl.files if 'video' in k][0]; ki = [k for k in cl.files if k != kv and 'idx' in k][0]
    mismo_orden = bool(cl[kv].astype(str).tolist() == z0['video_id'].astype(str).tolist() and cl[ki].astype(np.int64).tolist() == z0['idx'].astype(np.int64).tolist())
    R['exportacion']['mismo_orden_que_semilla0'] = mismo_orden
    if not mismo_orden:
        raise SystemExit('la exportación no está en el orden de la semilla 0')
    plan = json.loads(pplan.read_bytes())
    R['plan'] = {'sha256': sha(pplan), 'consultas': plan['consultas'],
                 'consultas_iguales_a_default_rng0': plan['consultas'] == sorted(int(x) for x in np.random.default_rng(0).choice(330, size=60, replace=False))}
    by = {}
    for N in GRILLA:
        v = []
        for j in plan['consultas']:
            cand = orden_cls(cls[:, j])[:N]
            v.append(int(Tf[cand].sum()) * DIM * 4)
        # ¿hay empates del CLS que crucen el corte N? Si los hay, topk podría tomar otro frame, con otro T.
        empates_en_corte = 0
        for j in plan['consultas']:
            s = np.sort(cls[:, j])[::-1]
            empates_en_corte += int(s[N - 1] == s[N])
        by[str(N)] = {'bytes_por_consulta': v, 'MB_mediana': float(np.median(v)) / 2 ** 20, 'consultas_con_empate_en_el_corte': empates_en_corte}
    R['bytes_leidos'] = by
    R['segundos'] = round(time.time() - t0, 1)
    with open(salida, 'x') as f:
        json.dump(R, f, indent=1, ensure_ascii=False, allow_nan=False)
    print('puntajes iguales:', all(v['igual_por_bytes'] for k, v in comp.items() if isinstance(v, dict)), '| orden exportación:', mismo_orden,
          '| plan:', R['plan']['consultas_iguales_a_default_rng0'], flush=True)


if __name__ == '__main__':
    main()
