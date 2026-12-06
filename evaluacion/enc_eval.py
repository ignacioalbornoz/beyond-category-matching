"""enc_eval.py (v6): p123 of 140 and contrasts of the encoder comparison. tesis-algoritmos, 26 Nov 2026.
v2, per addendum 1 (8c061df6…): centroid-max published as technical control in each p123 (A3); hardware control with a check of
each macro by measure, analysis and split to three decimals, support by class and unrounded deltas (A2); meta330 published (A1);
V3 labeled as category with Sketchy. v3 (Codex verdict dc72ddfb…, conditions 1 to 3): admitting requires a conforming repetition
of that same run (fingerprint of puntajes.npz and of control.json, code, first 20 videos, equal bytes and zero differences); the
WS control is mandatory in each report (--control skdino-ws) and precedes the encoders; the three-decimal check uses
Decimal(str(valor)) with ROUND_HALF_UP on both sides. v4 (addendum 2): admitting requires control.json to come from a TITAN RTX and
to carry the fingerprint of addendum 2. v5 (addendum 3): admits zse-sbir and sake; sake is global only (without <e>-fb or its contrasts).
v6 (Codex verdict 1883eb7b…, point 2): for zse-sbir and sake, control.json and repetibilidad.json must carry exactly the
fingerprint of addendum 3 and that of extractor v5, fixed here; if either is missing or differs, it is rejected. The checked fingerprints are kept
in the report.
Mini-protocol docs/MINIPROTOCOLO_ENCODERS_ALGORITMOS_20261126/MINIPROTOCOLO.txt (c152ddb8…), sections 6 to 8. CPU. Reuses unchanged the audited adapter of X4 v2c, like hq_eval.py: publicada(), correr_p123(),
diferencias_con_publicada() and C.boot of p123_comun.

Usage: python -I enc_eval.py --tag T --encoders e1,e2,... --control skdino-ws
  Reads ws/enm8/encoders_20261126/<encoder>/{puntajes.npz, control.json} (copies checked against control.json).
  - Required hardware control (--control skdino-ws): |dif| ≤ 1e-3 against cls-frame and exact-patch of the published seed 0 and
    measures of its p123 equal to the published ones to three decimals. If it fails, it stops.
  - p123 with the published cls-frame and exact-patch (reference; they must repeat the published p123) and <e>-cls, <e>-fb of each encoder.
  - C.boot contrasts (B = 2,000, default_rng(0) inside C.boot), descriptive and without Holm, on all, test and train:
    <e>-cls − cls-frame, <e>-fb − exact-patch, <e>-fb − <e>-cls and vjepa21-l − vjepa2-l (if both are present), on each measure.
  Writes ws/enm8/encoders_20261126/eval_<T>/informe.json (444). It does not print measures.
"""
import argparse, hashlib, importlib.util, io, json, os, sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

W8 = Path(os.environ.get("TESIS_DATOS", "datos")) / 'vidvrd_anotado/rehacer_encoder/ws/enm8'
BASE = W8 / 'encoders_20261126'
CODX = W8 / 'codigo_x4c'
X4_CONTRATO = 'af23efe889fd91d7e54f8e200634e23bcb0549a663b01233aaf8ac5d5aea98e0'
TVEC_CONTRATO = '2d2d9ceea4180ae126c9e52f7c61c9df17035074f95324414c68e0bbdf6fb06f'
MINIPROTOCOLO = ('MINIPROTOCOLO_ENCODERS_ALGORITMOS_20261126/MINIPROTOCOLO.txt',
                 'c152ddb8ff9e2360dcfa8cbe212b84ea10743fc031c3146ee8ff8b9f84d48110')
META330 = (W8 / 'eval_e1e2_v5' / 'L' / 'entradas' / 'meta330.json',
           '4ae06b8890912c6795a1b20fc022587a6e07376d46aadc70cca80f3e3db1afdf')
ADENDA1 = '8c061df6c5df18f2439b3b70f12e0f514a153097f94af87673ff566ba7791f46'
ADENDA2 = 'd70199bae55e3a1bb16de234b78413f1f32c5b0e9d302b720755d0b4243c97e9'
REF = ('cls-frame', 'exact-patch')
TECNICO = 'centroid-max'                       # A3: technical control, outside the table and the contrasts
ROTULOS = {'P1_clase_V2': 'categoría con los 140 bocetos de dibujantes', 'P1_clase_V3': 'categoría con las 190 consultas de Sketchy'}
PRINC = ('P1_objeto_hit10', 'P1_objeto_AP', 'P2', 'AP_misma')
OTRAS = ('P2_v', 'P3', 'nDCG10_3', 'nDCG10_5', 'P1_clase_V2', 'P1_clase_V3')
SPLITS = ('todo', 'test', 'train')
TOL_HW = 1e-3
ENCODERS = ('skdino-ws', 'dinov3-b16', 'siglip2-so', 'clip-l14', 'vjepa21-l', 'vjepa2-l', 'zse-sbir', 'sake')
SOLO_GLOBAL = ('sake',)
ADENDA3 = '83260c3fe6c6cc0c672ed54b656d1bc48d811361ee8a40625bc745e995ce6819'
EXTRACTOR_V5 = '53443a57e7955c2ccc34de54313a793ed78530afcd9e9f1e981e81299eb9aef1'
SBIR = ('zse-sbir', 'sake')


def _sha(p, bloque=1 << 26):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(bloque), b''):
            h.update(b)
    return h.hexdigest()


def _cargar(nombre, ruta, h):
    b = Path(ruta).read_bytes()
    if hashlib.sha256(b).hexdigest() != h:
        raise SystemExit(f'{ruta}: huella distinta de la esperada')
    m = importlib.util.module_from_spec(importlib.util.spec_from_loader(nombre, loader=None))
    m.__file__ = str(ruta); sys.modules[nombre] = m
    exec(compile(b, m.__file__, 'exec'), m.__dict__)
    return m


def x4():
    """The X4 v2c evaluator, by the fingerprint of its contract (like hq_eval.py)."""
    if _sha(CODX / 'contrato_x4.json') != X4_CONTRATO:
        raise SystemExit('contrato_x4.json distinto del fijado')
    os.environ['X4_CONTRATO_SHA'] = X4_CONTRATO
    os.environ['ENM8T_CODIGO_SHA'] = TVEC_CONTRATO
    c = json.loads((CODX / 'contrato_x4.json').read_bytes())
    XE = _cargar('x4_evaluar', CODX / 'x4_evaluar.py', c['codigo']['x4_evaluar.py'])
    XE.arranque()
    return XE


def escribir(p, d):
    tmp = Path(str(p) + '.tmp'); tmp.write_text(json.dumps(d, indent=1, ensure_ascii=False)); tmp.rename(p); os.chmod(p, 0o444)


def admitir(e, z0):
    """Check the scores against the hash in control.json, the seed-0 rows, the expected shape and finiteness."""
    import numpy as np
    d = BASE / e
    ctl = json.loads((d / 'control.json').read_bytes())
    if (ctl['encoder'] != e or ctl['miniprotocolo'] != MINIPROTOCOLO[1] or ctl.get('adenda1') != ADENDA1
            or ctl['consultas']['meta330'][1] != META330[1] or _sha(d / 'puntajes.npz') != ctl['salidas']['puntajes.npz']
            or ctl.get('adenda2') != ADENDA2 or ctl.get('gpu') != 'NVIDIA TITAN RTX'):
        raise SystemExit(f'{e}: control.json o puntajes.npz inconsistentes')
    z = np.load(d / 'puntajes.npz', allow_pickle=False)
    mets = ('cls',) if e in SOLO_GLOBAL else ('cls', 'fb')
    if set(z.files) != {'video_id', 'idx', *(f'{e}-{m}' for m in mets)} or bool(ctl.get('solo_global')) != (e in SOLO_GLOBAL):
        raise SystemExit(f'{e}: miembros inesperados')
    if not (np.array_equal(z['video_id'], z0['video_id']) and np.array_equal(z['idx'], z0['idx'])):
        raise SystemExit(f'{e}: filas distintas de las de la semilla 0')
    S = {m: np.ascontiguousarray(z[f'{e}-{m}']) for m in mets}
    sbir = None
    if e in SBIR:
        rr0 = json.loads((d / 'repetibilidad.json').read_bytes()) if (d / 'repetibilidad.json').exists() else {}
        sbir = {'adenda3': ctl.get('adenda3'), 'codigo_control': ctl.get('codigo_sha256'), 'codigo_repeticion': rr0.get('codigo_sha256')}
        if not (sbir['adenda3'] == ADENDA3 and sbir['codigo_control'] == EXTRACTOR_V5 and sbir['codigo_repeticion'] == EXTRACTOR_V5):
            raise SystemExit(f'{e}: adenda 3 o extractor v5 ausentes o distintos de los fijados: {sbir}')
    for m, s in S.items():
        if s.shape != (len(z0['idx']), 330) or s.dtype != np.float32 or not np.isfinite(s).all():
            raise SystemExit(f'{e}-{m}: forma, tipo o finitud')
    rp = d / 'repetibilidad.json'
    if not rp.exists():
        raise SystemExit(f'{e}: sin repetibilidad.json')
    rr = json.loads(rp.read_bytes())
    vids20 = sorted(set(z0['video_id'].tolist()))[:20]
    if not (rr.get('encoder') == e and rr.get('puntajes_sha256') == ctl['salidas']['puntajes.npz']
            and rr.get('control_sha256') == _sha(d / 'control.json') and rr.get('codigo_sha256') == ctl['codigo_sha256']
            and rr.get('videos') == vids20 and rr.get('cls_iguales_por_bytes') is True and rr.get('max_abs_cls') == 0
            and ((e in SOLO_GLOBAL and rr.get('fb_iguales_por_bytes') == 'no_aplica' and rr.get('max_abs_fb') == 'no_aplica')
                 or (e not in SOLO_GLOBAL and rr.get('fb_iguales_por_bytes') is True and rr.get('max_abs_fb') == 0))
            and rr.get('conforme') is True):
        raise SystemExit(f'{e}: repetibilidad ausente, ajena a esta corrida o no conforme')
    return S, {'sbir_huellas_cotejadas': sbir, 'control_sha256': _sha(d / 'control.json'), 'puntajes_sha256': ctl['salidas']['puntajes.npz'], 'gpu': ctl['gpu'],
               'carga': ctl['carga'], 'max_patches_por_frame': ctl['max_patches_por_frame'],
               'repetibilidad': None if rr is None else {k: rr[k] for k in ('cls_iguales_por_bytes', 'fb_iguales_por_bytes',
                                                                             'max_abs_cls', 'max_abs_fb')}}


def tres(v):
    """Three decimals with the convention of the manuscript: Decimal(str(valor)) and ROUND_HALF_UP."""
    return None if v is None else Decimal(str(v)).quantize(Decimal('0.001'), rounding=ROUND_HALF_UP)


def cotejo_p123(res, pub, pares):
    """A2: each macro by analysis, measure and split, rounded to three decimals with the same function on both sides; support
    (classes with a defined value) equal; unrounded deltas. pares: [(method in res, method in pub)]."""
    filas, ok = [], True
    for sp, vp in pub['splits'].items():
        for an, va in vp['analisis'].items():
            for k, vk in va.items():
                for mr, mp in pares:
                    if mp not in vk:
                        continue
                    x, y = res['splits'][sp]['analisis'][an][k][mr], vk[mp]
                    rx, ry = tres(x['macro']), tres(y['macro'])
                    sx = sorted(c for c, v in x['por_clase'].items() if v is not None)
                    sy = sorted(c for c, v in y['por_clase'].items() if v is not None)
                    igual = rx == ry and sx == sy
                    ok &= igual
                    filas.append({'split': sp, 'analisis': an, 'medida': k, 'metodo': mr, 'macro': x['macro'], 'publicada': y['macro'],
                                  'delta': None if x['macro'] is None or y['macro'] is None else float(x['macro']) - float(y['macro']),
                                  'tres_decimales': [None if rx is None else str(rx), None if ry is None else str(ry)],
                                  'soporte': len(sx), 'soporte_igual': sx == sy, 'igual_3_decimales': igual})
    return ok, filas


def contraste(C, pr, k, a, b):
    x, y = pr[k][a]['por_clase'], pr[k][b]['por_clase']
    cl = sorted(c for c in set(x) & set(y) if x[c] is not None and y[c] is not None)
    if not cl:
        return {'indefinido': True}
    r = C.boot(x, y)
    lo, hi = r['ic95']
    return {**r, 'resta': f'{a} − {b}', 'soporte_clases': len(cl),
            'lectura': 'bajo_cero' if hi < 0 else ('sobre_cero' if lo > 0 else 'incluye_cero')}


def main():
    import numpy as np
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--encoders', required=True)
    ap.add_argument('--control', required=True, choices=('skdino-ws',))
    a = ap.parse_args()
    encs = [e for e in a.encoders.split(',') if e]
    if any(e not in ENCODERS or e == 'skdino-ws' for e in encs) or len(set(encs)) != len(encs):
        raise SystemExit('lista de encoders inválida')
    out = BASE / f'eval_{a.tag}'
    out.mkdir(parents=False, exist_ok=False)
    XE = x4()
    X, T, C7, E, SUB, ES = XE.arranque()
    C = E.PC
    pub, z0, meta330, mref = XE.publicada()
    if _sha(META330[0]) != META330[1] or json.loads(Path(META330[0]).read_bytes()) != meta330:
        raise SystemExit('meta330 de publicada() distinta de la fijada (4ae06b88…)')
    n = len(z0['idx'])
    inf = {'miniprotocolo': list(MINIPROTOCOLO), 'adenda1': ADENDA1, 'encoders': encs, 'codigo_sha256': _sha(__file__), 'B': C.B,
           'rotulos': ROTULOS, 'tecnico': TECNICO, 'controles': {}, 'encoders_admision': {}, 'splits': {}}
    # hardware control (§6): mandatory (--control skdino-ws) and before any encoder
    if a.control == 'skdino-ws':
        S, info = admitir('skdino-ws', z0)
        dif = {'cls-frame': float(np.abs(S['cls'].astype(np.float64) - z0['cls-frame']).max()),
               'exact-patch': float(np.abs(S['fb'].astype(np.float64) - z0['exact-patch']).max())}
        arrs = {'video_id': np.ascontiguousarray(z0['video_id']), 'idx': np.ascontiguousarray(z0['idx']),
                'cls-frame': S['cls'], 'exact-patch': S['fb'], TECNICO: np.ascontiguousarray(z0[TECNICO])}
        dd = C7.MUESTREO / f'encoders_20261126_{a.tag}_control_eval'; dd.mkdir(parents=False, exist_ok=False)
        res, reg = XE.correr_p123(dd, 'control', arrs, meta330, REF + (TECNICO,), n)
        iguales, filas = cotejo_p123(res, pub, [(m, m) for m in REF + (TECNICO,)])
        finitos = bool(np.isfinite(S['cls']).all() and np.isfinite(S['fb']).all())
        inf['controles']['hardware'] = {'max_abs': dif, 'tolerancia': TOL_HW, 'finitos': finitos, 'p123_igual_a_3_decimales': iguales,
                                        'cotejo': filas, 'evaluacion': reg, 'admision': info,
                                        'conforme': bool(finitos and max(dif.values()) <= TOL_HW and iguales)}
        if not inf['controles']['hardware']['conforme']:
            escribir(out / 'informe.json', inf)
            raise SystemExit('control de hardware no conforme: se detiene')
    if not encs:
        escribir(out / 'informe.json', inf)
        print('LISTO control', a.tag, json.dumps({k: v for k, v in inf['controles']['hardware'].items() if k != 'cotejo'}, default=str),
              flush=True)
        return
    # p123 of all (§7)
    arrs = {'video_id': np.ascontiguousarray(z0['video_id']), 'idx': np.ascontiguousarray(z0['idx']),
            **{m: np.ascontiguousarray(z0[m]) for m in REF + (TECNICO,)}}
    metodos = list(REF) + [TECNICO]
    for e in encs:
        S, info = admitir(e, z0)
        for m in S:
            arrs[f'{e}-{m}'] = S[m]; metodos.append(f'{e}-{m}')
        inf['encoders_admision'][e] = info
    dd = C7.MUESTREO / f'encoders_20261126_{a.tag}_eval'; dd.mkdir(parents=False, exist_ok=False)
    res, reg = XE.correr_p123(dd, 'encoders', arrs, meta330, tuple(metodos), n)
    inf['evaluacion'] = reg
    inf['controles']['referencias_repiten_publicada'] = XE.diferencias_con_publicada(res, pub, REF + (TECNICO,)) == []
    if not inf['controles']['referencias_repiten_publicada']:
        escribir(out / 'informe.json', inf)
        raise SystemExit('las referencias no repiten la p123 publicada')
    # contrasts (§8)
    pares = []
    for e in encs:
        pares += [(f'{e}-cls', 'cls-frame')] + ([] if e in SOLO_GLOBAL else [(f'{e}-fb', 'exact-patch'), (f'{e}-fb', f'{e}-cls')])
    if 'vjepa21-l' in encs and 'vjepa2-l' in encs:
        pares += [('vjepa21-l-cls', 'vjepa2-l-cls'), ('vjepa21-l-fb', 'vjepa2-l-fb')]
    for sp in SPLITS:
        pr = res['splits'][sp]['analisis']['principal']
        inf['splits'][sp] = {
            'macro': {k: {m: pr[k][m]['macro'] for m in metodos if m != TECNICO} for k in PRINC + OTRAS},
            'contrastes': {k: {f'{x} - {y}': contraste(C, pr, k, x, y) for x, y in pares} for k in PRINC + OTRAS}}
    escribir(out / 'informe.json', inf)
    print('LISTO eval', a.tag, json.dumps(inf['controles']), flush=True)


if __name__ == '__main__':
    main()
