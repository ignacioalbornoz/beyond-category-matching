"""enc_eval.py (v6): p123 de 140 y contrastes de la comparación de encoders. tesis-algoritmos, 26 nov 2026.
v2, por la adenda 1 (8c061df6…): centroid-max publicado como control técnico en cada p123 (A3); control de hardware con cotejo de
cada macro por medida, análisis y split a tres decimales, soporte por clase y deltas sin redondear (A2); meta330 publicada (A1);
V3 rotulada como categoría con Sketchy. v3 (dictamen de Codex dc72ddfb…, condiciones 1 a 3): admitir exige una repetición conforme
de esa misma corrida (huella de puntajes.npz y de control.json, código, 20 primeros videos, bytes iguales y diferencias cero); el
control WS es obligatorio en cada informe (--control skdino-ws) y precede a los encoders; el cotejo a tres decimales usa
Decimal(str(valor)) con ROUND_HALF_UP en los dos lados. v4 (adenda 2): admitir exige que control.json sea de una TITAN RTX y
lleve la huella de la adenda 2. v5 (adenda 3): admite zse-sbir y sake; sake es solo global (sin <e>-fb ni sus contrastes).
v6 (dictamen de Codex 1883eb7b…, punto 2): para zse-sbir y sake, control.json y repetibilidad.json tienen que llevar exactamente la
huella de la adenda 3 y la del extractor v5, fijadas aquí; si falta o difiere cualquiera, se rechaza. Las huellas cotejadas quedan
en el informe.
Miniprotocolo docs/MINIPROTOCOLO_ENCODERS_ALGORITMOS_20261126/MINIPROTOCOLO.txt (c152ddb8…), secciones 6 a 8. CPU. Reutiliza sin cambios el adaptador auditado de X4 v2c, igual que hq_eval.py: publicada(), correr_p123(),
diferencias_con_publicada() y C.boot de p123_comun.

Uso: python -I enc_eval.py --tag T --encoders e1,e2,... [--control skdino-ws]
  Lee ws/enm8/encoders_20261126/<encoder>/{puntajes.npz, control.json} (copias comprobadas contra control.json).
  - Control de hardware (si se da --control skdino-ws): |dif| ≤ 1e-3 frente a cls-frame y exact-patch de la semilla 0 publicada y
    medidas de su p123 iguales a tres decimales a las publicadas. Si falla, se detiene.
  - p123 con cls-frame y exact-patch publicados (referencia; tienen que repetir la p123 publicada) y <e>-cls, <e>-fb de cada encoder.
  - Contrastes C.boot (B = 2.000, default_rng(0) dentro de C.boot), descriptivos y sin Holm, en todo, test y train:
    <e>-cls − cls-frame, <e>-fb − exact-patch, <e>-fb − <e>-cls y vjepa21-l − vjepa2-l (si están los dos), en cada medida.
  Escribe ws/enm8/encoders_20261126/eval_<T>/informe.json (444). No imprime medidas.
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
TECNICO = 'centroid-max'                       # A3: control técnico, fuera de la tabla y de los contrastes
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
    """El evaluador de X4 v2c por la huella de su contrato (igual que hq_eval.py)."""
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
    """puntajes.npz de un encoder: huella de control.json, mismas filas que la semilla 0, forma y finitud."""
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
    """Tres decimales con la convención del manuscrito: Decimal(str(valor)) y ROUND_HALF_UP."""
    return None if v is None else Decimal(str(v)).quantize(Decimal('0.001'), rounding=ROUND_HALF_UP)


def cotejo_p123(res, pub, pares):
    """A2: cada macro por análisis, medida y split, redondeada a tres decimales con la misma función en los dos lados; soporte
    (clases con valor definido) igual; deltas sin redondear. pares: [(método en res, método en pub)]."""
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
    # control de hardware (§6): obligatorio (--control skdino-ws) y antes de cualquier encoder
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
    # p123 de todos (§7)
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
    # contrastes (§8)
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
