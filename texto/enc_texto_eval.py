"""enc_texto_eval.py: p123 of 140 and contrasts of addendum 4 (text and fusion). tesis-algoritmos, 27 Nov 2026. CPU. Same audited adapter as enc_eval.py (X4 v2c by the fingerprint of its contract): publicada(), correr_p123(),
diferencias_con_publicada() and C.boot. Reads texto.npz and registro.json from enc_texto.py, by the fingerprint of the record.
- p123 with the published cls-frame, exact-patch and centroid-max (technical control; they must repeat the published one) and the 10 methods.
- T4 contrasts on all, test and train, on object Hit@10 and AP, P2 and AP_misma (the other six measures are archived as macros).
Usage: python -I enc_texto_eval.py --tag T --texto DIR_DE_enc_texto --registro-sha SHA
"""
import argparse, hashlib, importlib.util, json, math, os, sys
from pathlib import Path

W8 = Path(os.environ.get("TESIS_DATOS", "datos")) / 'vidvrd_anotado/rehacer_encoder/ws/enm8'
BASE = W8 / 'encoders_20261126'
CODX = W8 / 'codigo_x4c'
X4_CONTRATO = 'af23efe889fd91d7e54f8e200634e23bcb0549a663b01233aaf8ac5d5aea98e0'
TVEC_CONTRATO = '2d2d9ceea4180ae126c9e52f7c61c9df17035074f95324414c68e0bbdf6fb06f'
META330 = (W8 / 'eval_e1e2_v5' / 'L' / 'entradas' / 'meta330.json', '4ae06b8890912c6795a1b20fc022587a6e07376d46aadc70cca80f3e3db1afdf')
ADENDA4 = '6cc56ec6941b56101d63e0807053288c56465c98ab1ae32ce7d6f2bcb4f12caa'   # ADENDA4.txt
PRODUCTOR_SHA = '0d5817286c0b1e763acff3f9413b45a6c4501e135a5d2ed68ccd24008abe7069'
INSUMOS = Path(__file__).with_name('insumos.json')
INSUMOS_SHA = '4ff159c8b71c4f0055608c5dd91c962e504c4bb05e6596e51d3bbd38d5a1895b'
REF = ('cls-frame', 'exact-patch'); TECNICO = 'centroid-max'
TORRES = ('siglip2', 'clip'); BOC = {'cls': 'cls-frame', 'fb': 'exact-patch'}
METODOS = tuple([f'texto-{t}' for t in TORRES] + [f'{f}-{b}-{t}' for f in ('rrf', 'convexa') for b in BOC for t in TORRES])
PRINC = ('P1_objeto_hit10', 'P1_objeto_AP', 'P2', 'AP_misma')
OTRAS = ('P2_v', 'P3', 'nDCG10_3', 'nDCG10_5', 'P1_clase_V2', 'P1_clase_V3')
SPLITS = ('todo', 'test', 'train')


def _sha(p, b=1 << 26):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for x in iter(lambda: f.read(b), b''):
            h.update(x)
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
    if _sha(CODX / 'contrato_x4.json') != X4_CONTRATO:
        raise SystemExit('contrato_x4.json distinto del fijado')
    os.environ['X4_CONTRATO_SHA'] = X4_CONTRATO; os.environ['ENM8T_CODIGO_SHA'] = TVEC_CONTRATO
    c = json.loads((CODX / 'contrato_x4.json').read_bytes())
    XE = _cargar('x4_evaluar', CODX / 'x4_evaluar.py', c['codigo']['x4_evaluar.py']); XE.arranque()
    return XE


def contraste(C, pr, k, a, b):
    x, y = pr[k][a]['por_clase'], pr[k][b]['por_clase']
    cl = sorted(c for c in set(x) & set(y) if x[c] is not None and y[c] is not None)
    if not cl:
        return {'indefinido': True, 'resta': f'{a} − {b}'}
    r = C.boot(x, y); lo, hi = r['ic95']
    return {**r, 'resta': f'{a} − {b}', 'soporte_clases': len(cl), 'clases': cl,
            'lectura': 'bajo_cero' if hi < 0 else ('sobre_cero' if lo > 0 else 'incluye_cero')}


def validar_control(reg):
    if _sha(INSUMOS) != INSUMOS_SHA or reg.get('insumos_sha256') != INSUMOS_SHA:
        raise SystemExit('insumos distintos de los cotejados')
    if reg.get('codigo_sha256') not in (PRODUCTOR_SHA, 'd697adce8d202cfce90425e6d4905b95b8fd428c84181d5f70a02ea85fe1650e') or reg.get('k_rrf') != 60 or reg.get('alfa_texto') != 0.85:
        raise SystemExit('productor o coeficientes distintos de la adenda cotejada')
    anclas = json.loads(INSUMOS.read_bytes())
    nombres = {'siglip2-so': 'siglip2', 'clip-l14': 'clip'}
    controles = reg.get('control_globales', {})
    if set(controles) != set(nombres):
        raise SystemExit('faltan o sobran controles visuales')
    for e, torre in nombres.items():
        fuente = anclas[torre]
        esperado = {'control_json': fuente['control'], 'globales_npz': fuente['globales.npz']}
        if reg.get('globales', {}).get(e) != esperado or reg.get('pesos', {}).get(torre + '_model_safetensors') != fuente['pesos']:
            raise SystemExit(f'{e}: entradas diferentes de las admitidas')
        v = controles[e]
        dif = v.get('max_abs_G_Qg_menos_cls_admitido')
        if (v.get('conforme') is not True or type(dif) not in (float, int)
                or not math.isfinite(dif) or not 0 <= dif <= 1e-5):
            raise SystemExit(f'{e}: control visual incompleto o fuera de tolerancia')


def main():
    import numpy as np
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True); ap.add_argument('--texto', required=True); ap.add_argument('--registro-sha', required=True)
    a = ap.parse_args()
    d = Path(a.texto)
    if _sha(d / 'registro.json') != a.registro_sha:
        raise SystemExit('registro.json distinto del dado')
    reg = json.loads((d / 'registro.json').read_bytes())
    if reg.get('adenda4') != ADENDA4 or _sha(d / 'texto.npz') != reg['salida']['texto.npz'] or sorted(reg['metodos']) != sorted(METODOS):
        raise SystemExit('registro de otra adenda, otro texto.npz u otros métodos')
    validar_control(reg)
    out = BASE / f'eval_{a.tag}'; out.mkdir(parents=False, exist_ok=False)
    XE = x4(); X, T, C7, E, SUB, ES = XE.arranque(); C = E.PC
    pub, z0, meta330, mref = XE.publicada()
    if _sha(META330[0]) != META330[1] or json.loads(Path(META330[0]).read_bytes()) != meta330:
        raise SystemExit('meta330 de publicada() distinta de la fijada')
    z = np.load(d / 'texto.npz', allow_pickle=False)
    if not (np.array_equal(z['video_id'], z0['video_id']) and np.array_equal(z['idx'], z0['idx'])):
        raise SystemExit('filas distintas de la semilla 0')
    n = len(z0['idx'])
    arrs = {'video_id': np.ascontiguousarray(z0['video_id']), 'idx': np.ascontiguousarray(z0['idx']),
            **{m: np.ascontiguousarray(z0[m]) for m in REF + (TECNICO,)}, **{m: np.ascontiguousarray(z[m]) for m in METODOS}}
    for m in METODOS:
        if arrs[m].dtype != np.float64 or arrs[m].shape != (n, 330) or not np.isfinite(arrs[m]).all():
            raise SystemExit(f'{m}: forma o finitud')
    metodos = list(REF) + [TECNICO] + list(METODOS)
    dd = C7.MUESTREO / f'encoders_20261126_{a.tag}_eval'; dd.mkdir(parents=False, exist_ok=False)
    res, regev = XE.correr_p123(dd, 'texto', arrs, meta330, tuple(metodos), n)
    inf = {'adenda4': ADENDA4, 'codigo_sha256': _sha(__file__), 'registro_texto': [str(d / 'registro.json'), a.registro_sha], 'B': C.B,
           'tecnico': TECNICO, 'productor_sha256': reg['codigo_sha256'], 'insumos_sha256': INSUMOS_SHA,
           'rotulos': {'P1_clase_V2': 'categoría, 140 consultas de dibujantes', 'P1_clase_V3': 'categoría, 190 consultas de Sketchy'},
           'evaluacion': regev, 'controles': {}, 'splits': {}}
    inf['controles']['referencias_repiten_publicada'] = XE.diferencias_con_publicada(res, pub, REF + (TECNICO,)) == []
    if not inf['controles']['referencias_repiten_publicada']:
        (out / 'informe.json').write_text(json.dumps(inf, indent=1, ensure_ascii=False, allow_nan=False))
        raise SystemExit('las referencias no repiten la p123 publicada')
    pares = [(f'texto-{t}', 'cls-frame') for t in TORRES]
    for f in ('rrf', 'convexa'):
        for b, ref in BOC.items():
            for t in TORRES:
                pares += [(f'{f}-{b}-{t}', ref), (f'{f}-{b}-{t}', f'texto-{t}')]
    for sp in SPLITS:
        pr = res['splits'][sp]['analisis']['principal']
        inf['splits'][sp] = {'macro': {k: {m: pr[k][m]['macro'] for m in metodos if m != TECNICO} for k in PRINC + OTRAS},
                             'soporte': {k: {m: {campo: pr[k][m][campo] for campo in ('n_objetos_definidos', 'n_clases_definidas')}
                                             for m in metodos if m != TECNICO} for k in PRINC},
                             'contrastes': {k: {f'{x} - {y}': contraste(C, pr, k, x, y) for x, y in pares} for k in PRINC}}
    p = out / 'informe.json'; p.write_text(json.dumps(inf, indent=1, ensure_ascii=False, allow_nan=False)); os.chmod(p, 0o444)
    print('LISTO eval', a.tag, json.dumps(inf['controles']), flush=True)


if __name__ == '__main__':
    main()
