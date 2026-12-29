"""Additive aggregations over the per-video index: raw sum and noisy-OR. A patch contributes the product of its similarity
to its own centroid and the similarity of that centroid to the sketch, both clipped at zero."""
import torch
import torch.nn.functional as F

BETA = 0.05              # floor of the contribution of a patch in noisy-OR
P_MAX = 1.0 - 1e-6       # cap of the probability of a patch
ELEMENTOS = 12_000_000   # frames × patches × sketches per block


def _vecinos(x, relleno, op):
    y = F.pad(x, (1, 1, 1, 1), value=relleno)
    return op(op(y[..., :-2, 1:-1], y[..., 2:, 1:-1]), op(y[..., 1:-1, :-2], y[..., 1:-1, 2:]))


def noisy_or_regiones(g):
    """g: frames × sketches × rows × columns in float64, the probability of each patch (0 below the floor). A region is a
    4-connected set of patches with p > 0 and adds -log(1 - its largest p). Returns frames × sketches."""
    mask = g > 0
    h, w = g.shape[-2:]
    m = g
    while True:   # the largest p of each region, spread to all its patches
        m2 = torch.where(mask, torch.maximum(m, _vecinos(m, 0.0, torch.maximum)), m)
        if torch.equal(m2, m):
            break
        m = m2
    idx = torch.arange(h * w, device=g.device, dtype=torch.int32).view(1, 1, h, w).expand(g.shape)
    r = torch.where(mask, idx, torch.full_like(idx, h * w))
    while True:   # the smallest linear index of each region: its only representative
        r2 = torch.where(mask, torch.minimum(r, _vecinos(r, h * w, torch.minimum)), r)
        if torch.equal(r2, r):
            break
        r = r2
    return torch.where(mask & (r == idx), -torch.log(1.0 - m), torch.zeros_like(m)).sum((2, 3))


def aditivas(Xs, C, lab, n, T, Qt, grilla=None, beta=BETA):
    """Xs: the n × T patches of the saved frames, flattened in row order; C and lab: the index; Qt: dimension × sketches.
    Returns 'raw-sum' (n × sketches, float64) and, given the (rows, columns) of the patch grid, also 'noisy-or'."""
    if grilla is not None and grilla[0] * grilla[1] != T:
        raise ValueError('la grilla no corresponde a los patches de cada frame')
    propia = (Xs * C[lab]).sum(1).clamp_min(0).double()   # each patch against its own centroid
    centros = (C @ Qt).clamp_min(0).double()              # each centroid against each sketch
    paso = max(1, ELEMENTOS // (T * Qt.shape[1]))
    sumas, nors = [], []
    for a in range(0, n, paso):
        b = min(n, a + paso)
        s = (propia[a * T:b * T].unsqueeze(1) * centros[lab[a * T:b * T]]).view(b - a, T, -1)
        sumas.append(s.sum(1).cpu())
        if grilla is not None:
            p = torch.where(s > beta, (s - beta) / (1 - beta), torch.zeros_like(s)).clamp_max(P_MAX)
            nors.append(noisy_or_regiones(p.permute(0, 2, 1).reshape(b - a, -1, *grilla)).cpu())
    salidas = {'raw-sum': torch.cat(sumas)}
    if grilla is not None:
        salidas['noisy-or'] = torch.cat(nors)
    return salidas
