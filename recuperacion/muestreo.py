"""Selección sobre la grilla de candidatos, a partir de tiempos en segundos y CLS normalizados."""
TAU, PISO = 0.95, 0.5

def regla(ts, X):
    """Sección A de rehacer_reglas.py: guarda el primero y luego cuando el coseno con el último guardado es < τ o pasó el piso."""
    sel = [0]; ult = 0
    for j in range(1, len(ts)):
        if float(X[j] @ X[ult]) < TAU or ts[j] - ts[ult] >= PISO - 1e-9:
            sel.append(j); ult = j
    return sel
