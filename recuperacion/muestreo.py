"""Selection over the grid of candidates, from times in seconds and normalized CLS vectors."""
TAU, PISO = 0.95, 0.5

def regla(ts, X):
    """Section A of rehacer_reglas.py: saves the first frame and then whenever the cosine with the last saved frame is < τ or the elapsed time since that frame is >= PISO - 1e-9 seconds."""
    sel = [0]; ult = 0
    for j in range(1, len(ts)):
        if float(X[j] @ X[ult]) < TAU or ts[j] - ts[ult] >= PISO - 1e-9:
            sel.append(j); ult = j
    return sel
