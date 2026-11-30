"""Harmonic display fill; analytical values and validity stay separate."""
import numpy as np
from scipy.ndimage import convolve, distance_transform_edt, zoom
KERNEL=np.array([[0,.25,0],[.25,0,.25],[0,.25,0]],dtype='float32')
def fill_multiscale(height, known, log):
    """Coarse-to-fine approximate harmonic fill, fixing every measured height.

    Coarse constraints are block means of available measured heights. Missing
    cells relax toward their four neighbours; outer edges use zero flux.
    Only display heights are interpolated, never analytical coverage.
    """
    h, w = height.shape
    if max(h, w) > 32:
        shape = ((h + 1) // 2 * 2, (w + 1) // 2 * 2)
        sums = np.zeros(shape, dtype='float32')
        counts = np.zeros(shape, dtype='float32')
        sums[:h, :w] = height
        counts[:h, :w] = known
        sums = sums.reshape(shape[0] // 2, 2, shape[1] // 2, 2).sum(axis=(1, 3))
        counts = counts.reshape(shape[0] // 2, 2, shape[1] // 2, 2).sum(axis=(1, 3))
        coarse = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
        filled = fill_multiscale(coarse, counts > 0, log)
        current = zoom(filled, (h / filled.shape[0], w / filled.shape[1]), order=1,
                       mode='nearest', grid_mode=True, prefilter=False)
    else:
        indices = distance_transform_edt(~known, return_distances=False, return_indices=True)
        current = height[tuple(indices)].copy()
    current[known] = height[known]
    work = np.empty_like(current)
    # Weighted Jacobi avoids the checkerboard oscillation of plain Jacobi.
    limit = 512 if max(h, w) <= 1500 else 160
    delta = float('inf')
    for iteration in range(limit):
        convolve(current, KERNEL, output=work, mode='nearest')
        work *= .8
        work += .2 * current
        work[known] = height[known]
        if iteration % 16 == 15:
            delta = float(np.max(np.abs(work - current)))
        current, work = work, current
        if iteration % 16 == 15 and delta < 1 / 65535:
            break
    convolve(current, KERNEL, output=work, mode='nearest')
    residual = np.abs(work - current)
    residual[known] = 0
    report = {'shape': [h, w], 'iterations': iteration + 1,
              'last_max_change': delta, 'max_harmonic_residual': float(residual.max())}
    log.append(report)
    print(report, flush=True)
    return current
