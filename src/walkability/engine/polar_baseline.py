"""Verified Atlas descriptor and border-routing contract."""
import struct
import subprocess
import numpy as np
from scipy import sparse
from ..runtime import ROOT, BUILD
NR, NT = 24, 72
CROP, OFFSET, RADIUS, RING_WIDTH = 240, 30, 1200, 50
DIM = 2 * NR * 37
AREA = (2 * np.arange(NR) + 1) / NR**2
HERM = np.r_[1., np.full(35, 2.), 1.]

def operator():
    """1 m quadrature of piecewise-constant 10 m cells, symmetric in 90 degrees."""
    q = 10
    coords = (np.arange(CROP * q) + .5) - RADIUS
    x, y = np.meshgrid(coords, coords)
    radius = np.hypot(x, y)
    hit = radius < RADIUS
    ring = np.floor(radius[hit] / RING_WIDTH).astype(np.int32)
    angle = np.mod(np.arctan2(y[hit], x[hit]) + np.pi / NT, 2 * np.pi)
    sector = np.floor(angle * NT / (2 * np.pi)).astype(np.int32) % NT
    rows, cols = np.nonzero(hit)
    pixel = (rows // q) * CROP + cols // q
    op = sparse.coo_matrix((np.full(len(pixel), 1 / q**2),
                           (ring * NT + sector, pixel)), shape=(NR * NT, CROP**2)).tocsr()
    assert np.min(np.asarray(op.sum(1))) > 0
    return op

def polar(values, roads, op):
    count = op @ roads.ravel().astype(float)
    affinity = np.zeros_like(values, dtype=float)
    finite = roads & np.isfinite(values)
    affinity[finite] = np.exp(-np.maximum(values[finite], 0) / 600)
    strength = np.divide(op @ affinity.ravel(), count, out=np.zeros(NR * NT), where=count > 0)
    if not hasattr(op, 'analysis_area'):
        op.analysis_area = np.asarray(op.sum(1)).ravel()
    density = count / op.analysis_area
    return np.stack([strength.reshape(NR, NT), density.reshape(NR, NT)])

def coefficients(p):
    return np.fft.rfft(p, axis=-1) / NT * np.sqrt(AREA[:, None] * HERM[None, :])

def read_exact(pipe, size):
    pieces = []
    remaining = size
    while remaining:
        data = pipe.read(remaining)
        if not data:
            raise RuntimeError(f'Exact border router truncated output: {remaining} bytes missing')
        pieces.append(data)
        remaining -= len(data)
    return b''.join(pieces)

def start_router(a, ids, bounds, log):
    proc = subprocess.Popen([str(BUILD/'polar_border_truth.exe'), str(a.d['graph']),
                             str(a.d['cells']), '300', '10', 'time', str(CROP)], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=log)
    proc.stdin.write(struct.pack('<I', len(ids)))
    proc.stdin.write(a.d['origins'][ids].tobytes())
    proc.stdin.write(np.asarray(bounds, dtype='<i4').tobytes())
    proc.stdin.close()
    return proc

def crop(a, i):
    grid, lo, hi, wp = a.query(int(i))
    cl = wp + OFFSET
    ll, hh = np.maximum(lo, cl), np.minimum(hi, cl+CROP)
    values = np.full((CROP, CROP), np.inf)
    observed = np.zeros((CROP, CROP), bool)
    if np.all(hh > ll):
        dst = (slice(ll[1]-cl[1], hh[1]-cl[1]), slice(ll[0]-cl[0], hh[0]-cl[0]))
        src = (slice(ll[1]-lo[1], hh[1]-lo[1]), slice(ll[0]-lo[0], hh[0]-lo[0]))
        values[dst] = grid[src]
        observed[dst] = True
    x, y = cl-a.lo
    roads = a.mask[y:y+CROP, x:x+CROP]
    assert roads.shape == values.shape
    return values, roads, observed
