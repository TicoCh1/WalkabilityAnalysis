"""Numerical operations shared by CPU-reference and CuPy GPU tests."""
import numpy as np
from scipy import sparse
from .common import host


def normalize_l2(a, xp):
    a = xp.asarray(a, dtype=xp.float64)
    norms = xp.linalg.norm(a, axis=1)
    if bool(host(xp.any(~xp.isfinite(a)), xp)) or bool(host(xp.any(norms <= 1e-12), xp)):
        raise ValueError('Nonfinite or zero-L2 feature row.')
    return a / norms[:, None]


def tile_knn(database, queries, query_ids, k, xp, reference_batch=65536):
    """Exhaustive float32 L2 search, bounded reference tiles; self IDs excluded.

    Distinct duplicate rows remain valid zero-distance neighbors. No float16.
    A final sort orders selected neighbors by squared distance.
    """
    q = xp.asarray(queries, dtype=xp.float32)
    qid = xp.asarray(query_ids, dtype=xp.int64)
    best_d = xp.full((len(q), k), xp.inf, dtype=xp.float32)
    best_i = xp.full((len(q), k), -1, dtype=xp.int32)
    qnorm = xp.sum(q*q, axis=1)
    for start in range(0, len(database), reference_batch):
        b = xp.asarray(database[start:start+reference_batch], dtype=xp.float32)
        d = xp.maximum(qnorm[:, None] + xp.sum(b*b, axis=1)[None, :] - 2*(q @ b.T), 0)
        own = qid - start; hit = (own >= 0) & (own < len(b))
        d[xp.flatnonzero(hit), own[hit]] = xp.inf
        take = min(k, len(b))
        part = xp.argpartition(d, take-1, axis=1)[:, :take]
        local_d = xp.take_along_axis(d, part, axis=1)
        local_i = (part + start).astype(xp.int32)
        merged_d = xp.concatenate([best_d, local_d], axis=1)
        merged_i = xp.concatenate([best_i, local_i], axis=1)
        pick = xp.argpartition(merged_d, k-1, axis=1)[:, :k]
        best_d = xp.take_along_axis(merged_d, pick, axis=1)
        best_i = xp.take_along_axis(merged_i, pick, axis=1)
    order = xp.argsort(best_d, axis=1)
    return host(xp.take_along_axis(best_d, order, axis=1), xp), host(xp.take_along_axis(best_i, order, axis=1), xp)


def sparse_distances(indices, d2, k):
    """CSR Euclidean distances with explicit zero diagonal for sklearn TSNE."""
    n = len(indices); k = min(k, indices.shape[1])
    indptr = np.arange(0, (n+1)*(k+1), k+1, dtype='i8')
    cols = np.empty((n, k+1), 'i4'); vals = np.empty((n, k+1), 'f4')
    cols[:, 0] = np.arange(n); vals[:, 0] = 0
    cols[:, 1:] = indices[:, :k]; np.sqrt(d2[:, :k], out=vals[:, 1:])
    return sparse.csr_matrix((vals.ravel(), cols.ravel(), indptr), shape=(n,n))


def phate_kernel(indices, d2, knn=30, knn_max=90, decay=40, threshold=1e-4):
    """Native PHATE alpha-decay kernel, 30th nonself-neighbor bandwidth.

    Original native self-query uses knn+1 and knn_max+1; this cache excludes self.
    """
    n = len(indices); k = min(knn_max, indices.shape[1]); knn = min(knn,k)
    sigma = np.maximum(np.sqrt(np.asarray(d2[:,knn-1], dtype='f8')), np.finfo(float).eps)
    rows = []; cols = []; values = []
    for start in range(0,n,4096):
        distance = np.sqrt(np.asarray(d2[start:start+4096,:k],dtype='f8'))
        ratio = distance / sigma[start:start+len(distance),None]
        with np.errstate(divide='ignore'):
            exponent = np.exp(np.minimum(decay*np.log(ratio), np.log(80.0)))
        weight = np.exp(-exponent).astype('f4'); good = weight >= threshold
        rr,cc = np.nonzero(good)
        rows.append((rr+start).astype('i4')); cols.append(indices[start:start+len(distance),:k][rr,cc]); values.append(weight[rr,cc])
    kernel = sparse.csr_matrix((np.concatenate(values),(np.concatenate(rows),np.concatenate(cols))),shape=(n,n))
    kernel = (kernel+kernel.T)*.5; kernel.setdiag(1); kernel.eliminate_zeros()
    return kernel


def diffusion_operator(kernel):
    """Density normalization alpha1; symmetric matrix and stationary subspace."""
    q = np.asarray(kernel.sum(axis=1)).ravel()
    normalized = sparse.diags(1/q) @ kernel @ sparse.diags(1/q)
    degree = np.asarray(normalized.sum(axis=1)).ravel()
    symmetric = sparse.diags(1/np.sqrt(degree)) @ normalized @ sparse.diags(1/np.sqrt(degree))
    return symmetric.tocsr(), degree


def pacmap_weights(iteration, phases=(100,100,250)):
    if iteration < phases[0]: return 2.0, 1000*(1-iteration/phases[0])+3*iteration/phases[0], 1.0
    if iteration < sum(phases[:2]): return 3.0, 3.0, 1.0
    return 1.0, 0.0, 1.0


def pacmap_gradient(y, pair_sets, weights, xp, batch=262144):
    if xp is np:
        from pacmap.pacmap import pacmap_grad
        g=pacmap_grad(y,*pair_sets,*map(np.float32,weights))
        return g[:-1],g[-1,0]
    """Official PaCMAP objective/gradient, all pairs contribute before Adam."""
    grad = xp.zeros_like(y); loss = xp.asarray(0.0, dtype=xp.float64)
    for kind,(pairs,weight) in enumerate(zip(pair_sets,weights)):
        if weight == 0: continue
        for start in range(0,len(pairs),batch):
            p = pairs[start:start+batch]; i,j = p[:,0],p[:,1]
            delta = y[i]-y[j]; distance = 1+xp.sum(delta*delta,axis=1)
            if kind == 0:
                scale = weight*20/(10+distance)**2; loss += xp.sum(weight*distance/(10+distance),dtype=xp.float64)
            elif kind == 1:
                scale = weight*20000/(10000+distance)**2; loss += xp.sum(weight*distance/(10000+distance),dtype=xp.float64)
            else:
                scale = -weight*2/(1+distance)**2; loss += xp.sum(weight/(1+distance),dtype=xp.float64)
            g = delta*scale[:,None]
            xp.add.at(grad,i,g); xp.add.at(grad,j,-g)
    return grad, loss


def adam_step(y, grad, m, v, iteration, xp, learning_rate=1.0):
    # Native PaCMAP's compiled API receives float32 beta constants.
    b1=float(np.float32(.9));b2=float(np.float32(.999))
    m += (1-b1)*(grad-m); v += (1-b2)*(grad*grad-v)
    lr = learning_rate * np.sqrt(1-b2**(iteration+1))/(1-b1**(iteration+1))
    y -= lr*m/(xp.sqrt(v)+1e-7)
