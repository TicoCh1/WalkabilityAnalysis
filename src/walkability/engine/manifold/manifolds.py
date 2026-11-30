"""Shared-neighbor TSNE3, native landmark PHATE and CPU/GPU sparse Diffusion."""
from pathlib import Path
import time
import warnings
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from .common import atomic_json, atomic_npz, atomic_npy, atomic_sparse, atomic_pickle, array_backend, event, host, read_or, release, safe_point, sync, interruptible
from .core import phate_kernel, sparse_distances, diffusion_operator


def read_arrays(out, config):
    out=Path(out)
    return (np.load(out/f'pca{config["pca_dimensions"]}.npy',mmap_mode='r'),
            np.load(out/'neighbor-indices.npy',mmap_mode='r'),np.load(out/'neighbor-d2.npy',mmap_mode='r'))


def tsne(data, out, config):
    from sklearn.manifold import TSNE
    from sklearn import set_config
    out=Path(out)
    if read_or(out/'tsne.json',{}).get('status')=='complete':return
    started=time.perf_counter(); z,idx,d2=read_arrays(out,config)
    k=min(len(z)-1,int(3*config['perplexity']+1))
    distance=sparse_distances(idx,d2,k)
    init=np.asarray(z[:,:3],dtype='f4').copy()
    init*=1e-4/max(float(init[:,0].std()),1e-12)
    set_config(working_memory=config['cpu_working_memory_mib'])
    event(out,'tsne-cpu-barnes-hut',points=len(z),iterations=config['tsne_iterations'])
    model=TSNE(n_components=3,metric='precomputed',method='barnes_hut',angle=config['tsne_angle'],
               perplexity=config['perplexity'],max_iter=config['tsne_iterations'],init=init,
               random_state=config['seed'],learning_rate=config['tsne_learning_rate'],n_jobs=config['threads'],verbose=2)
    # sklearn has no optimizer checkpoint API. Prior PCA/kNN remain after interrupt.
    with interruptible():y=model.fit_transform(distance)
    assert np.isfinite(y).all(); atomic_npy(out/'tsne3.npy',y.astype('f4'))
    atomic_json(out/'tsne.json',dict(status='complete',points=len(z),seconds=time.perf_counter()-started,
        iterations=int(model.n_iter_)+1,kl=float(model.kl_divergence_),backend=f'{read_or(out/"neighbors.json",{}).get("backend")} neighbors;CPU sklearn Barnes-Hut3D.',
        checkpoint='Shared PCA and neighbors persist; interrupted optimizer must restart if not allowed to finish.',
        input_distance='Euclidean sqrt(cache d2), squared ONCE by sklearn internally; explicit zero diagonal.'))
    safe_point()


def phate(data, out, config):
    import phate as library
    import pickle
    out=Path(out)
    if read_or(out/'phate.json',{}).get('status')=='complete':return
    started=time.perf_counter(); z,idx,d2=read_arrays(out,config)
    kernel_path=out/'phate-kernel.npz'
    if not kernel_path.exists():
        kernel=phate_kernel(idx,d2,config['neighbors'],config['phate_neighbors_max'],config['phate_decay'],config['phate_threshold'])
        atomic_sparse(kernel_path,kernel)
    else:kernel=sparse.load_npz(kernel_path)
    components,_=connected_components(kernel,directed=False)
    event(out,'phate-landmark-model',points=len(z),components=components,landmarks=config['landmarks'])
    model_path=out/'phate-model.pkl'
    if model_path.exists():
        # Only load this run's locally produced checkpoint, never arbitrary external pickle.
        with model_path.open('rb') as f:model=pickle.load(f)
    else:
        model=library.PHATE(n_components=3,knn_dist='precomputed_affinity',n_pca=None,
             n_landmark=min(config['landmarks'],len(z)),knn=config['neighbors'],knn_max=config['phate_neighbors_max'],
             t=config['phate_t'],mds_solver='sgd',n_jobs=config['threads'],random_state=config['seed'],verbose=1)
        with interruptible():model.fit(kernel)
        atomic_pickle(model_path,model)
        safe_point()
    results={}; saved_warnings=[]
    for name,dimension,solver in config['phate_layouts']:
        path=out/(name+'.npy')
        if path.exists():continue
        step=time.perf_counter();model.set_params(n_components=dimension,mds_solver=solver)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            with interruptible():y=model.transform()
        assert y.shape==(len(z),dimension) and np.isfinite(y).all()
        atomic_npy(path,y.astype('f4'));results[name]=dict(seconds=time.perf_counter()-step)
        saved_warnings.extend(str(w.message) for w in caught)
        atomic_pickle(model_path,model)
        safe_point()
    atomic_json(out/'phate.json',dict(status='complete',points=len(z),seconds=time.perf_counter()-started,
        backend=f'{read_or(out/"neighbors.json",{}).get("backend")} neighbor cache;CPU alpha-decay sparse affinity and official PHATE landmark/MDS.',
        graph_components=int(components),kernel_nnz=int(kernel.nnz),landmarks=min(config['landmarks'],len(z)),
        optimal_t=int(model.optimal_t),layouts=results,warnings=saved_warnings,
        checkpoint='Kernel and fitted native model persist;interrupted in-progress native solve restarts.'))


def diffusion(data, out, config):
    out=Path(out);xp=array_backend(config['backend'])
    if read_or(out/'diffusion.json',{}).get('status')=='complete':return
    started=time.perf_counter();z,idx,d2=read_arrays(out,config)
    kernel_path=out/'diffusion-kernel.npz'
    if not kernel_path.exists():
        n=len(z);k=min(config['neighbors'],idx.shape[1]);sigma=np.maximum(np.sqrt(d2[:,k-1]).astype('f8'),1e-10)
        # At most2*n*k symmetric sparse edges, never a dense n-by-n array.
        values=np.empty((n,k),'f8')
        for begin in range(0,n,4096):
            ii=idx[begin:begin+4096,:k]
            values[begin:begin+len(ii)]=np.exp(-d2[begin:begin+len(ii),:k]/(sigma[begin:begin+len(ii),None]*sigma[ii]))
        indptr=np.arange(0,(n+1)*k,k,dtype='i8')
        kernel=sparse.csr_matrix((values.ravel(),np.asarray(idx[:,:k]).ravel(),indptr),shape=(n,n))
        kernel=(kernel+kernel.T)*.5;kernel.setdiag(1);kernel.eliminate_zeros()
        atomic_sparse(kernel_path,kernel)
    else:kernel=sparse.load_npz(kernel_path)
    count,labels=connected_components(kernel,directed=False)
    symmetric,degree=diffusion_operator(kernel)
    root_degree=np.sqrt(degree);masses=np.bincount(labels,weights=degree)
    modes=min(config['diffusion_modes'],len(z)-count-1)
    if modes<3:raise RuntimeError('Too few nonconstant diffusion modes.')
    event(out,'diffusion-spectrum',points=len(z),graph_components=int(count),modes=modes)
    if xp is np:
        from scipy.sparse.linalg import LinearOperator,eigsh
        operator_matrix=symmetric
    else:
        from cupyx.scipy.sparse import csr_matrix
        from cupyx.scipy.sparse.linalg import LinearOperator,eigsh
        operator_matrix=csr_matrix(symmetric)
    rd=xp.asarray(root_degree);lab=xp.asarray(labels);mass=xp.asarray(masses)
    def matvec(v):
        v=xp.asarray(v).reshape(-1)
        mean=xp.bincount(lab,weights=rd*v,minlength=count)/mass
        return operator_matrix@v-rd*mean[lab]
    operator=LinearOperator(symmetric.shape,matvec=matvec,dtype='f8')
    xp.random.seed(config['seed'])
    with interruptible():values,vectors=eigsh(operator,k=modes,which='LA',tol=config['eigen_tolerance'],maxiter=config['eigen_maxiter'])
    order=xp.argsort(values)[::-1];values=values[order];vectors=vectors[:,order]
    residual=float(host(xp.max(xp.linalg.norm(operator_matrix@vectors-vectors*values,axis=0)),xp))
    if residual>1e-5:raise RuntimeError(f'Diffusion spectrum failed residual gate: {residual}')
    coordinates=vectors/rd[:,None]
    for j in range(modes):
        pivot=xp.argmax(xp.abs(coordinates[:,j]));coordinates[:,j]*=xp.where(coordinates[pivot,j]>=0,1,-1)
    psi=host(coordinates,xp);lam=host(values,xp)
    atomic_npz(out/'diffusion-model.npz',psi=psi,eigenvalues=lam,degree=degree,components=labels)
    for t in config['diffusion_times']:
        atomic_npy(out/f'diffusion-t{t}-3.npy',(psi[:,:3]*lam[:3]**t).astype('f4'))
        atomic_npy(out/f'diffusion-t{t}-2.npy',(psi[:,:2]*lam[:2]**t).astype('f4'))
    atomic_json(out/'diffusion.json',dict(status='complete',points=len(z),seconds=time.perf_counter()-started,
        backend=config['backend'],graph_components=int(count),modes=modes,eigenvalues=lam.tolist(),eigen_residual=residual,
        spectrum='All component-stationary modes projected out;first nonconstant eigenfunctions,alpha1 density normalization.',
        checkpoint='Sparse kernel persists;native eigensolver has no internal checkpoint and restarts if forcibly interrupted.'))
    sync(xp);safe_point()
