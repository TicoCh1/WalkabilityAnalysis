"""Atomic files, dataset ownership, signals and bounded-memory helpers."""
import contextlib
import gc
import json
import os
from pathlib import Path
import signal
import time
import numpy as np

STOP = False
NATIVE_INTERRUPT = False


class Paused(RuntimeError):
    pass


def install_signals():
    def request_stop(signum, frame):
        global STOP
        STOP = True
        if NATIVE_INTERRUPT:
            raise Paused('Native solver interrupted;prior committed stages remain resumable.')
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)


def atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.pending')
    with tmp.open('w', encoding='utf-8') as f:
        json.dump(value, f, indent=2); f.flush(); os.fsync(f.fileno())
    tmp.replace(path)


def atomic_npz(path, **values):
    path = Path(path); tmp = path.with_suffix(path.suffix + '.pending')
    with tmp.open('wb') as f:
        np.savez(f, **values); f.flush(); os.fsync(f.fileno())
    tmp.replace(path)


def atomic_npy(path, value):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.pending')
    with tmp.open('wb') as f:
        np.save(f,value);f.flush();os.fsync(f.fileno())
    tmp.replace(path)


def atomic_sparse(path, matrix):
    from scipy import sparse
    path=Path(path);tmp=path.with_suffix('.pending.npz')
    sparse.save_npz(tmp,matrix)
    with tmp.open('r+b') as f:os.fsync(f.fileno())
    tmp.replace(path)


def atomic_pickle(path, value):
    import pickle
    path=Path(path);tmp=path.with_suffix('.pkl.pending')
    with tmp.open('wb') as f:
        pickle.dump(value,f,protocol=5);f.flush();os.fsync(f.fileno())
    tmp.replace(path)


@contextlib.contextmanager
def interruptible():
    global NATIVE_INTERRUPT
    previous=NATIVE_INTERRUPT;NATIVE_INTERRUPT=True
    try:yield
    finally:NATIVE_INTERRUPT=previous


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def read_or(path, default):
    return read_json(path) if Path(path).exists() else default


def event(out, stage, **fields):
    record = dict(stage=stage, utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **fields)
    atomic_json(Path(out) / 'progress.json', record)
    print(json.dumps(record), flush=True)


def safe_point():
    if STOP:
        raise Paused('Stopped at a committed checkpoint; rerun the same command to resume.')


@contextlib.contextmanager
def writer_lock(path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    f = path.open('a+b')
    if f.tell() == 0: f.write(b'0'); f.flush()
    f.seek(0)
    try:
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close(); raise RuntimeError(f'Another producer owns {path}.') from None
    try: yield
    finally:
        if os.name == 'nt':
            import msvcrt
            f.seek(0); msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        f.close()


def array_backend(name):
    if name == 'cpu': return np
    if name != 'gpu': raise ValueError(name)
    import cupy as cp
    if cp.cuda.runtime.getDeviceCount() < 1: raise RuntimeError('CUDA device required.')
    cp.cuda.Device(0).use()
    return cp


def host(a, xp):
    return np.asarray(a) if xp is np else xp.asnumpy(a)


def release(xp):
    gc.collect()
    if xp is not np:
        xp.cuda.Stream.null.synchronize()
        xp.get_default_memory_pool().free_all_blocks()
        xp.get_default_pinned_memory_pool().free_all_blocks()


def sync(xp):
    if xp is not np: xp.cuda.Stream.null.synchronize()


def durable_flush(array):
    array.flush()
    with open(array.filename, 'r+b') as f: os.fsync(f.fileno())


def mapped_array(path, shape, dtype='f4'):
    path = Path(path)
    if path.exists():
        a = np.load(path, mmap_mode='r+')
        if a.shape != tuple(shape) or a.dtype != np.dtype(dtype):
            raise RuntimeError(f'Incompatible checkpoint array: {path}')
        return a
    return np.lib.format.open_memmap(path, mode='w+', dtype=dtype, shape=shape)


def validate_dataset(folder):
    folder = Path(folder); info = read_json(folder / 'dataset.json')
    if info['status'] != 'complete': raise RuntimeError('Input dataset is not committed.')
    p = folder / info['features_file']; x = np.load(p, mmap_mode='r')
    assert x.shape == (info['points'], info['dimensions']) and x.dtype == np.dtype('f4')
    assert p.stat().st_size == info['feature_bytes']
    with np.load(folder / info['origins_file']) as origins:
        ids = origins['archive_indices']
        assert len(ids) == len(x) and len(np.unique(ids)) == len(ids)
        assert all(len(origins[key]) == len(x) for key in ['x','y','cols','rows'])
    return info


def own_run(data, out, config):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    dataset = validate_dataset(data)
    # Execution batch sizes and monitoring frequency may change during resume.
    keys = ['pca_dimensions','perplexity','tsne_iterations','neighbors','phate_neighbors_max',
            'landmarks','diffusion_modes','seed','pacmap_iterations','clusters','kmeans_iterations',
            'phate_decay','phate_threshold','phate_t','knn_backend','backend','pair_batch','normalization','whiten',
            'localmap_pca_dimensions','localmap_threshold','localmap_coefficient','localmap_resample_every',
            'localmap_resample_start','localmap_attempts','diffusion_times','tsne_angle','tsne_learning_rate','phate_layouts','learning_rate','mid_neighbor_ratio','far_pair_ratio',
            'hnsw_m','hnsw_construction','hnsw_search','hnsw_build_threads','hnsw_min_recall']
    owner = dict(format_version=1, dataset_id=dataset['dataset_id'], points=dataset['points'],
                 dimensions=dataset['dimensions'], feature_bytes=dataset['feature_bytes'],
                 algorithm={k:config[k] for k in keys})
    p = out / 'owner.json'
    if p.exists():
        if read_json(p) != owner: raise RuntimeError('Run/input configuration changed. Use a NEW output directory.')
    else: atomic_json(p, owner)
    atomic_json(out / 'execution-config.json', config)
    return dataset
