"""Shared fit options and internal stage dispatch; invoked by the unified CLI."""
from pathlib import Path
from .common import install_signals,writer_lock,own_run

DEFAULTS=dict(backend='gpu',knn_backend='auto',pca_dimensions=512,pca_batch=4096,checkpoint_rows=16384,
    query_batch=512,reference_batch=65536,faiss_scratch_mib=512,distance_tolerance=1e-5,
    perplexity=50,tsne_iterations=750,neighbors=30,phate_neighbors_max=90,phate_decay=40,phate_threshold=1e-4,
    landmarks=2000,phate_t='auto',diffusion_modes=12,eigen_tolerance=1e-7,eigen_maxiter=10000,
    seed=42,pacmap_iterations=[100,100,250],pair_batch=256,gradient_pair_batch=262144,
    optimizer_checkpoint_iterations=10,clusters=16,kmeans_iterations=50,kmeans_batch=16384,
    quality_queries=1000,quality_pairs=100000,silhouette_sample=2000,plot_points=10000,
    threads=16,cpu_working_memory_mib=128,telemetry_seconds=3,min_available_ram_gib=24,min_disk_free_gib=20,
    normalization='row-l2',whiten=False,localmap_pca_dimensions=128,localmap_threshold=10.,localmap_coefficient=5.,
    localmap_resample_every=10,localmap_resample_start=200,localmap_attempts=100,learning_rate=1.,
    mid_neighbor_ratio=.5,far_pair_ratio=2.,diffusion_times=[1,8,64],tsne_angle=.5,tsne_learning_rate='auto',
    phate_layouts=[['phate-sgd3',3,'sgd'],['phate3',3,'smacof'],['phate2',2,'smacof']],
    hnsw_m=32,hnsw_construction=200,hnsw_search=256,hnsw_build_threads=1,hnsw_min_recall=.95)

def stage(name, data, out, config):
    from threadpoolctl import threadpool_limits
    from .preprocess import pca,neighbors
    from .pacmap import pacmap,kmeans
    from .manifolds import tsne,phate,diffusion
    from .analysis import evaluate,render
    dispatch=dict(pca=pca,neighbors=neighbors,pacmap=pacmap,kmeans=kmeans,tsne=tsne,phate=phate,diffusion=diffusion,evaluate=evaluate,render=render)
    install_signals()
    with writer_lock(Path(out)/'writer.lock'),threadpool_limits(limits=config['threads']):
        own_run(data,out,config);dispatch[name](data,out,config)
