# Walkability Research

Walkability Research turns pedestrian travel-time fields into polar features and compares the resulting spatial embeddings. Its registered study areas are London and Shanghai S20. The Inner ULEZ Atlas links a geographic map, cached and exact routing queries, polar and Fourier views, and saved 3D embeddings.

## Setup

Install the package in a Python 3.11 or later environment.

    python -m pip install -e ".[pipeline,cpu]"

The optional GPU profile uses the GPU extras and a compatible CUDA runtime. The existing native build targets Windows MSVC. Numerical terrain GeoTIFF export uses QGIS Python with GDAL. The Atlas loads MapLibre 5.6.0 from its CDN.

The source tree expects the registered road, cache and fit products at the paths in the dataset and Atlas registries. Put compatible inputs at those paths before running the corresponding numerical stages. Use a fresh output directory for each set of parameters and source versions.

## Commands

    python -m walkability --help
    python -m walkability plan --stages graph,cache,coverage,features,fit,maps
    python -m walkability doctor --config config/shanghai-outer-ring.json
    python -m walkability serve --port 8780

The Atlas listens on 127.0.0.1. A saved layout retains its fit population and palette. New fits can be exported as PNG and georeferenced TIFF through the maps stage.

## Method

The default feature uses a 1,200 m radius, 24 rings and 72 angular sectors. The two channels measure walking affinity and road area fraction. Angular Fourier magnitudes, area weighting and Hermitian weights produce 1,776 values per origin. The fit stages include PCA and configured manifold methods, with CPU and GPU backends and explicit sampling and quality checks.

The Shanghai workflow also supports a numerical terrain branch. GeoTIFF export records height, normals and valid cells. These fields represent relative walking accessibility.

See [incremental cache updates](docs/incremental-cache.md) and the numerical validation records in the docs directory.
