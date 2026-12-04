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

## London Atlas on GitHub Pages

The browser edition reads a versioned London snapshot and reconstructs the 10 m walking fields in a Web Worker. Drag the pin to select a road origin. Enable dimensional analysis to compare four saved maps and rotate their shared 20,000-point sample. During a drag the polar view uses 4 rings and 12 sectors, with 7 Fourier modes. Release restores the border-corrected 24-ring, 72-sector view with 37 modes. Append `?signature=1` to open the charts on arrival. Exact road intervals and GeoJSON export require the local service.

With the registered London inputs available, run the following commands from the research environment. The comparison also requires Node.js 22 or later.

    python tools/export_atlas.py outputs/public-london-v1
    python tests/check_public_atlas.py outputs/public-london-v1

Serve the resulting directory over HTTPS with cross-origin reads enabled for the Pages origin. Return the gzip packets as binary objects without an HTTP content encoding. The browser decompresses them. Use a new URL prefix for each replacement snapshot.

The browser also requires the matching quadrature.gz and borders.gz packets and the separately hosted atlas-ui-v1 interface assets and credits. Serve scripts and styles with their correct media types.

Set the repository Actions variable `ATLAS_DATA_URL` to the snapshot directory URL. Select GitHub Actions as the Pages source and run London Atlas Pages on main. Only the browser files selected by `tools/build_pages.py` enter the Pages artifact. The same script accepts an empty destination path that does not yet exist and a data URL for local testing.

### Live walking previews

After the first saved field appears, the browser loads a 33.4 MB compressed network in the background. During a drag, it computes up to 15 minutes of directed travel, including crossing delays, and draws the 10 m grid over the stationary basemap. The network covers all selectable origins and the surrounding roads needed for those queries. A pause loads visible research panels. Releasing the pin restores the saved research field, which can differ from the live calculation. The saved preview remains available if the network download fails.

Generate the optional network with the same inputs and origin order as the snapshot. Serve it alongside the other gzip packets.

    python tools/export_drag_network.py outputs/public-london-v1/london-drag-v1.gz
    python tests/check_drag_network.py outputs/public-london-v1/london-drag-v1.gz
