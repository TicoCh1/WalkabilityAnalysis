"""Assemble only the public browser files for the project Pages subpath."""
import argparse
import html
import shutil
from pathlib import Path
from urllib.parse import urlsplit

WEB = Path(__file__).resolve().parents[1] / 'web'
FILES = ('app.js', 'controls.js', 'map-scene.js', 'raster.js', 'style.css',
         'semantic-layout.css', 'analysis-worker.js', 'archive-worker.js', 'drag-network.js')


def build(out, base):
    url = urlsplit(base)
    if not url.hostname or url.username or url.password or url.query or url.fragment:
        raise ValueError('Supply a public data directory URL without credentials or query parameters')
    if url.scheme != 'https' and not (url.scheme == 'http' and url.hostname == '127.0.0.1'):
        raise ValueError('Use HTTPS for remote data')
    out.mkdir(parents=True, exist_ok=False)
    (out/'shared').mkdir()
    shutil.copyfile(WEB/'shared/magma.js', out/'shared/magma.js')
    for name in FILES:
        shutil.copyfile(WEB/'inner-ulez'/name, out/name)
    page = (WEB/'inner-ulez/index.html').read_text(encoding='utf-8')
    meta = '<meta name="atlas-data" content="'+html.escape(base.rstrip('/')+'/')+'">'
    (out/'index.html').write_text(page.replace('</head>',meta+'</head>'),encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('data_url')
    args = parser.parse_args()
    build(args.output,args.data_url)
