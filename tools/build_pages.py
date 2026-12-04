"""Assemble only the public browser files for the project Pages subpath."""
import argparse
import html
import shutil
from pathlib import Path
from urllib.parse import urlsplit

WEB = Path(__file__).resolve().parents[1] / 'web'
FILES = ('app.js', 'map-scene.js', 'raster.js', 'analysis-worker.js',
         'archive-worker.js', 'drag-network.js')


def browser_page(page, base):
    ui = base + 'atlas-ui-v1/'
    extra = (f'<link rel="stylesheet" href="{ui}ui.css">'
             f'<link rel="stylesheet" href="{ui}form-layout.css">'
             '<style>'
             '#atlas.pin-moving .glass-blur-layer{backdrop-filter:none!important;'
             '-webkit-backdrop-filter:none!important;background:rgba(12,12,12,.72)}'
             'body.theme-light #atlas.pin-moving .glass-blur-layer{background:rgba(250,250,250,.76)}'
             '</style>'
             f'<link rel="author" href="{ui}credits.txt">'
             f'<meta name="atlas-data" content="{base}">')
    # Keep the Python service template usable with its own local controls.
    changes = [
        ('href="./style.css"', f'href="{ui}style.css"'),
        ('href="./semantic-layout.css"', f'href="{ui}semantic-layout.css"'),
        ('src="./controls.js"', f'src="{ui}ui.js"'),
        ('./app.js?v=3', './app.js?v=5'),
        ('./raster.js?v=3', './raster.js?v=5'),
        ('</head>', extra + '</head>'),
        ('Release for roads and full detail', 'Release for full detail'),
        ('10 m cache preview', '10 m preview'),
        ('<label class="check"><input id="show-vectors"', '<div hidden><label class="check"><input id="show-vectors"'),
        ('Exact road vectors after release</label>', 'Exact road vectors after release</label></div>'),
        ('<button id="download"', '<div hidden><button id="download"'),
        ('Download road GeoJSON</button>', 'Download road GeoJSON</button></div>'),
        ('Pin routing follows the cached physical road and fraction. The exact horizon is 15 min. Feature and road context outside ULEZ is retained.',
         'Live routing covers 15 minutes. Release the pin for the full saved field and detailed analysis. '
         f'<a href="{ui}credits.txt">Interface credits</a>'),
    ]
    for old, new in changes:
        if page.count(old) != 1:
            raise ValueError(f'Unexpected Atlas template near {old}')
        page = page.replace(old, new)
    return page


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
    page = browser_page(page, html.escape(base.rstrip('/')+'/'))
    (out/'index.html').write_text(page, encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('data_url')
    args = parser.parse_args()
    build(args.output,args.data_url)
