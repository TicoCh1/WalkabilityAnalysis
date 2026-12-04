"""Compare static browser previews against the local Atlas on registered London data."""
import argparse
import gzip
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from walkability.engine.atlas import AtlasData


def check(folder, count, detail=None):
    a = AtlasData()
    index = np.frombuffer(gzip.decompress((folder/'index.gz').read_bytes()),'<u4').reshape(-1,2)
    assert len(index)==len(a.ids) and np.array_equal(np.sort(index[:,0]),np.sort(a.ids))
    ids = np.random.default_rng(42).choice(index[:,0],count,replace=False).tolist()
    if detail:
        # Include an origin whose projection needs the missing border strip.
        ids.append(int(np.frombuffer(gzip.decompress((detail/'borders.gz').read_bytes()),'<u4',1)[0]))
    ids.append(a.select(-.1302,51.5166))
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp)
        subprocess.run(['node',str(Path(__file__).with_name('read_public_atlas.cjs')),
                        str(folder),tmp,json.dumps(ids),*([str(detail)] if detail else [])],check=True)
        for i in ids:
            ref = a.render_origin(i,binary=True)
            got = json.loads((dest/f'{i}.json').read_text())
            assert got['origin']==i and got['shape']==ref['shape']
            assert got['embeddings']==ref['embeddings']
            np.testing.assert_allclose(got['snapped'],ref['snapped'],rtol=0,atol=2e-6)
            np.testing.assert_allclose(got['mesh'],ref['mesh'],rtol=0,atol=2e-6)
            np.testing.assert_array_equal(np.fromfile(dest/f'{i}.bin','<f4'),np.frombuffer(ref['time_bytes'],'<f4'))
            for key in ('polar','spectrum','coverage','sector_coverage'):
                np.testing.assert_allclose(got['preview_projection'][key],ref['preview_projection'][key],atol=1e-12)
            if detail:
                full = a.projection(i)
                for key in ('rings','sectors','modes','exact_border_road_cells'):
                    assert got['detail'][key] == full[key]
                for key in ('polar','spectrum'):
                    np.testing.assert_allclose(got['detail'][key],full[key],rtol=0,atol=1e-12)
    print(f'Validated {len(ids)} previews against the local archive.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--count',type=int,default=32)
    p.add_argument('--detail',type=Path,help='Directory containing quadrature.gz and borders.gz')
    args=p.parse_args()
    check(args.folder,args.count,args.detail)
