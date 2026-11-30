"""GDAL process bootstrap; QGIS's launcher resets PYTHONPATH on Windows."""
from pathlib import Path
import sys
import json

sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'src'))

if __name__=='__main__':
    if sys.argv[1]=='terrain':
        from walkability.engine.terrain import geotiff
        print(json.dumps(geotiff(sys.argv[2],sys.argv[3])))
    else:raise ValueError('Unknown GDAL operation')
