"""Build the C++ production kernels with the installed Windows toolchain."""
from pathlib import Path
import json
import subprocess
from ..runtime import ROOT, BUILD

TOOLCHAIN=Path('C:/Program Files/Microsoft Visual Studio/18/Community/VC/Auxiliary/Build/vcvars64.bat')

def build(name, force=False):
    sources={
        'context_rans': ('native/context_rans.cpp', True),
        'directional_coverage': ('native/directional_coverage.cpp', False),
        'polar_border_truth': ('native/polar_border_truth.cpp', False),
        'context_fields': ('native/context_fields.cpp', False),
        'route': ('native/route.cpp', True),
    }
    source, shared=sources[name]
    suffix='.dll' if shared else '.exe'
    binary=BUILD/(name+suffix)
    included={'context_fields':['native/directional_coverage.cpp','native/context_rans.cpp'],
              'polar_border_truth':['native/directional_coverage.cpp']}
    headers=[] if name=='context_rans' else ['native/routing_core.h']
    if name=='context_fields':headers.append('native/context_field_pack.h')
    paths=[ROOT/source, *[ROOT/p for p in included.get(name,[])+headers]]
    record={str(p.relative_to(ROOT)):dict(bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns) for p in paths}
    stamp=BUILD/(name+'.build.json')
    if not force and binary.exists() and stamp.exists() and json.loads(stamp.read_text())==record:
        return binary
    if not TOOLCHAIN.is_file(): raise RuntimeError('MSVC x64 toolchain is unavailable: '+str(TOOLCHAIN))
    BUILD.mkdir(parents=True,exist_ok=True)
    script=BUILD/(name+'.cmd')
    script.write_text('@echo off\ncall "'+str(TOOLCHAIN)+'" >nul\nif errorlevel 1 exit /b %errorlevel%\n'
        'cl /nologo /O2 /EHsc /std:c++20 '+('/LD ' if shared else '')+'"'+str(ROOT/source)+'" '
        '/Fo"'+str(BUILD/(name+'.obj'))+'" /Fe"'+str(binary)+'"\n',encoding='utf-8')
    subprocess.run(['cmd','/c',str(script)],cwd=ROOT,check=True)
    stamp.write_text(json.dumps(record,indent=2),encoding='utf-8')
    return binary
