"""Preflight is host-only and preserves the original input."""
from pathlib import Path
from xml.etree import ElementTree as ET
import os
import subprocess
import sys
import tempfile


def run(app,source,require=False,ok=True,resolve=False):
    before=source.read_bytes()
    env=dict(os.environ, CUDA_VISIBLE_DEVICES='-1')
    args=[app,'--check-surface',source]
    if require:
        args.append('--require-closed')
    if resolve:
        args.append('--resolve-quad-diagonals')
    r=subprocess.run(args,env=env,capture_output=True,text=True)
    assert (r.returncode==0)==ok,(args,r.stderr)
    assert before==source.read_bytes() and 'CUDA context' not in r.stdout
    return r.stdout


with tempfile.TemporaryDirectory() as tmp:
    app,wall=sys.argv[1],Path(sys.argv[2])
    summary=run(app,wall,True)
    assert 'surface=closed' in summary and 'positive_shells=1' in summary and 'triangles=12' in summary
    assert run(app,wall,True,resolve=True)==summary
    seam=wall.with_name('quad_seam.vtu')
    bad=run(app,seam,True,ok=False)
    assert 'original_nonmanifold_edges=0 diagonal_conflicts=1 rotated_quads=0' in bad
    assert 'duplicate_faces=1' in bad
    good=run(app,seam,True,resolve=True)
    assert 'original_nonmanifold_edges=0 diagonal_conflicts=1 rotated_quads=1' in good
    assert 'surface=closed' in good and 'positive_shells=1' in good and 'duplicate_faces=0' in good
    source=Path(tmp)/'flipped.vtu'
    data=ET.parse(wall)
    array=data.find('.//DataArray[@Name="connectivity"]')
    ids=array.text.split()
    ids[:4]=ids[:4][::-1]
    array.text=' '.join(ids)
    data.write(source)
    summary=run(app,source,ok=False)
    assert 'winding_conflicts=4' in summary and 'first_defect input_face_id=0' in summary
    stl=Path(tmp)/'sheet.stl'
    stl.write_text('''solid sheet
facet normal 0 0 1
outer loop
vertex 0 0 0
vertex 1 0 0
vertex 0 1 0
endloop
endfacet
endsolid sheet
''')
    assert 'surface=open' in run(app,stl)
    assert 'boundary_edges=3' in run(app,stl,True,False)
