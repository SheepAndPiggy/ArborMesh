"""CPU preflight with analytic Jacobian and signed-volume references."""
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

app, near = sys.argv[1:]
env = dict(os.environ, CUDA_VISIBLE_DEVICES='-1')


def inspect(path, ok=True, *extra):
    before = path.read_bytes()
    p = subprocess.run([app, '--check-volume', path, *extra], capture_output=True, text=True, env=env)
    assert p.returncode == (0 if ok else 1), (p.stdout, p.stderr)
    assert path.read_bytes() == before
    return dict(field.split('=',1) for field in p.stdout.split() if '=' in field)


def write(path, grid, kind):
    xyz = ' '.join(str(coord) for point in grid for coord in point)
    nodes = ' '.join(map(str,range(len(grid))))
    path.write_text(f"""<VTKFile type="UnstructuredGrid"><UnstructuredGrid><Piece>
    <Points><DataArray type="Float64" NumberOfComponents="3">{xyz}</DataArray></Points>
    <Cells><DataArray type="Int32" Name="connectivity">{nodes}</DataArray>
    <DataArray type="Int32" Name="offsets">{len(grid)}</DataArray>
    <DataArray type="UInt8" Name="types">{kind}</DataArray></Cells>
    </Piece></UnstructuredGrid></VTKFile>""")
    return path


def close(actual, expected):
    assert math.isclose(float(actual),expected,rel_tol=1e-11,abs_tol=1e-16),(actual,expected)


assert inspect(Path(near))['cells']=='26'
with tempfile.TemporaryDirectory() as tmp:
    file = Path(tmp)/'cell.vtu'
    tet = [(0,0,0),(1,0,0),(0,1,0),(0,0,1)]
    h = [(0,0,0),(1,0,0),(1,1,0),(0,1,0),(0,0,1),(1,0,1),(1,1,1),(0,1,1)]
    def mid(points,i,j):
        return tuple((x+y)/2 for x,y in zip(points[i],points[j]))
    tet10 = tet+[mid(tet,i,j) for i,j in [(0,1),(1,2),(2,0),(0,3),(1,3),(2,3)]]
    h27 = h+[mid(h,i,j) for i,j in [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),
                                     (0,4),(1,5),(2,6),(3,7)]]
    h27 += [(0,.5,.5),(1,.5,.5),(.5,0,.5),(.5,1,.5),(.5,.5,0),(.5,.5,1),(.5,.5,.5)]
    for kind,points in [(10,tet),(12,h),(24,tet10),(29,h27)]:
        vol = 1/6 if kind in (10,24) else 1
        good = inspect(write(file,points,kind))
        close(good['signed_volume'],vol)
        close(good['min_scaled_jacobian'],1)
        assert int(good['sampled_high_order'])==(kind in (24,29))
        bad = inspect(write(file,[(-x,y,z) for x,y,z in points],kind),False)
        close(bad['signed_volume'],-vol)
        assert bad['negative_volume']==bad['flipped']=='1' and bad['first_bad']=='0'
        flat = inspect(write(file,[(x,y,0.) for x,y,z in points],kind),False)
        assert flat['degenerate']=='1'
    # det J = (x-a)(x-b). All corners, edge midpoints, face centers and
    # the center have positive determinants. Only the interior strip folds.
    a,b=.175,.325
    inside = inspect(write(file,[(x,y*(x-a),z*(x-b)) for x,y,z in h],12),False)
    assert inside['folded']=='1' and float(inside['min_jacobian'])<0
    close(inside['signed_volume'],1/3-(a+b)/2+a*b)
    # A zero away from dyadic probes must never be silently certified.
    a=.232123
    singular=inspect(write(file,[(x,y*(x-a),z*(x-a)) for x,y,z in h],12),False)
    assert singular['unresolved']=='1'
    positive = [(x,y*(x-.25)-.12*z,z*(x-.25)+.12*y) for x,y,z in h]
    close(inspect(write(file,positive,12))['signed_volume'],1/3-.25+.25**2+.12**2)
    thin = [(1.e12+x,y,z*1.e-9) for x,y,z in h]
    q = inspect(write(file,thin,12))
    close(q['min_scaled_jacobian'],1)
    close(q['signed_volume'],1.e-9)
    close(q['max_stretch'],1.e9)
    shear = [(x+.99*y,.01*y,z) for x,y,z in h]
    inspect(write(file,shear,12))
    assert inspect(file,False,'--min-scaled-jacobian','0.1')['below_threshold']=='1'
    for kind,points in [(24,tet10),(29,h27)]:
        curved = [(x,y,z+.1*z*z) for x,y,z in points]
        close(inspect(write(file,curved,kind))['signed_volume'],1.1 if kind==29 else 1.05/6)
        curved = [(x,y,z*(z-.1)) for x,y,z in points]
        assert inspect(write(file,curved,kind),False)['folded']=='1'
