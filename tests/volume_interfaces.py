"""External HEX8 fans with separate point numbering and rotated local axes."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

app, near = sys.argv[1:]
env = dict(os.environ, CUDA_VISIBLE_DEVICES='-1')


def inspect(path, valid=True):
    result = subprocess.run([app,'--check-volume',path,'--check-interfaces'],capture_output=True,
                            text=True,env=env)
    assert result.returncode==(0 if valid else 1), (result.stdout,result.stderr)
    return dict(token.split('=',1) for token in result.stdout.split() if '=' in token)


def cube(x,y,z,h,rotation=0):
    # Same bilinear warped interface on both sides.
    v = []
    for i in (0,1,3,2,4,5,7,6):
        a,b,c = x+h*(i&1),y+h*((i>>1)&1),z+h*(i>>2)
        v.append((a+.125*b*c,b,c))
    return [v[k+(j+rotation)%4] for k in (0,4) for j in range(4)]


def write(path,cells):
    points = ' '.join(str(x) for cell in cells for point in cell for x in point)
    offsets = [sum(map(len,cells[:i+1])) for i in range(len(cells))]
    indices = ' '.join(map(str,range(offsets[-1])))
    ends = ' '.join(map(str,offsets))
    types = ' '.join('12' if len(cell)==8 else '29' for cell in cells)
    path.write_text(f"""<VTKFile type="UnstructuredGrid"><UnstructuredGrid><Piece>
    <Points><DataArray type="Float64" NumberOfComponents="3">{points}</DataArray></Points>
    <Cells><DataArray type="Int32" Name="connectivity">{indices}</DataArray>
    <DataArray type="Int32" Name="offsets">{ends}</DataArray>
    <DataArray type="UInt8" Name="types">{types}</DataArray>
    </Cells></Piece></UnstructuredGrid></VTKFile>""")
    return path


data=inspect(Path(near))
assert data['conformal_pairs']=='48' and data['unpaired_faces']=='60'
with tempfile.TemporaryDirectory() as tmp:
    file=Path(tmp)/'mesh.vtu'
    big=cube(0,0,0,1)
    fine=[cube(1,.5*(q&1),.5*(q>>1),.5,q) for q in range(4)]
    q=inspect(write(file,[big,*fine]))
    assert q['hex8_fans']=='1' and q['conformal_pairs']=='4' and q['unpaired_faces']=='17',q
    # Shuffle the block order and leave the coarse side last.
    q=inspect(write(file,[fine[3],fine[1],fine[2],fine[0],big]))
    assert q['hex8_fans']=='1'
    for skip in range(4):
        q=inspect(write(file,[big,*fine[:skip],*fine[skip+1:]]),False)
        assert q['invalid_interfaces']=='1' and q['first_interface_cell']=='0',q
    # The four children still fit each other, but their common point has
    # left the bilinear parent. None of the four is an exact subface now.
    shifted=[[(x+.01 if (x,y,z)==(1.03125,.5,.5) else x,y,z)
              for x,y,z in cell] for cell in fine]
    assert inspect(write(file,[big,*shifted]),False)['invalid_interfaces']=='1'
    for cells in ([big,big],[big,big,big],[big,*fine,fine[0]]):
        q=inspect(write(file,cells),False)
        assert int(q['invalid_interfaces'])>0
    # The corner set matches but a quadratic neighbor bends away from a linear face.
    def point(a,b,c):
        return (a+.125*b*c,b,c)
    high=cube(1,0,0,1)
    high += [point(1+x,y,z) for x,y,z in [
        (.5,0,0),(1,.5,0),(.5,1,0),(0,.5,0),(.5,0,1),(1,.5,1),(.5,1,1),(0,.5,1),
        (0,0,.5),(1,0,.5),(1,1,.5),(0,1,.5),(0,.5,.5),(1,.5,.5),
        (.5,0,.5),(.5,1,.5),(.5,.5,0),(.5,.5,1),(.5,.5,.5)]]
    assert inspect(write(file,[big,high]))['conformal_pairs']=='1'
    high[20]=(high[20][0]+.01,.5,.5)
    assert inspect(write(file,[big,high]),False)['invalid_interfaces']=='1'
