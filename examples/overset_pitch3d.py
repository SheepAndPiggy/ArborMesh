"""Manufactured linear HEX8 block with explicit wall and Top for a finite wing."""
import argparse
from math import sin, sqrt, tau
from pathlib import Path


def write(path, points, cells, kind):
    ids = sorted({i for cell in cells for i in cell})
    local = {j: i for i, j in enumerate(ids)}
    width = len(cells[0])
    with path.open('w') as f:
        print('<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">', file=f)
        print(f'<UnstructuredGrid><Piece NumberOfPoints="{len(ids)}" NumberOfCells="{len(cells)}">', file=f)
        print('<Points><DataArray type="Float64" NumberOfComponents="3" format="ascii">', file=f)
        for i in ids:
            print(*points[i], file=f)
        print('</DataArray></Points><Cells>', file=f)
        for name, values in [('connectivity', (local[i] for c in cells for i in c)),
                             ('offsets', (width*(i+1) for i in range(len(cells)))),
                             ('types', [kind]*len(cells))]:
            dtype = 'UInt8' if name == 'types' else 'Int32'
            print(f'<DataArray Name="{name}" type="{dtype}" format="ascii">', file=f)
            print(*values, file=f)
            print('</DataArray>', file=f)
        print('</Cells></Piece></UnstructuredGrid></VTKFile>', file=f)


def generate(folder, steps):
    folder.mkdir(parents=True, exist_ok=True)
    # Truncate the NACA 0012 section at both ends to give the end faces
    # positive area. The wing and the exposed outer surface are both closed.
    nx, ny, nz = 40, 4, 16
    pad = 3
    points, wall, top, volume = [], [], [], []
    x0, x1 = .004, .98
    for k in range(-pad, nz+pad+1):
        for j in range(-pad, ny+pad+1):
            for i in range(-pad, nx+pad+1):
                x = x0 + (x1-x0)*max(0,min(i/nx,1))
                h = .6*(.2969*sqrt(x)-.126*x-.3516*x*x+.2843*x**3-.1036*x**4)
                xx = x + .04*(min(i,0)+max(0,i-nx))
                v = 2*j/ny-1
                y = v*h if abs(v) <= 1 else (-1 if v < 0 else 1)*(h+(.19-h)*(abs(v)-1)*ny/(2*pad))
                points.append((xx,y,.8*(k/nz-.5)))

    sx, sy = nx+2*pad+1, ny+2*pad+1
    faces = ((0,4,7,3),(1,2,6,5),(0,1,5,4),(3,7,6,2),(0,3,2,1),(4,5,6,7))
    for k in range(-pad, nz+pad):
        for j in range(-pad, ny+pad):
            for i in range(-pad, nx+pad):
                lower = i+pad+sx*(j+pad+sy*(k+pad))
                cell = tuple(lower+dx+sx*(dy+sy*dz) for dz in (0,1)
                             for dx, dy in ((0,0),(1,0),(1,1),(0,1)))
                inside = 0 <= i < nx and 0 <= j < ny and 0 <= k < nz
                if not inside:
                    volume.append(cell)
                border = 0 if inside else -pad
                for distance, face in zip((i,nx-1-i,j,ny-1-j,k,nz-1-k),faces):
                    if distance == border:
                        (wall if inside else top).append(tuple(cell[d] for d in face))
    write(folder/'wall.vtu',points,wall,9)
    write(folder/'top.vtu',points,top,9)
    write(folder/'volume.vtu',points,volume,12)
    with (folder/'poses.txt').open('w') as f:
        for i in range(steps+1):
            angle = 0 if 2*i % steps == 0 else 10*sin(tau*i/steps)
            print(i/steps, angle, 0, 0, 0, file=f)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    parser.add_argument('--steps', type=int, default=64)
    args = parser.parse_args()
    if args.steps < 4:
        parser.error('at least four steps required')
    generate(args.folder, args.steps)
