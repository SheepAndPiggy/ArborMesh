"""Closed finite-span NACA 0012 wing, unit chord, span 0.8, pitch about z."""
import argparse
from math import cos, sin, sqrt, tau
from pathlib import Path


def generate(folder, steps=64):
    folder.mkdir(parents=True, exist_ok=True)
    n, spans = 128, 16
    section = []
    for i in range(n):
        x = (1+cos(tau*i/n))/2
        y = .6*(.2969*sqrt(x) - .126*x - .3516*x**2 + .2843*x**3 - .1036*x**4)
        section.append((x, 0 if i in (0, n//2) else y if i < n//2 else -y))
    vertices = [(x, y, .8*(j/spans-.5)) for j in range(spans+1) for x, y in section]
    triangles = []
    for j in range(spans):
        for i in range(n):
            a, b = j*n+i, j*n+(i+1)%n
            triangles.extend(((a, b, b+n), (a, b+n, a+n)))
    for end in (0, spans):
        center = len(vertices)
        vertices.append((.25, 0, vertices[end*n][2]))
        for i in range(n):
            a, b = end*n+i, end*n+(i+1)%n
            triangles.append((center, a, b) if end else (center, b, a))
    m = len(triangles)
    with (folder/'wing.vtu').open('w') as f:
        print('<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">', file=f)
        print(f'<UnstructuredGrid><Piece NumberOfPoints="{len(vertices)}" NumberOfCells="{m}">', file=f)
        print('<Points><DataArray type="Float64" NumberOfComponents="3" format="ascii">', file=f)
        for p in vertices:
            print(*p, file=f)
        print('</DataArray></Points><Cells>', file=f)
        for name, values in [('connectivity', (v for t in triangles for v in t)),
                             ('offsets', range(3, 3*m+1, 3)), ('types', [5]*m)]:
            kind = 'UInt8' if name == 'types' else 'Int32'
            print(f'<DataArray Name="{name}" type="{kind}" format="ascii">', file=f)
            print(*values, file=f)
            print('</DataArray>', file=f)
        print('</Cells></Piece></UnstructuredGrid></VTKFile>', file=f)
    with (folder/'poses.txt').open('w') as f:
        for i in range(steps+1):
            angle = 0 if (2*i) % steps == 0 else 10*sin(tau*i/steps)
            print(i/steps, angle, 0, 0, 0, file=f)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    parser.add_argument('--steps', type=int, default=64)
    args = parser.parse_args()
    if args.steps < 4:
        parser.error('at least four steps required')
    generate(args.folder, args.steps)
