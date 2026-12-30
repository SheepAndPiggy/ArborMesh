"""Create fixed-work motion inputs, or summarize runs of arbormesh_multi3d."""
import argparse
import csv
import math
from pathlib import Path
import sys
import xml.etree.ElementTree as ET


def subdivide(folder, template, n):
    """Subdivide the faces of the stationary 1m cube, sharing all edge vertices."""
    tree = ET.parse(template)
    piece = tree.find('.//Piece')
    fields = {a.get('Name'):a for a in piece.findall('./Cells/DataArray')}
    corners = list(map(int, fields['connectivity'].text.split()))
    vertices = {}
    quads = []
    for offset in range(0,24,4):
        a, b, _, c = corners[offset:offset+4]
        prev = []
        for j in range(n+1):
            line = []
            for i in range(n+1):
                key = tuple(((a>>d)&1)*(n-i-j) + ((b>>d)&1)*i + ((c>>d)&1)*j for d in range(3))
                line.append(vertices.setdefault(key, len(vertices)))
                if i and j:
                    quads.append(f'{prev[i-1]} {prev[i]} {line[i]} {line[i-1]}')
            prev = line
    if len(vertices)!=6*n*n+2 or len(quads)!=6*n*n:
        raise ValueError('invalid subdivided cube')
    piece.set('NumberOfPoints', str(len(vertices)))
    piece.set('NumberOfCells', str(len(quads)))
    piece.find('./Points/DataArray').text = '\n'.join(
        ' '.join(str(center + .3225*(2*k/n-1)) for center,k in zip((8,2,2),key))
        for key in vertices)
    fields['connectivity'].text = '\n'.join(quads)
    fields['offsets'].text = ' '.join(str(4*(i+1)) for i in range(len(quads)))
    fields['types'].text = '9 '*len(quads)
    tree.write(folder/f'far-{n}.vtu')


def inputs(folder, template, cycles):
    folder.mkdir()
    tree = ET.parse(template)
    points = tree.find('.//Points/DataArray')
    xyz = list(map(float, points.text.split()))
    if len(xyz) != 24 or any(abs(x) != .35 for x in xyz):
        raise ValueError('expected examples/wall.vtu')
    signs = [math.copysign(1., x) for x in xyz]

    def wall(file, center, half):
        points.text = ' '.join(str(center[i%3] + s*half[i%3]) for i, s in enumerate(signs))
        tree.write(folder/file)

    wall('moving.vtu', (0, 0, 0), (.176, .154, .139))
    for label, side in zip(('1m', '10m', '50m', '100m'), (.645, 2.17, 5.10, 7.01)):
        wall(label+'.vtu', (8, 2, 2), (side/2,)*3)
    # Two moving.vtu inputs and one stationary cube between them.
    # Change only the cube size to measure work in the gap.
    with (folder/'separated.txt').open('x') as out:
        for i in range(1 + 8*(cycles+1)):
            u = math.sin((i%8)*math.pi/4)
            print(i, 0,0,0, 0,0,1, 12*u, -1+.09*u,-1,-1,
                  0,0,0, 0,1,0, -17*u, 17,5-.071*u,5,
                  0,0,0, 0,0,1, 0, 0,0,0, file=out)
    # The other body is stationary. Use identical modal coordinates even
    # at cycle boundaries, so leaf count deltas can be compared exactly.
    with (folder/'flex.disp').open('x') as out:
        for sy in signs[1::3]:
            print(.026, 0, .071+.019*sy, file=out)
    for file, amplitude in [('move.txt', 1.), ('tiny.txt', 1.e-6)]:
        with (folder/file).open('x') as out:
            print('@mode flex.disp -', file=out)
            for i in range(1 + 8*(cycles+1)):
                print(i, amplitude*math.sin((i%8)*math.pi/4), file=out)
    # Drive examples/wall.vtu through two abrupt size reductions to
    # distinguish live arrays from memory retained by the allocator.
    with (folder/'dilate.disp').open('x') as out:
        for i in range(0,len(xyz),3):
            print(*xyz[i:i+3], file=out)
    with (folder/'shape.txt').open('x') as out:
        print('@mode dilate.disp', file=out)
        for i, c in enumerate((4, 4.1, .2, .1, .15, .1, .12, 4, .1, .12, .13)):
            print(i, c, file=out)


def samples(path, cycles):
    records = []
    for line in path.read_text().splitlines():
        if line.startswith('frame='):
            row = dict(item.split('=', 1) for item in line.split())
            if int(row['frame']) != len(records) or int(row['held']) or float(row['write_s']):
                raise ValueError(f'invalid timing frame in {path}')
            records.append(dict(case=path.stem, **row, peak={}, live={}, calls={},
                                pool_peak={}, pool_reserved={}, pool_demand={}, pool_calls={}))
        elif line.startswith('device='):
            fields = dict(item.split('=', 1) for item in line.split())
            for key, name in [('peak','explicit_peak_bytes'), ('live','live_bytes'), ('calls','allocation_calls'),
                              ('pool_peak','pool_peak_bytes'), ('pool_reserved','pool_reserved_bytes'),
                              ('pool_demand','pool_demand_bytes'), ('pool_calls','pool_calls')]:
                if name in fields:
                    records[-1][key][int(fields['device'])] = fields[name]
    if len(records) != 1 + 8*(cycles+1):
        raise ValueError(f'incomplete timing series in {path}')
    for i, row in enumerate(records):
        if i >= 8 and row['leaves'] != records[i-8]['leaves']:
            raise ValueError(f'inconsistent cycle in {path}')
        for key in ('peak','live','calls','pool_peak','pool_reserved','pool_demand','pool_calls'):
            row[key] = '|'.join(row[key][k] for k in sorted(row[key]))
    return records[9:]  # discard construction and one complete period


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('--wall', type=Path, default=Path('examples/wall.vtu'))
    p.add_argument('--cycles', type=int, default=3)
    p.add_argument('--subdivide',type=int,nargs='+',default=[],help='stationary cube subdivisions per edge')
    p.add_argument('--summary', action='store_true', help='read *.log in folder and print measured frames')
    p.add_argument('--constant-layout', action='store_true', help='expect the small-amplitude series')
    args = p.parse_args()
    if args.cycles <= 0:
        p.error('need at least one measured cycle')
    if not args.summary:
        if any(n<1 for n in args.subdivide):
            p.error('positive subdivisions required')
        inputs(args.folder, args.wall, args.cycles)
        for n in args.subdivide:
            subdivide(args.folder,args.wall,n)
        return
    writer = None
    signature = None
    for path in sorted(args.folder.glob('*.log')):
        rows = samples(path, args.cycles)
        delta = [int(row['leaves'])-int(rows[0]['leaves']) for row in rows]
        if any(delta)==args.constant_layout or (signature is not None and delta != signature):
            raise ValueError(f'different local changes in {path}')
        if args.constant_layout and 'layout_held' in rows[0]:
            for row in rows:
                counters = ('assembled','balance_visits','balance_writes','classified','halo_bytes')
                if row['layout_held']!='1' or any(int(row[k]) for k in counters):
                    raise ValueError(f'rebuilt a constant layout in {path}')
        signature = delta
        if writer is None:
            writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator='\n')
            writer.writeheader()
        writer.writerows(rows)
    if writer is None:
        p.error('no motion logs')


if __name__ == '__main__':
    main()
