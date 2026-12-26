"""Exercise the production CLI and independently check the interpolation CSV."""
import csv
import math
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

app, example = sys.argv[1:]


def run(folder, blocks, *options, valid=True):
    args = [app, '--domain', '-3', '-2', '3', '2', '--root', '1', '1',
            '--seed', '-2.9', '1.9', '--level', '5', '--out', str(folder/'mesh')]
    for block in blocks:
        args.extend(['--overset-block', str(block)])
    result = subprocess.run(args + list(options), capture_output=True, text=True)
    if not valid:
        assert result.returncode != 0 and result.stderr, result
        return
    assert result.returncode == 0, result.stderr
    xml = ET.parse(folder/'mesh.vtu')
    xyz = list(map(float, xml.find('.//Points/DataArray').text.split()))
    points = list(zip(xyz[::3], xyz[1::3]))
    assert all(z == 0 for z in xyz[2::3])
    data = {a.get('Name'): a.text.split() for a in xml.iter('DataArray') if a.get('Name')}
    ids = list(map(int, data['connectivity']))
    cells = [[points[i] for i in ids[k:k+4]] for k in range(0, len(ids), 4)]
    state = list(map(int, data['overset_state']))
    block = list(map(int, data['block_id']))
    assert set(state) == {1, 2, 3} and len(state) == len(cells)
    assert set(block) == set(range(len(blocks)+1))
    assert all((s == 1) == (b == 0) for s, b in zip(state, block))
    assert all(t == '9' for t in data['types'])
    if '--wall-distance' in options:
        assert len(data['wall_distance']) == len(points)
        assert min(map(float, data['wall_distance'])) >= -1e-12
    spans = defaultdict(float)
    with (folder/'mesh_links.csv').open() as f:
        for row in csv.DictReader(f):
            r, e, d = (int(row[k]) for k in ('receiver', 'edge', 'donor'))
            assert {state[r], state[d]} == {2, 3} and block[r] == block[d]
            a, b = float(row['t0']), float(row['t1'])
            assert 0 <= a < b <= 1 and a == spans[r, e]
            spans[r, e] = b
            w = [float(row['w'+str(i)]) for i in range(4)]
            assert abs(sum(w)-1) < 1e-12 and min(w) >= 0
            for axis in range(2):
                p, q = cells[r][e][axis], cells[r][(e+1)%4][axis]
                actual = sum(x*pt[axis] for x, pt in zip(w, cells[d]))
                assert abs(actual - (p+(q-p)*(a+b)/2)) < 1e-10
    assert {state[i] for i, e in spans} == {2, 3}
    assert all(abs(end-1) < 1e-10 for end in spans.values())
    if blocks == [example]:
        assert state.count(3) == 8
        assert sum(state[i] == 3 for i,e in spans) == 4
        assert sum(state[i] == 2 for i,e in spans) == 104
        assert (folder/'mesh.dat').stat().st_size > 0


with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp)
    run(path, [example], '--wall-distance', '--tecplot')
    rings = []
    for j, shift in enumerate([-1, 1]):
        file = path/f'ellipse{j}.xy'
        rings.append(file)
        with file.open('w') as f:
            for radius in (.25, .45, .75):
                for k in range(48):
                    t = (-1)**j * math.tau*k/48
                    print(shift+radius*math.cos(t), .8*radius*math.sin(t), file=f)
                print(file=f)
    run(path, rings, '--feature-size', '--cut-layers', '2', '--wall-distance',
        '--region-box', '0', '-.4', '2.5', '.4', '4', 'volume')
    run(path, [example, example], valid=False)
    run(path, [example], '--geometry', example, valid=False)
    run(path, [example], '--level', '1', valid=False)
    bad = path/'bad.xy'
    bad.write_text('0 0\n1 0\n0 1\n')
    run(path, [bad], valid=False)
