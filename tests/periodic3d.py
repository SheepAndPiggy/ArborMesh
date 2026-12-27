"""Check the public periodic and leaf-map tables against actual exported VTU cells."""
import csv
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

from motion3d import frame

LO = (-3., -2., -2.)
HI = (3., 2., 2.)


def cells(path):
    raw = frame(path)
    xyz = list(struct.iter_unpack('<ddd', raw[b'Points']))
    result = []
    for level, ids in zip(raw[b'level'], struct.iter_unpack('<8i', raw[b'connectivity'])):
        if not level:  # near-wall HEX8 in this fixture
            break
        box = [(min(v), max(v)) for v in zip(*(xyz[i] for i in ids))]
        result.append(box)
    assert result
    return result


def periodic(path, boxes, axes, over):
    area = [0., 0., 0.]
    order = []
    hanging = 0
    with path.open() as stream:
        for r in csv.DictReader(stream):
            a = 'xyz'.index(r['axis'])
            assert r['axis'] in axes and float(r['period']) == HI[a]-LO[a]
            assert int(r['low_side']) == (4, 1, 0)[a] and int(r['high_side']) == (2, 3, 5)[a]
            i, j = int(r['low_cell']), int(r['high_cell'])
            assert 0 <= i < len(boxes) and 0 <= j < len(boxes)
            if not over:
                assert int(r['low_leaf']) == i and int(r['high_leaf']) == j
            p, q = boxes[i], boxes[j]
            assert p[a][0] == LO[a] and q[a][1] == HI[a]
            b, c = (k for k in range(3) if k != a)
            patch = [(max(p[k][0], q[k][0]), min(p[k][1], q[k][1])) for k in (b, c)]
            assert all(y > x for x, y in patch)
            area[a] += math.prod(y-x for x, y in patch)
            for owner, name in [(p, 'low_part'), (q, 'high_part')]:
                if patch == [owner[b], owner[c]]:
                    assert int(r[name]) == 4
                else:
                    hanging += 1
                    part = sum((patch[d][0] > owner[k][0]) << d for d,k in enumerate((b, c)))
                    assert int(r[name]) == part
                    for d,k in enumerate((b, c)):
                        assert owner[k][1]-owner[k][0] == 2*(patch[d][1]-patch[d][0])
            order.append((int(r['low_leaf']), a, int(r['low_part'])))
    assert order == sorted(set(order))
    for a in range(3):
        expect = math.prod(HI[k]-LO[k] for k in range(3) if k != a) if 'xyz'[a] in axes else 0
        assert area[a] == expect
    return hanging


def transition(path, frames, old, new, over):
    # Expand runs into leaf correspondences. Check compact IDs on both
    # frames even when a leaf is active in just one of them.
    ids = [{}, {}]
    coverage = [[0.]*len(old), [0.]*len(new)]
    changed = set()
    previous = None
    with path.open() as stream:
        for r in csv.DictReader(stream):
            assert (int(r['old_frame']), int(r['new_frame'])) == frames
            kind = r['change']
            assert kind in ('unchanged','refined','coarsened')
            changed.add(kind)
            assert int(r['count']) > 0
            for step in range(int(r['count'])):
                pair, active = [], []
                for k, side in enumerate(('old','new')):
                    delta = 0 if kind == ('refined','coarsened')[k] else step
                    leaf = int(r[side+'_leaf']) + delta
                    index = int(r[side+'_cell'])
                    if index >= 0:
                        index += delta
                    assert ids[k].setdefault(leaf, index) == index
                    if not over:
                        assert index == leaf
                    pair.append(leaf)
                    active.append(index)
                assert previous is None or tuple(pair) > previous
                previous = tuple(pair)
                i,j = active
                if min(active) < 0:
                    assert over and min(active) == -1
                    continue
                p,q = old[i],new[j]
                size = lambda box: math.prod(b-a for a,b in box)
                vol = math.prod(max(0., min(b,d)-max(a,c)) for (a,b),(c,d) in zip(p,q))
                assert vol == min(size(p),size(q))
                assert kind == ('unchanged' if p==q else 'refined' if size(p)>size(q) else 'coarsened')
                coverage[0][i]+=vol
                coverage[1][j]+=vol
    for k, boxes in enumerate((old,new)):
        assert list(ids[k]) == list(range(len(ids[k])))
        assert [i for i in ids[k].values() if i>=0] == list(range(len(boxes)))
        if not over:
            assert all(v == math.prod(y-x for x,y in b) for v,b in zip(coverage[k],boxes))
    return changed

def run(root):
    app, ex, sdk = sys.argv[1:]
    ex = Path(ex)
    common = '--domain -3 -2 -2 3 2 2 --root 1 1 1 --seed -2.75 1.75 -1.75 --level 4'.split()
    wall = ['--surface', ex/'wall.vtu']
    def invoke(name, *args, ok=True):
        result = subprocess.run([app, *common, *args, '--out', root/name], capture_output=True)
        assert ok == (result.returncode == 0), (result.args, result.stderr)

    region = '--box -2.95 .05 -.3 -2.75 .15 .45 5 volume'.split()
    invoke('ordinary', *wall, *region)
    invoke('period', *wall, *region, '--periodic', 'x', '--periodic', 'z')
    assert not (root/'ordinary_periodic.csv').exists()
    mesh = cells(root/'period.vtu')
    assert periodic(root/'period_periodic.csv', mesh, 'xz', False)>0
    assert len(mesh)>len(cells(root/'ordinary.vtu'))
    saved = (root/'period_periodic.csv').read_bytes()
    invoke('period', *wall, '--periodic', 'x', ok=False)
    assert (root/'period_periodic.csv').read_bytes()==saved
    for opts in (['--periodic',''],['--periodic','xx'],['--periodic','xw'],['--leaf-map']):
        invoke('bad', *wall, *opts, ok=False)
    if sdk=='1':
        invoke('dual', *wall, '--periodic', 'z', '--dmh-out', root/'extra')
        assert (root/'extra/mesh.dmh').stat().st_size>0
        periodic(root/'dual_periodic.csv', cells(root/'dual.vtu'), 'z', False)

    for over in (False,True):
        typ = 'ov' if over else 'ibm'
        geom = ['--overset-config',ex/'blocks.json'] if over else wall
        invoke(typ, *geom, '--periodic', 'xyz')
        periodic(root/(typ+'_periodic.csv'),cells(root/(typ+'.vtu')),'xyz',over)
        start = 1.14 if over else 1.64
        poses = root/(typ+'.txt')
        poses.write_text(''.join(f'{i} 0 {x} 0 {start-y}\n'
                        for i,(x,y) in enumerate([(0,0),(.1,.1),(.2,.2),(.375,.25),(0,0)])))
        # All frames exported: exercise the producer's automatic old-buffer
        # reuse, then the multi-pass size-field fallback on the same motion.
        for opts,tag in (([], 'each'), (['--feature-size','--gradation','1.6'], 'sized')):
            invoke(typ+tag,*geom,'--periodic','z','--leaf-map','--motion',poses,
                   '--adaptive-motion','--cut-layers','2',*opts)
            folder=root/(typ+tag)
            old=cells(folder/'frame_0.vtu')
            for i in range(1,5):
                new=cells(folder/f'frame_{i}.vtu')
                transition(folder/f'frame_{i}_map.csv',(i-1,i),old,new,over)
                old=new
        for adaptive in (False,True):
            name = typ+str(int(adaptive))
            opts = ['--adaptive-motion'] if adaptive else []
            if over:
                opts.append('--donors')
            invoke(name,*geom,'--periodic','xyz','--leaf-map','--motion',poses,
                   '--export-every','3','--cut-layers','2',*opts)
            folder = root/name
            assert sorted(p.name for p in folder.glob('*_map.csv'))==['frame_3_map.csv','frame_4_map.csv']
            layouts = {}
            for i in (0,3,4):
                layouts[i] = cells(folder/f'frame_{i}.vtu')
                periodic(folder/f'frame_{i}_periodic.csv',layouts[i],'xyz',over)
            for i,j in ((0,3),(3,4)):
                changed=transition(folder/f'frame_{j}_map.csv',(i,j),layouts[i],layouts[j],over)
                assert changed==({'unchanged','refined','coarsened'} if adaptive else {'unchanged'})
            for suffix in ['.vtu','_periodic.csv']+(['_donors.csv'] if over else []):
                assert (folder/('frame_0'+suffix)).read_bytes()==(folder/('frame_4'+suffix)).read_bytes()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as directory:
        run(Path(directory))
