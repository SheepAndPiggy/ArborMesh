"""Check periodic rows independently from the actual VTU cells, including compact OverSet IDs."""
import csv
import subprocess
import sys
import tempfile
from pathlib import Path
from xml.etree import ElementTree as ET


def audit(prefix, axes):
    mesh = ET.parse(prefix.with_suffix('.vtu'))
    arrays = {a.get('Name'):a.text.split() for a in mesh.iter('DataArray')}
    points = list(zip(*[iter(map(float,arrays[None]))]*3))
    quads = list(zip(*[iter(map(int,arrays['connectivity']))]*4))
    masks = list(map(int,arrays['boundary_mask']))
    levels = list(map(int,arrays['level']))
    with open(str(prefix)+'_periodic.csv') as f:
        rows = list(csv.DictReader(f))
    assert rows and {r['axis'] for r in rows} == set(axes)
    hanging = 0
    for axis in axes:
        d = 'xy'.index(axis)
        def interval(i):
            return (points[quads[i][0]][1-d], points[quads[i][2]][1-d])
        def edge(side):
            result = []
            for i,m in enumerate(masks):
                if not m & (1 << (2*d+side)):
                    continue
                assert points[quads[i][2*side]][d] == (-2,2)[side] and levels[i]
                result.append(i)
            return result
        expected = {}
        for i in edge(0):
            for j in edge(1):
                x,y = interval(i)
                u,v = interval(j)
                a,b = max(x,u),min(y,v)
                if a >= b:
                    continue
                assert abs(levels[i]-levels[j]) <= 1
                hanging += levels[i] != levels[j]
                expected[i,j] = (a,b,2 if b-a == y-x else int(a>x),
                                 2 if b-a == v-u else int(a>u))
        length = 0.
        for row in rows:
            if row['axis'] != axis:
                continue
            assert float(row['period']) == 4
            assert int(row['low_edge']) == (3,0)[d] and int(row['high_edge']) == (1,2)[d]
            pair = int(row['low_cell']),int(row['high_cell'])
            a,b,l,h = expected.pop(pair)
            assert (a,b) == (float(row['begin']),float(row['end']))
            assert (l,h) == (int(row['low_part']),int(row['high_part']))
            length += b-a
        assert not expected and length == 4
    return hanging


def check(app, examples, tmp):
    common = [app,'--domain','-2','-2','2','2','--root','1','1','--level','5','--seed','-1.8','1.8']
    def run(name,*args,ok=True):
        prefix = tmp/name
        r = subprocess.run([*common,*args,'--out',prefix],capture_output=True)
        assert (r.returncode==0)==ok,(r.args,r.stderr)
        return prefix
    wall = ['--geometry',examples/'square.xy']
    block = ['--overset-block',examples/'overset2d.xy']
    refine = ['--region-box','-2','-.4','-1.9','.4','5','volume']
    legacy = run('old',*wall)
    assert not (tmp/'old_periodic.csv').exists()
    for flag in ('x','y','xy','yx'):
        result = run('pair'+flag,*wall,*refine,'--periodic',flag)
        n = audit(result,flag)
        if 'x' in flag:
            assert n>0
    over = run('over',*block,*refine,'--periodic','xy')
    assert audit(over,'xy')>0 and (tmp/'over_links.csv').exists()
    track = tmp/'poses.txt'
    track.write_text('0 0 0 0\n1 3 -.25 0\n2 0 -.98 .4\n3 0 0 0\n')
    for kind, surface in [('wall',wall),('block',block)]:
        run(kind,*surface,'--periodic','xy','--cut-layers','2')
        for mode in ([],['--adaptive-motion']):
            folder = run(kind+str(len(mode)),*surface,'--periodic','xy','--cut-layers','2',
                         '--motion',track,'--export-every','2',*mode)
            assert not (folder/'frame_1_periodic.csv').exists()
            for i in (0,2,3):
                audit(folder/f'frame_{i}','xy')
                if mode and i!=2:
                    assert (folder/f'frame_{i}_periodic.csv').read_bytes()==(tmp/(kind+'_periodic.csv')).read_bytes()
                if kind=='block':
                    assert (folder/f'frame_{i}_links.csv').stat().st_size>0
    # A periodic neighbor is no substitute for real clearance around the Top.
    track.write_text('0 0 -1.14 0\n')
    run('close',*block,'--periodic','x','--motion',track,'--adaptive-motion','--export-every','1',ok=False)
    for axis in ('xx','z','','X','xyz'):
        run('bad',*wall,'--periodic',axis,ok=False)
    run('bad',*wall,'--periodic','x','--periodic','x',ok=False)
    protected = (tmp/'pairx_periodic.csv').read_bytes()
    run('pairx',*wall,'--periodic','x',ok=False)
    assert (tmp/'pairx_periodic.csv').read_bytes()==protected and legacy.with_suffix('.vtu').exists()


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as d:
        check(sys.argv[1],Path(sys.argv[2]),Path(d))
