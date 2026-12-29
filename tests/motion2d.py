"""Validate the public time series and run the in-process rebuild comparison."""
import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

app, compare, example, device = sys.argv[1:]


def check_frames(folder, overset):
    steps = ET.parse(folder/'motion.pvd').findall('.//DataSet')
    assert [float(s.get('timestep')) for s in steps] == [0, .25, .5, .75, 1]
    first = None
    with (folder/'steps.csv').open() as log:
        stats = list(csv.DictReader(log))
    for i, entry in enumerate(steps):
        tree = ET.parse(folder/entry.get('file'))
        data = {a.get('Name'): a.text.split() for a in tree.iter('DataArray')}
        zones = data['zone']
        assert data['connectivity'] == (first or data)['connectivity']
        assert len(zones) == len(data['level'])
        assert len(data['wall_distance'])*3 == len(data[None])
        if overset:
            state = data['overset_state']
            assert set(state) == set('0123')
            assert all(int(g) == (32 if s == '0' else 0)
                       for s,g in zip(state, data['vtkGhostType']))
            with (folder/f'frame_{i}_links.csv').open() as links:
                rows = list(csv.DictReader(links))
            assert len(rows) == int(stats[i]['links']) > 0
            assert all({state[int(r['receiver'])],state[int(r['donor'])]} == {'2','3'} for r in rows)
            background_points = len(data[None])//3 - 8*256
            if first:
                assert data[None][:3*background_points] == first[None][:3*background_points]
        else:
            assert data[None] == (first or data)[None]
        if not first:
            first = data
        if i in (1,3):
            assert zones != first['zone'] and int(stats[i]['exposed']) > 0
        if i == 4:
            assert data == first


def adaptive_frames(root, flag, source):
    # Hold, move by more than the chord, and return to the initial pose.
    folder = root/('local'+flag)
    args = [app,flag,str(root/source),'--domain','-2','-1','3','1',
            '--root','.25','.25','--level','6','--seed','-1.8','.8','--cut-layers','2']
    trajectory = root/'jump.txt'
    trajectory.write_text('0 0 0 0\n1 0 0 0\n2 9 1.25 .08\n3 -7 .2 -.1\n4 0 0 0\n')
    subprocess.run(args+['--motion',str(trajectory),'--adaptive-motion','--pivot','.25','0',
                         '--out',str(folder)],check=True)
    assert subprocess.run(args+['--adaptive-motion','--out',str(root/'invalid')],
                          capture_output=True).returncode != 0
    with (folder/'steps.csv').open() as f:
        stats = [{k:float(v) for k,v in row.items()} for row in csv.DictReader(f)]
    assert len(stats)==5 and stats[1]['retained']==stats[0]['leaves']
    assert stats[1]['splits']==stats[1]['merges']==0
    for prev,cur in zip(stats[1:],stats[2:]):
        assert min(cur['splits'],cur['merges'])>0
        assert prev['leaves']+3*cur['splits']==cur['leaves']+3*cur['merges']
    sparse = root/('sparse'+flag)
    subprocess.run(args+['--motion',str(trajectory),'--adaptive-motion','--pivot','.25','0',
                         '--export-every','3','--out',str(sparse)],check=True)
    assert len(ET.parse(sparse/'motion.pvd').findall('.//DataSet'))==3
    assert not (sparse/'frame_1.vtu').exists()
    suffixes = ['.vtu']
    if flag=='--overset-block':
        suffixes.append('_links.csv')
        assert stats[1]['reused_links']==stats[1]['links']>0
        assert stats[1]['cached_edges']>0
        assert stats[2]['reused_links']==0 and stats[2]['searched_edges']>0
    subprocess.run(args+['--out',str(folder/'reference')],check=True)
    for suffix in suffixes:
        for i in (0,3,4):
            assert (folder/(f'frame_{i}'+suffix)).read_bytes()==(sparse/(f'frame_{i}'+suffix)).read_bytes()
        ref = (folder/('reference'+suffix)).read_bytes()
        for i in (0,1,4):
            assert (folder/(f'frame_{i}'+suffix)).read_bytes()==ref


def aligned_blocks(root):
    # Long Top edges on lattice lines, two blocks, anisotropic roots. The
    # compact background offsets change even for the block on the right.
    poses = root/'aligned.txt'
    poses.write_text('0 0 0 0\n1 0 .015625 .03125\n2 0 .125 .125\n3 0 0 0\n')
    args = [app,'--domain','-3','-2','3','2','--root','.5','.25','--level','5',
            '--cut-layers','2','--seed','-2.8','1.8']
    def write_blocks(dx,dy):
        files = []
        for x in (-1,1):
            file = root/f'box{x}.xy'
            with file.open('w') as out:
                for r in (.25,.375,.5):
                    for i,j in [(-1,-1),(1,-1),(1,1),(-1,1)]:
                        print(x+i*r+dx,j*r+dy,file=out)
                    print(file=out)
            files.extend(['--overset-block',str(file)])
        return files
    folder = root/'aligned'
    subprocess.run(args+write_blocks(0,0)+['--adaptive-motion','--motion',str(poses),
                                          '--out',str(folder)],check=True)
    for i,(dx,dy) in enumerate([(0,0),(.015625,.03125),(.125,.125),(0,0)]):
        subprocess.run(args+write_blocks(dx,dy)+['--out',str(root/'ref')],check=True)
        for suffix in ('.vtu','_links.csv'):
            assert (folder/f'frame_{i}{suffix}').read_bytes()==(root/('ref'+suffix)).read_bytes()


def interrupted_series(root):
    # The last pose covers the seed. Both the PVD and the step log must
    # still list exactly the completed exports, including sparse output.
    wall = root/'square.xy'
    wall.write_text('.31 .32\n.69 .32\n.69 .68\n.31 .68\n')
    poses = root/'interrupted.txt'
    poses.write_text('0 0 0 0\n.25 0 .05 0\n.5 0 .1 0\n1 0 .6 0\n')
    for name, extra, saved in [('fixed', [], [0,1,2]),
                               ('adaptive', ['--adaptive-motion','--export-every','2'], [0,2])]:
        folder = root/('interrupted-'+name)
        result = subprocess.run([app,'--geometry',wall,'--domain','-1','-1','2','2',
                                 '--root','.5','.5','--level','4','--seed','1.1','.5',
                                 '--motion',poses,'--out',folder,*extra], capture_output=True)
        assert result.returncode and b'seed' in result.stderr
        entries = ET.parse(folder/'motion.pvd').findall('.//DataSet')
        assert [e.get('file') for e in entries] == [f'frame_{i}.vtu' for i in saved]
        assert [float(e.get('timestep')) for e in entries] == [.25*i for i in saved]
        for e in entries:
            ET.parse(folder/e.get('file'))
        with (folder/'steps.csv').open() as log:
            assert [int(row['frame']) for row in csv.DictReader(log)] == saved
        assert not (folder/'frame_3.vtu').exists()


with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    interrupted_series(root)
    aligned_blocks(root)
    subprocess.run([sys.executable,example,tmp,'--steps','8'],check=True)
    subprocess.run([device,tmp],check=True)
    for layers in ('0','2','3'):
        subprocess.run([compare,tmp,'6','1',layers],check=True)
    poses = root/'poses.txt'
    poses.write_text('0 0 0 0\n.25 10 .04 0\n.5 0 0 0\n.75 -10 0 .02\n1 0 0 0\n')
    common = [app,'--domain','-1.5','-1.5','2.5','1.5','--root','.25','.25','--level','5',
              '--seed','-1','1','--motion',str(poses),'--pivot','.25','0','--wall-distance']
    for name,flag,src in [('ibm','--geometry','wall.xy'),('overset','--overset-block','layers.xy')]:
        adaptive_frames(root,flag,src)
        out = root/name
        cmd = common+[flag,str(root/src),'--out',str(out)]
        subprocess.run(cmd,check=True)
        check_frames(out,name=='overset')
        sparse=root/(name+'-sparse')
        subprocess.run(cmd[:-1]+[str(sparse),'--export-every','3'],check=True)
        for i in (0,3,4):
            for f in out.glob(f'frame_{i}*'):
                assert f.read_bytes()==(sparse/f.name).read_bytes()
        assert subprocess.run(cmd,capture_output=True).returncode != 0
    poses.write_text('0 0 0 0\n0 1 0 0\n')
    assert subprocess.run(common+['--geometry',str(root/'wall.xy'),'--out',str(root/'bad')],
                          capture_output=True).returncode != 0
