"""Validate the public time series and run the in-process rebuild comparison."""
import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

app, compare, example = sys.argv[1:]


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


with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    subprocess.run([sys.executable,example,tmp,'--steps','8'],check=True)
    subprocess.run([compare,tmp,'6','1'],check=True)
    poses = root/'poses.txt'
    poses.write_text('0 0 0 0\n.25 10 .04 0\n.5 0 0 0\n.75 -10 0 .02\n1 0 0 0\n')
    common = [app,'--domain','-1.5','-1.5','2.5','1.5','--root','.25','.25','--level','5',
              '--seed','-1','1','--motion',str(poses),'--pivot','.25','0','--wall-distance']
    for name,flag,src in [('ibm','--geometry','wall.xy'),('overset','--overset-block','layers.xy')]:
        out = root/name
        cmd = common+[flag,str(root/src),'--out',str(out)]
        subprocess.run(cmd,check=True)
        check_frames(out,name=='overset')
        assert subprocess.run(cmd,capture_output=True).returncode != 0
    poses.write_text('0 0 0 0\n0 1 0 0\n')
    assert subprocess.run(common+['--geometry',str(root/'wall.xy'),'--out',str(root/'bad')],
                          capture_output=True).returncode != 0
