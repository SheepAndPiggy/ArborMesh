"""Independent NumPy checks for examples/flexible_wings.py --overset."""
import argparse
import csv
from itertools import product
from pathlib import Path
import shlex
import sys
from xml.etree import ElementTree as ET

import numpy as np

sys.dont_write_bytecode = True
from motion3d import frame


def geometry(path):
    grid = ET.parse(path)
    points = np.fromstring(grid.find('.//Points/DataArray').text, sep=' ').reshape(-1, 3)
    nodes = np.fromstring(grid.find('.//Cells/DataArray').text, sep=' ', dtype=np.int64)
    return points, nodes


def samples():
    # Tensor product derivative on the unit cube, VTK vertex order.
    bits = np.array([(0,0,0), (1,0,0), (1,1,0), (0,1,0),
                     (0,0,1), (1,0,1), (1,1,1), (0,1,1)])
    for coord in product((0., .5, 1.), repeat=3):
        basis = np.where(bits, coord, 1-np.array(coord))
        yield np.array([(2*bits[:,a]-1)*basis[:,(a+1)%3]*basis[:,(a+2)%3] for a in range(3)])


def check(folder, output, baseline):
    points, conn = geometry(folder/'volume.vtu')
    conn = conn.reshape(-1, 8)
    ids = {tuple(p): i for i,p in enumerate(points)}
    def indices(name):
        return np.array([ids[tuple(p)] for p in geometry(folder/name)[0]])
    wall, top = indices('wall.vtu'), indices('top.vtu')
    free = np.setdiff1d(np.arange(len(points)), np.r_[wall,top])
    edges = np.array([(0,1), (1,2), (2,3), (3,0), (4,5), (5,6), (6,7), (7,4),
                      (0,4), (1,5), (2,6), (3,7)])
    edges = np.unique(np.sort(conn[:,edges].reshape(-1,2),axis=1), axis=0)
    a,b = np.vstack([edges,edges[:,::-1]]).T
    weight = 1/np.sum((points[a]-points[b])**2,axis=1)
    diag = np.bincount(a,weight)
    rigid = np.loadtxt(folder/'rigid.txt')
    motion, modes = [], []
    for line in (folder/'deform.txt').read_text().splitlines():
        fields=shlex.split(line,comments=True)
        if not fields:
            continue
        if fields[0]=='@mode':
            assert not motion and len(fields)==3
            modes.append([np.zeros((len(wall),3)) if p=='-' else np.loadtxt(folder/p)
                         for p in fields[1:]])
        else:
            motion.append(fields)
    assert len(motion)==len(rigid)
    if modes:
        modes=np.stack(modes)
    writer = csv.writer(sys.stdout)
    writer.writerow(['frame','time','wall_error','top_error','internal_residual','min_jacobian',
                     'min_scaled_jacobian','max_point_delta','links'])
    series = ET.parse(output/'motion.pvd').findall('.//DataSet')
    assert series and (not baseline or
        [e.attrib for e in series]==[e.attrib for e in ET.parse(baseline/'motion.pvd').findall('.//DataSet')])
    for entry in series:
        path = output/entry.get('file')
        i = int(path.stem.split('_')[-1])
        assert float(entry.get('timestep')) == rigid[i,0] == float(motion[i][0])
        data = frame(path)
        cells = np.frombuffer(data[b'connectivity'],dtype='<i4').reshape(-1,8)
        vertices = np.frombuffer(data[b'Points'],dtype='<f8').reshape(-1,3)
        assert np.isfinite(vertices).all()
        state = np.frombuffer(data[b'overset_state'],dtype=np.uint8)
        assert np.sum(state==3) == 2*len(conn)
        assert np.all(state[-2*len(conn):]==3)
        for k in ('level','block_id','overset_state','types'):
            assert k.encode() in data
        delta = 0.
        if baseline:
            cold = frame(baseline/path.name)
            for k in data:
                if k != b'Points':
                    assert cold[k] == data[k], (i,k)
            old = np.frombuffer(cold[b'Points'],dtype='<f8').reshape(-1,3)
            delta = np.max(np.linalg.norm(old-vertices,axis=1))
            assert delta < 1.e-8
        worst_wall = worst_top = worst_residual = 0.
        minimum = scaled = np.inf
        for block in range(2):
            start = len(vertices)-(2-block)*len(points)
            first = len(cells)-(2-block)*len(conn)
            assert np.array_equal(cells[first:first+len(conn)]-start,conn)
            placed = vertices[start:start+len(points)]
            pose = rigid[i,1+block*10:11+block*10]
            pivot,axis,theta,shift = pose[:3],pose[3:6],np.deg2rad(pose[6]),pose[7:]
            assert np.array_equal(axis,[0,0,1])
            c,s = np.cos(theta),np.sin(theta)
            rotate = np.array([[c,-s,0],[s,c,0],[0,0,1]])
            displacement = (placed-shift-pivot)@rotate + pivot-points
            if len(modes):
                expected=np.einsum('i,ijk->jk',np.array(motion[i][1:],float),modes[:,block])
            else:
                name=motion[i][1+block]
                expected=np.zeros((len(wall),3)) if name=='-' else np.loadtxt(folder/name)
            worst_wall=max(worst_wall,np.max(np.abs(displacement[wall]-expected)))
            worst_top=max(worst_top,np.max(np.abs(displacement[top])))
            weighted = np.stack([np.bincount(a, weight*displacement[b,k]) for k in range(3)],axis=1)
            defect = displacement[free] - weighted[free]/diag[free,None]
            worst_residual=max(worst_residual,np.max(np.linalg.norm(defect,axis=1)))
            x = placed[conn]
            for derivative in samples():
                jac = derivative@x
                det = np.linalg.det(jac)
                assert np.all(det>0)
                minimum=min(minimum,det.min())
                scaled=min(scaled,np.min(det/np.prod(np.linalg.norm(jac,axis=2),axis=1)))
        assert worst_wall<1e-12 and worst_top<1e-12 and worst_residual<1e-9
        links=0
        csv_path=path.with_name(path.stem+'_donors.csv')
        if baseline:
            assert csv_path.exists()==(baseline/csv_path.name).exists()
        if csv_path.exists():
            values=csv_path.read_bytes()
            links=values.count(b'\n')-1
            if baseline:
                assert values==(baseline/csv_path.name).read_bytes(), i
        writer.writerow([i,rigid[i,0],worst_wall,worst_top,worst_residual,minimum,scaled,delta,links])


if __name__ == '__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('folder',type=Path)
    cli.add_argument('output',type=Path)
    cli.add_argument('--baseline',type=Path)
    args=cli.parse_args()
    check(args.folder,args.output,args.baseline)
