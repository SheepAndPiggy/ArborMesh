"""Reconstruct labeled IBM contour length and moments from CUT rows and actual quads."""
import csv
import math
from pathlib import Path
import subprocess
import sys
import tempfile
from xml.etree import ElementTree as ET


def audit(prefix,loops,labels,pose):
    angle,tx,ty=pose
    a=math.radians(angle)
    co,si=math.cos(a),math.sin(a)
    def moved(p):
        x,y=p
        return (co*x-si*y+tx,si*x+co*y+ty)
    segments=[(j,moved(p),moved(ring[(i+1)%len(ring)]))
              for j,ring in enumerate(loops) for i,p in enumerate(ring)]
    data={a.get('Name'):a.text.split() for a in ET.parse(prefix.with_suffix('.vtu')).iter('DataArray')}
    points=list(zip(*[iter(map(float,data[None]))]*3))
    cells=list(zip(*[iter(map(int,data['connectivity']))]*4))
    cut={i for i,z in enumerate(data['zone']) if z=='1'}
    seen=set()
    lengths=[0.]*len(segments)
    zeros=0
    with open(str(prefix)+'_cut_faces.csv') as f:
        for row in csv.DictReader(f):
            i,j=int(row['cell']),int(row['input_edge_id'])
            assert (i,j) not in seen and i in cut
            seen.add((i,j))
            ring,p,q=segments[j]
            assert int(row['ring_id'])==ring and int(row['region_ids'])==labels[j]
            first,last,length=(float(row[k]) for k in ('t0','t1','length'))
            assert 0<=first<=last<=1 and length>=0
            lo,hi=points[cells[i][0]],points[cells[i][2]]
            for t in [first,last]:
                for k in (0,1):
                    assert lo[k]-1e-13<=p[k]+(q[k]-p[k])*t<=hi[k]+1e-13
            if length:
                lengths[j]+=length
                assert abs(length-math.dist(p,q)*(last-first))<1e-13
                for k,key in enumerate(('cx','cy')):
                    expected=p[k]+(q[k]-p[k])*(first+last)/2
                    assert abs(expected-float(row[key]))<1e-13
            else:
                zeros+=1
                assert row['cx']==row['cy']==''
    assert {i for i,j in seen}==cut
    for j,(_,p,q) in enumerate(segments):
        assert abs(lengths[j]-math.dist(p,q))<1e-13
    return zeros


def test(folder,app):
    loops=[[(-.75,-.5),(.75,-.5),(.75,.5),(-.75,.5)],
           [(-.15,-.175),(-.15,.175),(.15,.175),(.15,-.175)]]
    geom=folder/'body.xy'
    geom.write_text('\n\n'.join('\n'.join(f'{x} {y}' for x,y in ring+[ring[0]]) for ring in loops))
    ids=[9,9,7,2**32-1,0,3,4,6]
    groups=folder/'edges.txt'
    groups.write_text('# One integer for each outgoing segment\n'+'\n'.join(f'{v} # side' for v in ids))
    common=[app,'--geometry',geom,'--seed','-1.9','1.9','--root-count','4','4','--level','6',
            '--domain','-2','-2','2','2','--periodic','xy']
    def run(name,*opts,ok=True):
        dest=folder/name
        r=subprocess.run([*common,'--out',dest,*opts],capture_output=True)
        assert (r.returncode==0)==ok,(r.args,r.stderr)
        return dest
    flags=['--cut-faces','--edge-regions',groups]
    assert audit(run('fixed',*flags),loops,ids,(0,0,0))>0
    run('fixed',*flags,ok=False)
    run('plain')
    assert (folder/'fixed.vtu').read_bytes()==(folder/'plain.vtu').read_bytes()
    audit(run('unlabeled','--cut-faces','--feature-size'),loops,[0]*8,(0,0,0))
    poses=[(0,0,0),(13,.106,.27),(-25,.5,-.1),(0,0,0)]
    track=folder/'poses.txt'
    track.write_text(''.join(f'{i} {a} {x} {y}\n' for i,(a,x,y) in enumerate(poses)))
    for m in [[],['--adaptive-motion']]:
        dest=run('move'+str(len(m)),*flags,'--motion',track,'--export-every','2',*m)
        assert not (dest/'frame_1_cut_faces.csv').exists()
        for i in (0,2,3):
            audit(dest/f'frame_{i}',loops,ids,poses[i])
    for bad in ('1\n2','-1','2.1','4294967296','7 2','0\n'*9):
        groups.write_text(bad)
        run('invalid',*flags,ok=False)
        assert not (folder/'invalid.vtu').exists()
    run('no-table','--edge-regions',groups,ok=False)


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        test(Path(tmp),sys.argv[1])
