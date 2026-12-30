"""Check per-frame size values and compare adaptive motion with fresh static meshes."""
import csv
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

app = sys.argv[1]
poses = [(0.,0.,0.),(0.,0.,0.),(13.,.125,-.0625),(-23.,-.625,.35),(0.,0.,0.)]


def transformed(x,y,pose):
    degrees,dx,dy=pose
    a=math.radians(degrees)
    return math.cos(a)*x-math.sin(a)*y+dx,math.sin(a)*x+math.cos(a)*y+dy


def geometry(path,rings,pose):
    path.write_text('\n\n'.join('\n'.join('%.17g %.17g'%transformed(x,y,pose) for x,y in ring)
                                for ring in rings)+'\n')
    return path


def read(path):
    return {a.get('Name'):a.text.split() for a in ET.parse(path).iter('DataArray')}


def run(args,out):
    p=subprocess.run([app,*args,'--out',out],capture_output=True,text=True)
    assert p.returncode==0,(p.args,p.stderr)
    return p.stdout


def square_sizes(data,pose):
    # Each reference corner is sharp. The segment envelope reduces to the
    # distance from the material center to the four sides of the square.
    xyz=list(map(float,data[None]))
    points=list(zip(xyz[::3],xyz[1::3]))
    indices=list(map(int,data['connectivity']))
    assert len(data['target_size'])==len(indices)//4
    a,dx,dy=pose
    for i,target in enumerate(map(float,data['target_size'])):
        q=[points[k] for k in indices[4*i:4*i+4]]
        x,y=[sum(coords)/4 for coords in zip(*q)]
        x,y=transformed(x-dx,y-dy,(-a,0.,0.))
        u,v=abs(x)-.35,abs(y)-.35
        dist=math.hypot(max(0.,u),max(0.,v)) if max(u,v)>0 else -max(u,v)
        ref=min(.5,.5/16+.5*dist)
        assert abs(target-ref)<2.e-13,(i,target,ref)


def check(root,name,rings,over=False,wide=False):
    flag='--overset-block' if over else '--geometry'
    file=geometry(root/(name+'.xy'),rings,poses[0])
    args=['--domain','-2','-2','2','2','--root','.5','.25','--level','5',
          '--seed','-1.8','1.8','--feature-size','--gradation','1.5','--periodic','xy',
          '--check-background','--cut-layers','2']
    if wide:
        args[1:5]=['-12','-7.5','12.5','9.25']
        args[11:13]=['-11.8','9.1']
    motion=[flag,file,*args,'--motion',root/'poses.txt']
    dst=root/(name+'-adaptive')
    run([*motion,'--adaptive-motion'],dst)
    for i,pose in enumerate(poses):
        src=geometry(root/'posed.xy',rings,pose)
        ref=root/f'{name}-static-{i}'
        diag=[] if over else ['--size-field-csv',root/'sizes.csv']
        run([flag,src,*args,*diag],ref)
        data=read(dst/f'frame_{i}.vtu')
        if name!='circle':
            square_sizes(data,pose)
        if not over:
            with (root/'sizes.csv').open() as f:
                expected=[float(row['target_size']) for row in csv.DictReader(f)]
            assert len(expected)==len(data['target_size'])
            assert max(abs(x-float(y)) for x,y in zip(expected,data['target_size']))<2.e-12
        del data['target_size']
        assert data==read(ref.with_suffix('.vtu')),(name,i)
        if over:
            assert (dst/f'frame_{i}_links.csv').read_bytes()==(root/(ref.name+'_links.csv')).read_bytes()
    with (dst/'steps.csv').open() as f:
        stats=list(csv.DictReader(f))
    assert int(stats[1]['splits'])==int(stats[1]['merges'])==0
    assert stats[1]['retained']==stats[1]['leaves']
    assert all(int(stats[1][name])==0 for name in ('size_queries','certified','outside','bounded'))
    assert int(stats[0]['size_queries'])>0 and int(stats[0]['certified'])==0
    assert int(stats[0]['bounded'])>0
    assert (dst/'frame_0.vtu').read_bytes()==(dst/'frame_4.vtu').read_bytes()
    if name=='circle':
        assert max(map(int,read(dst/'frame_0.vtu')['level']))<5
        return
    if wide:
        assert not int(stats[1]['sizing_roots'])
        assert all(0<int(stats[i]['sizing_roots'])<49*67 for i in (0,2,3,4))
        return
    fixed=root/(name+'-fixed')
    run(motion,fixed)
    for i,pose in enumerate(poses):
        data=read(fixed/f'frame_{i}.vtu')
        square_sizes(data,pose)
        assert data['connectivity']==read(fixed/'frame_0.vtu')['connectivity']
    for source,options in [(fixed,[]),(dst,['--adaptive-motion'])]:
        sparse=root/(source.name+'-sparse')
        run([*motion,*options,'--export-every','3'],sparse)
        for i in (0,3,4):
            path=f'frame_{i}.vtu'
            assert (source/path).read_bytes()==(sparse/path).read_bytes()


with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    (root/'poses.txt').write_text(''.join(f'{i} {a} {x} {y}\n' for i,(a,x,y) in enumerate(poses)))
    squares=[[(r*x,r*y) for x,y in [(-1,-1),(1,-1),(1,1),(-1,1)]] for r in (.35,.5,.85)]
    check(root,'ibm',squares[:1])
    check(root,'overset',squares,True)
    check(root,'wide-ibm',squares[:1],wide=True)
    check(root,'wide-overset',squares,over=True,wide=True)
    ring=[(.48*math.cos(i*math.pi/16),.48*math.sin(i*math.pi/16)) for i in range(32)]
    check(root,'circle',[ring])

    # Accumulate many subcell movements. Even a leaf whose key survives
    # must be re-tested once the remaining size margin has been used up.
    motion=root/'slow.txt'
    steps=[(i*.45, i*.0031, -.001*i) for i in range(19)]
    motion.write_text(''.join(f'{i} {a} {x} {y}\n' for i,(a,x,y) in enumerate(steps)))
    common=['--domain','-2','-2','2','2','--root','.25','.25','--level','5',
            '--feature-size','--gradation','1.35','--seed','-1.9','1.9']
    out=root/'slow'
    run([*common,'--geometry',root/'ibm.xy','--motion',motion,'--adaptive-motion'],out)
    with (out/'steps.csv').open() as f:
        stats=list(csv.DictReader(f))
    assert all(int(row['certified'])>0 for row in stats[1:])
    for i,pose in enumerate(steps):
        src=geometry(root/'slow-pose.xy',squares[:1],pose)
        run([*common,'--geometry',src],root/'fresh')
        data=read(out/f'frame_{i}.vtu')
        del data['target_size']
        assert data==read(root/'fresh.vtu'), i
