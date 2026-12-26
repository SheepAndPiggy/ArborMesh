"""Independent surface rebuilds, native VTU arrays and malformed motion input."""
from pathlib import Path
from xml.etree import ElementTree as ET
import math
import struct
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
from motion3d import frame


def coordinates(path):
    tree = ET.parse(path)
    values = list(map(float, tree.find('.//Points/DataArray').text.split()))
    return tree, list(zip(values[::3], values[1::3], values[2::3]))


def deform_wall(folder, wall):
    doc, points = coordinates(wall)
    shape, manifest = [], folder/'motions.txt'
    files = ['-', '"new points.xyz"', 'step.disp', 'wall3.vtu', '-']
    for i, amp in enumerate((0, .45, -.35, .2, 0)):
        def target(x, y, z):
            return x+amp*z+.16*amp*y, y+amp*x*x, z+amp*x*y
        coords = [target(*p) for p in points]
        doc.find('.//Points/DataArray').text = ' '.join(str(v) for p in coords for v in p)
        path = folder/f'wall{i}.vtu'
        doc.write(path)
        shape.append(path)
        if i == 1:
            (folder/'new points.xyz').write_text('\n'.join(' '.join(map(str,p)) for p in coords))
        if i == 2:
            (folder/'step.disp').write_text('\n'.join(
                ' '.join(str(a-b) for a, b in zip(p,q)) for p,q in zip(coords,points)))
    manifest.write_text('# nonuniform sampling\n' + '\n'.join(
        f'{t} {s}   # frame' for t,s in zip((0,.08,.2,.7,1), files)))
    return shape, manifest


def check_modes(folder, app, examples):
    wall=Path(examples)/'wall.vtu'
    _, points=coordinates(wall)
    left=[(.02*z,.07*x*y,.015*y) for x,y,z in points]
    right=[(-.035*y,.022*x,.013*x*z) for x,y,z in points]
    def save(name, vectors):
        (folder/name).write_text(''.join(' '.join(map(str,p))+'\n' for p in vectors))
    save('left mode.disp',left)
    save('right.disp',right)
    modal=folder/'modes.txt'
    expanded=folder/'expanded.txt'
    poses=folder/'poses.txt'
    with modal.open('w') as out, expanded.open('w') as full, poses.open('w') as rigid:
        print('@mode "left mode.disp" -\n@mode right.disp right.disp',file=out)
        for i,(t,a,b) in enumerate([(0,0,0),(.04,.5,-1),(.6,-1,.25),(1,0,0)]):
            print(t,a,b,file=out)
            print(t,0,0,0,0,0,1,3*a,-1.2,0,0,0,0,0,0,1,0,-3*b,1.2,0,0,file=rigid)
            save(f'a{i}.disp',[[a*u+b*v for u,v in zip(p,q)] for p,q in zip(left,right)])
            save(f'b{i}.disp',[[b*v for v in q] for q in right])
            print(t,f'a{i}.disp',f'b{i}.disp',file=full)
    block=['--overset-block',wall,Path(examples)/'near-wall.vtu',Path(examples)/'top.vtu']
    for kind,geometry in [('ibm',['--surface',wall]*2),('ov',block*2+['--donors'])]:
        prefix=[app,*geometry,'--body-motion',poses,'--domain','-3','-3','-3','3','3','3',
                '--root','1','1','1','--seed','-2.8','2.8','2.8','--level','4',
                '--adaptive-motion','--feature-size','--gradation','1.6','--stable-contacts']
        results=[]
        for path in [modal,expanded]:
            output=folder/(kind+path.stem)
            subprocess.run([*prefix,'--deform',path,'--out',output],check=True,stdout=subprocess.DEVNULL)
            results.append({p.name:p.read_bytes() for p in output.iterdir()})
        assert results[0]==results[1], kind
        assert results[0]['frame_1.vtu']!=results[0]['frame_2.vtu']


def run(folder):
    app, examples = sys.argv[1:]
    wall = Path(examples)/'wall.vtu'
    shape, manifest = deform_wall(folder, wall)
    check_modes(folder,app,examples)
    common = [app, '--domain','-2','-2','-2','2','2','2','--seed','-1.8','-1.8','-1.8',
              '--root','1','1','1','--level','5','--cut-layers','2']
    cmd = [*common,'--surface',wall,'--deform',manifest]
    for sizing in ([], ['--feature-size','--gradation','1.6'], ['--feature-size','--stable-contacts']):
        out = folder/('stable' if '--stable-contacts' in sizing else 'sized' if sizing else 'plain')
        subprocess.run([*cmd,'--adaptive-motion',*sizing,'--out',out],check=True)
        times = [float(e.get('timestep')) for e in ET.parse(out/'motion.pvd').findall('.//DataSet')]
        assert times == [0,.08,.2,.7,1]
        for i, moved in enumerate(shape):
            prefix = folder/'static'
            subprocess.run([*common,'--surface',moved,*sizing,'--out',prefix],
                           check=True,stdout=subprocess.DEVNULL)
            actual = frame(out/f'frame_{i}.vtu')
            expected = frame(prefix.with_suffix('.vtu'))
            for key in expected:
                assert expected[key] == actual[key], (i,key)
            if sizing:
                h = list(struct.iter_unpack('<d',actual[b'target_size']))
                assert len(h) == len(actual[b'level'])
                assert all(math.isfinite(a) and 1/16 <= a <= 1 for (a,) in h)
        assert frame(out/'frame_0.vtu') == frame(out/'frame_4.vtu')
        assert frame(out/'frame_1.vtu') != frame(out/'frame_2.vtu')

    fixed = folder/'fixed'
    subprocess.run([*cmd,'--out',fixed], check=True)
    ref = frame(fixed/'frame_0.vtu')
    for i in range(1,5):
        actual = frame(fixed/f'frame_{i}.vtu')
        for key in [b'Points',b'connectivity',b'level']:
            assert ref[key] == actual[key]
    assert ref[b'zone'] != frame(fixed/'frame_2.vtu')[b'zone']

    ovs = folder/'overset'
    block = [app, '--overset-config', examples+'/blocks.json', *common[1:], '--deform', manifest]
    subprocess.run([*block,'--adaptive-motion','--donors','--out',ovs], check=True)
    _, pts = coordinates(Path(examples)/'near-wall.vtu')
    _, old = coordinates(wall)
    for i, path in enumerate(shape):
        _, new = coordinates(path)
        targets = dict(zip(old,new))
        data = frame(ovs/f'frame_{i}.vtu')
        points = list(struct.iter_unpack('<ddd',data[b'Points']))[-len(pts):]
        for p,q in zip(pts,points):
            assert max(abs(a-b) for a,b in zip(targets.get(p,p),q)) < 1e-14
    assert (ovs/'frame_0_donors.csv').read_bytes() == (ovs/'frame_4_donors.csv').read_bytes()
    assert (ovs/'frame_0.vtu').read_bytes() == (ovs/'frame_4.vtu').read_bytes()
    # Even when no connectivity or SDK files are requested, reject a
    # wall displacement past the fixed Top. Do not publish an invalid frame.
    (folder/'fold.xyz').write_text('\n'.join(' '.join(str(3*x) for x in p) for p in old))
    manifest.write_text('0 fold.xyz\n')
    result = subprocess.run([*block,'--out',folder/'invalid-volume'],capture_output=True)
    assert result.returncode and b'Jacobian' in result.stderr
    assert not (folder/'invalid-volume'/'frame_0.vtu').exists()
    assert not ET.parse(folder/'invalid-volume'/'motion.pvd').findall('.//DataSet')
    manifest.write_text('0 -\n0.5 -\n0.75 fold.xyz\n1 -\n')
    partial=folder/'partial'
    result=subprocess.run([*block,'--out',partial],capture_output=True)
    assert result.returncode and b'frame 2 at time 0.75' in result.stderr and b'Jacobian' in result.stderr
    entries=ET.parse(partial/'motion.pvd').findall('.//DataSet')
    assert [d.get('file') for d in entries]==['frame_0.vtu','frame_1.vtu']
    assert frame(partial/'frame_0.vtu') == frame(partial/'frame_1.vtu')
    assert not (partial/'frame_2.vtu').exists()

    (folder/'valid.disp').write_text(' # comment\n'+('\t +0.0  -0.0e-4 +0E+2 # v\r\n'*len(old)))
    manifest.write_text('0 valid.disp\n')
    subprocess.run([*cmd, '--out',folder/'signed'],check=True,stdout=subprocess.DEVNULL)

    rejected = 0

    def reject(text, *extra):
        nonlocal rejected
        rejected += 1
        manifest.write_text(text)
        result = subprocess.run([*cmd,*extra,'--out',folder/f'bad{rejected}'],capture_output=True)
        assert result.returncode != 0 and result.stderr, text

    reject('0 absent.vtu\n')
    reject('0 -\n0 -\n')
    reject('0 - extra\n')
    reject('0 -\n','--motion',manifest)
    reject('0 -\n','--stable-contacts')
    reject('@mode -\n0 1')
    reject('@mode "new points.xyz"\n0 1')
    reject('0 -\n@mode valid.disp\n1 1')
    reject('@mode valid.disp\n0 1 2')
    reject('@mode valid.disp\n0 nan')
    reject('@mode valid.disp\n0')
    (folder/'short.xyz').write_text('1 2 3\n')
    reject('0 short.xyz')
    for invalid in ('+-.1 0 0', '1-2 3', '0 0 0 4', '0 0 1e999'):
        (folder/'bad.xyz').write_text((invalid+'\n')*len(old))
        reject('0 bad.xyz')
    (folder/'flat.xyz').write_text('0 0 0\n'*8)
    reject('0 flat.xyz')
    (folder/'nan.xyz').write_text('nan 0 0\n'*8)
    reject('0 nan.xyz')
    doc = ET.parse(shape[0])
    connectivity = doc.find('.//Cells/DataArray')
    indices = connectivity.text.split()
    indices[0],indices[1] = indices[1],indices[0]
    connectivity.text = ' '.join(indices)
    doc.write(folder/'mismatch.vtu')
    reject('0 mismatch.vtu')


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as temp:
        run(Path(temp))
