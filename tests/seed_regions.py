"""Repeated static IBM seeds select a union, never silently replace earlier seeds."""
import subprocess
import tempfile
import sys
from pathlib import Path
from xml.etree import ElementTree as ET
from motion3d import frame


def run(folder, app, examples, d):
    if d == 2:
        args = [app,'--geometry',examples/'square.xy','--domain','0','0','1','1',
                '--root','.5','.5','--level','6']
        inside, outside, cut = ['.5','.5'], ['.05','.05'], ['.31','.5']
    else:
        args = [app,'--surface',examples/'wall.vtu','--domain','-2','-2','-2','2','2','2',
                '--root','1','1','1','--periodic','xz','--level','5']
        inside, outside, cut = ['0']*3, ['1.5']*3, ['.35','0','0']

    def call(name, *seeds, ok=True):
        base = folder/(name+str(d))
        command = list(args)
        for p in seeds:
            command.extend(['--seed',*p])
        result = subprocess.run([*command,'--out',base],capture_output=True)
        assert (result.returncode == 0)==ok,(result.args,result.stderr)
        file = base.with_suffix('.vtu')
        if not ok:
            assert not file.exists()
            return
        if d==3:
            return list(frame(file)[b'zone'])
        return list(map(int,ET.parse(file).find('.//DataArray[@Name="zone"]').text.split()))

    a=call('inside',inside)
    b=call('outside',outside)
    assert set(a)==set(b)=={0,1,2}
    expected=[min(x,y) for x,y in zip(a,b)]
    assert set(expected)=={0,1}
    assert call('both',inside,outside)==expected
    assert call('reverse',outside,inside,inside)==expected
    assert call('many',*([outside]*513),inside)==expected
    call('invalid',cut,outside,ok=False)
    call('invalid',outside,cut,ok=False)
    if d==2:
        args=[app,'--geometry',examples/'annulus.xy','--domain','0','0','1','1',
              '--root-count','4','4','--level','5']
        zones=call('annulus',outside,inside)
        data={a.get('Name'):a.text.split() for a in ET.parse(folder/'annulus2.vtu').iter('DataArray')}
        points=list(zip(*[iter(map(float,data[None]))]*3))
        for quad,zone in zip(zip(*[iter(map(int,data['connectivity']))]*4),zones):
            x,y=points[quad[0]][:2]
            u,v=points[quad[2]][:2]
            def crosses(lo,hi):
                return (x<=hi and u>=lo and y<=hi and v>=lo and
                        not (x>lo and u<hi and y>lo and v<hi))
            cut=crosses(.15,.85) or crosses(.38,.62)
            center=max(abs((x+u)/2-.5),abs((y+v)/2-.5))
            assert zone==(1 if cut else 2 if .12<center<.35 else 0)
        args=[app,'--overset-block',examples/'overset2d.xy','--domain','-2','-2','2','2',
              '--root','1','1','--level','5']
        call('overset',['1.8','1.8'],['-1.8','1.8'],ok=False)


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        for d in (2,3):
            run(Path(tmp),sys.argv[d-1],Path(sys.argv[3]),d)
