"""The optional audit checks every frame, including non-exported steps."""
import re
import subprocess
import sys
import tempfile
from pathlib import Path


def run(command,out,frames):
    result=subprocess.run([*command,'--out',out],capture_output=True)
    assert result.returncode==0,(result.args,result.stderr)
    rows=re.findall(rb'background OK (\w+) leaves=(\d+) levels=(\d+)\.\.(\d+) min_edge=(\S+) '
                    rb'max_edge=(\S+) max_aspect=(\S+) worst_leaf=(\d+) hanging_subfaces=(\d+)',result.stdout)
    assert [r[0].decode() for r in rows]==frames,(result.args,result.stdout)
    for row in rows:
        assert int(row[1])>int(row[7]) and 1<=int(row[2])<=int(row[3])
        assert 0<float(row[4])<=float(row[5]) and float(row[6])>=1


def verify(path,two,three,examples):
    for app,dim,kind,src in [(two,2,'--geometry','square.xy'),(two,2,'--overset-block','overset2d.xy'),
                             (three,3,'--surface','wall.vtu'),(three,3,'--overset-config','blocks.json')]:
        args=[app,kind,examples/src,'--domain',*(['-2']*dim),*(['2']*dim),'--root',*(['1']*dim),
              '--level','5','--periodic','xy','--seed',*(['1.8']*dim)]
        run([*args,'--check-background'],path/('static'+src),['static'])
        poses=path/'motion.txt'
        poses.write_text(''.join(f'{i} {i} .0'+(' 0'*(dim-1))+'\n' for i in range(3)))
        for mode in [[],['--adaptive-motion','--export-every','2']]:
            stem=path/(src+str(len(mode)))
            motion=[*args,*mode,'--motion',poses]
            run(motion,stem,[])
            checked=path/(stem.name+'-checked')
            run([*motion,'--check-background'],checked,['frame_0','frame_1','frame_2'])
            assert {p.name for p in checked.iterdir()}=={p.name for p in stem.iterdir()}
            for original in stem.iterdir():
                if original.name!='steps.csv':
                    assert original.read_bytes()==(checked/original.name).read_bytes(),original


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        verify(Path(tmp),sys.argv[1],sys.argv[2],Path(sys.argv[3]))
