"""Use a root count that is lost by floor(1/(1/n)) in binary64."""
from pathlib import Path
import subprocess
import sys
import tempfile
from xml.etree import ElementTree as ET
import re
import struct


def check(folder, two, three, inputs):
    def call(args, out, ok=True):
        r = subprocess.run([*args,'--out',out],capture_output=True)
        assert (r.returncode == 0) == ok, (r.args,r.stderr)
        if not ok:
            assert not out.with_suffix('.vtu').exists()
    assert int(1/(1/93))==92
    for dim,app in [(2,two),(3,three)]:
        # Keep the entire surface strictly inside the same unit-length X interval.
        geometry = ['--geometry',inputs/'square.xy'] if dim==2 else ['--surface',inputs/'wall.vtu']
        domain = ['0','0','1','1'] if dim==2 else ['-.5','-1','-1','.5','1','1']
        count = ['93','9'] if dim==2 else ['93','5','7']
        widths = [str(1/93),'0.1111111111111111'] if dim==2 else [str(1/93),'.4',str(2/7)]
        if dim==2:
            geometry.extend(['--seed','.01','.01'])
        args = [app,*geometry,'--level','1','--domain',*domain]
        for opt,values,n in [('--root-count',count,93),('--root',widths,92)]:
            prefix=folder/f'case{dim}{n}'
            call([*args,opt,*values],prefix)
            data=prefix.with_suffix('.vtu').read_bytes()
            size=int(re.search(rb'NumberOfCells="([0-9]+)"',data)[1])
            assert size==n*(9 if dim==2 else 35),size
        for x in ['0','-1','2.5','nan','4294967296','999999999999999999999']:
            call([*args,'--root-count',x,*count[1:]],folder/'bad',False)
        for both in [['--root-count',*count,'--root',*widths],['--root',*widths,'--root-count',*count]]:
            call([*args,*both],folder/'bad',False)

    # Motion, periodic axes and OverSet should agree with exactly representable spacing.
    poses=folder/'poses.txt'
    for app,flag,filename,dims in [(two,'--geometry','square.xy',2),(two,'--overset-block','overset2d.xy',2),
                                   (three,'--surface','wall.vtu',3),(three,'--overset-config','blocks.json',3)]:
        poses.write_text('0 0'+' 0'*dims+'\n1 0 .04'+' 0'*(dims-1)+'\n')
        opts=[app,flag,inputs/filename,'--domain',*(['-2']*dims),*(['2']*dims),'--seed',*(['1.8']*dims),
              '--periodic','x','--level','5','--motion',poses,'--adaptive-motion']
        for key,value in [('root','1'),('root-count','4')]:
            out=folder/(filename+key)
            call([*opts,'--'+key,*([value]*dims)],out)
            assert len(ET.parse(out/'motion.pvd').findall('.//DataSet'))==2
        for n in [0,1]:
            for suffix in ['.vtu','_periodic.csv']:
                file=f'frame_{n}'+suffix
                assert (folder/(filename+'root')/file).read_bytes()==(folder/(filename+'root-count')/file).read_bytes()

        # Root widths follow actual tiling, including the OverSet end roots.
        domain=['-2.125']+['-2']*(dims-1)+['2.125']+['2']*(dims-1)
        common=[app,flag,inputs/filename,'--domain',*domain,'--seed',*(['1.8']*dims),
                '--root',*(['1']*dims)]
        threshold=(1.125 if filename=='blocks.json' else 1.0625)/16
        bits,=struct.unpack('<Q',struct.pack('<d',threshold))
        below,=struct.unpack('<d',struct.pack('<Q',bits-1))
        for target,level in [(threshold,5),(below,6)]:
            src=folder/(filename+str(level)+'-manual')
            dst=folder/(filename+str(level)+'-auto')
            call([*common,'--level',str(level)],src)
            call([*common,'--finest-edge',str(target)],dst)
            assert Path(str(src)+'.vtu').read_bytes()==Path(str(dst)+'.vtu').read_bytes()
        for bad in [['--level','4','--finest-edge','.125'],['--finest-edge','.125','--level','4'],
                    ['--finest-edge','0'],['--finest-edge','-1'],['--finest-edge','1.e-50']]:
            call([*common,*bad],folder/'invalid-edge',False)


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        check(Path(tmp),sys.argv[1],sys.argv[2],Path(sys.argv[3]))
