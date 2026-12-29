"""Check that the normal executable, VTU layout and motion do not depend on the SDK."""
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path


def test(work):
    app, examples, enabled = sys.argv[1:]
    examples = Path(examples)
    standalone = shutil.copy2(app, work/'arbormesh3d')
    common = '--domain -3 -2 -2 3 2 2 --root 1 1 1 --level 5 --seed -2.8 1.8 1.8'.split()

    def run(binary, args, name, *more, ok=True):
        p = subprocess.run([binary, *args, *common, '--out', work/name, *more], capture_output=True)
        if ok != (p.returncode == 0):
            raise RuntimeError(str(p.args) + p.stderr.decode())
        return p

    for mode, args in [('ibm', ['--surface', examples/'wall.vtu']),
                       ('overset', ['--overset-config', examples/'blocks.json',
                                    '--co-resident-extra-level', '2'])]:
        run(standalone, args, mode)
        if mode == 'overset':
            run(standalone, args, 'native', '--donors')
            assert (work/'native.vtu').read_bytes() == (work/'overset.vtu').read_bytes()
            lines = (work/'native_donors.csv').read_text().splitlines()
            assert lines[0] == 'receiver,side,donor' and len(lines) > 1
        failed = run(standalone, args, mode+'-bad', '--dmh', ok=False)
        assert b'Foundation' in failed.stderr
        if enabled == '0':
            run(app, args, mode+'-bad', '--dmh-out', work/'absent', ok=False)
            continue
        directory = work/(mode+'-extra')
        run(app, args, mode+'-dual', '--dmh-out', directory)
        assert (work/(mode+'.vtu')).read_bytes() == (work/(mode+'-dual.vtu')).read_bytes()
        assert list(directory.iterdir()) == [directory/'mesh.dmh']
        assert (directory/'mesh.dmh').stat().st_size > 0
        run(app, args, mode+'-old', '--dmh')
        assert (work/(mode+'-old')/'FluidZone.vtu').exists()
        assert (work/(mode+'-old')/'mesh.dmh').exists()
        run(app, args, mode+'-bad', '--dmh-out', directory, ok=False)

    for typ, pair in [('ibm', ['--surface', examples/'wall.vtu']),
                      ('overset', ['--overset-config', examples/'blocks.json'])]:
        output = 'two-'+typ
        args = pair*2 + ['--body-motion', examples/'two-bodies.txt', '--adaptive-motion']
        run(standalone,args,output,'--level','4')
        frames = [(work/output/f'frame_{i}.vtu').read_bytes() for i in range(5)]
        assert frames[0] == frames[2] == frames[4] and frames[1] != frames[3]
        run(app,pair,'wrong-count','--body-motion',examples/'two-bodies.txt',ok=False)
        run(app,args,'global-axis','--pivot','1','2','3',ok=False)

    poses = work/'poses.txt'
    poses.write_text('0 0 0 0 0\n1 5 0 0 0\n')
    args = ['--surface', examples/'wall.vtu', '--motion', poses]
    run(standalone, args, 'frames')
    if enabled == '1':
        shell = ['--overset-config', examples/'blocks.json',
                 '--box', '.8','-.35','-.35','.9','.35','.35','5','surface']
        run(app,shell,'no-repair','--dmh',ok=False)
        assert not (work/'no-repair'/'mesh.dmh').exists()
        run(app,shell,'native-local','--donors')
        run(app,shell,'dual-local','--donors','--dmh-out',work/'extra-local','--repair-overlap-local')
        assert (work/'extra-local'/'mesh.dmh').stat().st_size>0
        for suffix in ('.vtu','_donors.csv'):
            assert (work/('native-local'+suffix)).read_bytes()==(work/('dual-local'+suffix)).read_bytes()
        run(app,shell,'ambiguous','--dmh','--repair-overlap','--repair-overlap-local',ok=False)
        run(app,shell,'not-dmh','--repair-overlap-local',ok=False)
        run(app,args,'not-over','--dmh-out',work/'no-over','--repair-overlap-local',ok=False)
        # One local level cannot fit an arbitrarily fine receiver grid.
        fine=[*shell[:-2],'7','surface']
        rejected=run(app,fine,'still-over','--level','7','--dmh','--repair-overlap-local',ok=False)
        assert b'128 receiver-face limit' in rejected.stderr
        assert not list((work/'still-over').iterdir())
        run(app,shell[:2],'no-change','--dmh-out',work/'already-fits','--repair-overlap-local')
        assert (work/'already-fits'/'mesh.dmh').stat().st_size>0
        run(app, args, 'dual', '--dmh-out', work/'extra')
        for i in range(2):
            assert (work/'extra'/f'frame_{i}'/'mesh.dmh').stat().st_size > 0
            assert (work/'frames'/f'frame_{i}.vtu').read_bytes() == (work/'dual'/f'frame_{i}.vtu').read_bytes()
        # The SDK cannot represent this fan-in. The complete native
        # sequence must still be readable, and the process must report failure.
        overloaded = ['--overset-config', examples/'blocks.json', '--motion', poses, '--adaptive-motion']
        failure = run(app, overloaded, 'overloaded', '--level', '6', '--dmh-out', work/'limit', ok=False)
        assert b'128 receiver-face limit' in failure.stderr
        frames = ET.parse(work/'overloaded'/'motion.pvd').findall('.//DataSet')
        assert len(frames) == 2
        assert all((work/'overloaded'/frame.get('file')).exists() for frame in frames)


with tempfile.TemporaryDirectory() as directory:
    test(Path(directory))
