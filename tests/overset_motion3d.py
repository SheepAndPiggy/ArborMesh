"""Native GPU motion, optional DMH and paired full-search check."""
import csv
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET


def run(folder):
    app, benchmark, example, sdk = sys.argv[1:]
    subprocess.run([sys.executable, example, folder, '--steps', '8'], check=True)
    subprocess.run([benchmark, folder, '5', '1'], check=True)
    args = [app, '--overset-block', folder/'wall.vtu', folder/'volume.vtu', folder/'top.vtu',
            '--motion', folder/'poses.txt', '--pivot', '.25', '0', '0',
            '--domain', '-1', '-1', '-1', '2', '1', '1', '--seed', '-.9', '-.9', '-.9',
            '--root', '.5', '.5', '.5', '--level', '5', '--cut-layers', '2', '--export-every', '3']
    for mode in ['fixed', 'local']:
        cmd = args + (['--adaptive-motion'] if mode == 'local' else [])
        base = folder/(mode+'-bare')
        out = folder/mode
        extra = folder/(mode+'-dmh')
        subprocess.run([*cmd, '--out', base], check=True)
        subprocess.run([*cmd, '--out', out, '--donors', *(['--dmh-out', extra] if sdk == '1' else [])],
                       check=True)
        frames = ET.parse(out/'motion.pvd').findall('.//DataSet')
        assert [float(f.get('timestep')) for f in frames] == [0, .375, .75, 1]
        for f in frames:
            path = out/f.get('file')
            data = path.read_bytes()
            assert data == (base/path.name).read_bytes()
            cells = int(re.search(rb'NumberOfCells="(\d+)"', data[:512])[1])
            pairs = set()
            with (out/(path.stem+'_donors.csv')).open() as src:
                records = csv.reader(src)
                assert next(records) == ['receiver', 'side', 'donor']
                for row in records:
                    r, s, d = map(int, row)
                    assert r != d and 0 <= r < cells and 0 <= d < cells and 0 <= s < 6
                    assert (r,s,d) not in pairs
                    pairs.add((r,s,d))
            assert pairs
            if sdk == '1':
                assert (extra/path.stem/'mesh.dmh').stat().st_size > 0
        for ext in ('.vtu', '_donors.csv'):
            assert (out/('frame_0'+ext)).read_bytes() == (out/('frame_8'+ext)).read_bytes()
        sized = folder/(mode+'-sized')
        subprocess.run([*cmd,'--feature-size','--gradation','1.5','--out',sized],check=True)
        data = (sized/'frame_0.vtu').read_bytes()
        assert data == (sized/'frame_8.vtu').read_bytes()
        cells = int(re.search(rb'NumberOfCells="(\d+)"', data[:512])[1])
        start = data.index(b'_',data.index(b'<AppendedData'))+1
        pos = start+int(re.search(rb'Name="target_size"[^>]*offset="(\d+)"',data[:start])[1])
        assert struct.unpack_from('<Q',data,pos)[0] == cells*8
        sizes = struct.unpack_from(f'<{cells}d',data,pos+8)
        assert .5/16 <= min(sizes) < max(sizes) <= .5


with tempfile.TemporaryDirectory() as directory:
    run(Path(directory))
