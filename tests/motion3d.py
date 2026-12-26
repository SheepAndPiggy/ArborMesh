"""End-to-end pitch regression, including exported zone arrays and invalid inputs."""
import re
import struct
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path


def frame(path):
    data = path.read_bytes()
    start = data.index(b'_', data.index(b'<AppendedData'))
    offsets = re.findall(rb'Name="(\w+)"[^>]*offset="(\d+)"', data[:start])
    result = {}
    for name, offset in offsets:
        pos = start+1+int(offset)
        size, = struct.unpack_from('<Q', data, pos)
        result[name] = data[pos+8:pos+8+size]
    return result


def main(folder):
    app, benchmark, example, sizing = sys.argv[1:]
    subprocess.run([sys.executable, example, folder, '--steps', '8'], check=True)
    wall, poses = folder/'wing.vtu', folder/'poses.txt'
    subprocess.run([benchmark, wall, poses, '6', '1'], check=True)
    subprocess.run([sizing, wall, '6', '8'], check=True)
    cmd = [app, '--surface', wall, '--motion', poses, '--axis', '0', '0', '2',
           '--pivot', '.25', '0', '0', '--domain', '-1', '-1', '-1', '2', '1', '1',
           '--root', '.5', '.5', '.5', '--level', '6', '--seed', '-.9', '-.9', '-.9',
           '--cut-layers', '2', '--export-every', '3']
    out = folder/'frames'
    subprocess.run([*cmd, '--out', out], check=True)
    series = ET.parse(out/'motion.pvd').findall('.//DataSet')
    assert [float(s.get('timestep')) for s in series] == [0, .375, .75, 1]
    first = frame(out/series[0].get('file'))
    for i, item in enumerate(series):
        curr = frame(out/item.get('file'))
        for name in (b'Points', b'connectivity', b'level'):
            assert curr[name] == first[name]
        zones = curr[b'zone']
        assert set(zones) == {0, 1, 2}
        assert (zones == first[b'zone']) == (i in (0, 3))
        assert curr[b'surface'] == bytes(z == 1 for z in zones)
        assert all(level == 6 for level, z in zip(curr[b'level'], zones) if z == 1)

    adaptive = folder/'adaptive'
    subprocess.run([*cmd, '--adaptive-motion', '--out', adaptive], check=True)
    sizes = [len(frame(adaptive/item.get('file'))[b'zone']) for item in series]
    assert sizes[0] == sizes[-1] and min(sizes) < max(sizes) < len(first[b'zone'])

    def reject(*options):
        result = subprocess.run([*cmd, *options], capture_output=True)
        assert result.returncode != 0 and result.stderr

    reject('--out', out)
    reject('--out', folder/'axis', '--axis', '0', '0', '0')
    for flags in ([], ['--adaptive-motion']):
        path = folder/('size-adaptive' if flags else 'size-fixed')
        subprocess.run([*cmd, *flags, '--out', path, '--feature-size', '--gradation', '1.5'], check=True)
        first_field = frame(path/'frame_0.vtu')
        assert first_field == frame(path/'frame_8.vtu')
        assert first_field[b'target_size'] != frame(path/'frame_6.vtu')[b'target_size']
        targets = list(struct.iter_unpack('<d', first_field[b'target_size']))
        assert len(targets) == len(first_field[b'level'])
        assert all(.5/32 <= h <= .5 for (h,) in targets)
    reject('--out', folder/'seed', '--seed', '0', '0', '0')
    poses.write_text('0 0 0 0 0\n0 10 0 0 0\n')
    reject('--out', folder/'invalid')


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as directory:
        main(Path(directory))
