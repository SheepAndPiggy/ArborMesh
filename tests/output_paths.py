"""Reject aliases before writing even the first output file."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def reject(*args):
    result = subprocess.run(args, capture_output=True)
    assert result.returncode and b'output path' in result.stderr, (args, result.stderr)


two, three, iso, examples = sys.argv[1:]
with tempfile.TemporaryDirectory() as folder:
    path = Path(folder)
    src = path/'body.vtu'
    original = (Path(examples)/'wall.vtu').read_bytes()
    src.write_bytes(original)
    args = [three, '--surface', src, '--domain', '-3','-2','-2','3','2','2',
            '--root','1','1','1','--level','4','--seed','2.7','1','1']
    reject(*args, '--out', path/'body')
    assert src.read_bytes() == original
    os.link(src, path/'a_cut.vtu')
    reject(*args, '--parts', '--out', path/'a')
    assert src.read_bytes() == original and not (path/'a.vtu').exists()
    (path/'b_slice.vtu').symlink_to(src)
    reject(*args, '--slice', '2', '0', '--out', path/'b')
    assert src.read_bytes() == original and not (path/'b.vtu').exists()
    region = path/'region.vtu'
    region.write_bytes(original)
    reject(*args, '--region-mesh', region, '3', 'volume', '--out', path/'region')
    assert region.read_bytes() == original
    alias = path/'alias'
    alias.symlink_to(path, target_is_directory=True)
    # A disabled output is not a collision.
    subprocess.run([*args, '--no-full', '--slice', '2', '0', '--out', path/'body'], check=True)
    assert src.read_bytes() == original and (path/'body_slice.vtu').exists()
    copy = path/'shape.xy'
    shape = (Path(examples)/'square.xy').read_bytes()
    copy.write_bytes(shape)
    args = [two, '--geometry', copy, '--domain','0','0','1','1','--level','4',
            '--seed','.05','.05','--root','.5','.5','--out',path/'c']
    reject(*args, '--medial-axis-csv', copy)
    reject(*args, '--medial-axis-csv', path/'c.vtu')
    reject(*args, '--feature-size', '--medial-axis-csv', path/'same.csv',
           '--size-field-csv', alias/'same.csv')
    assert copy.read_bytes() == shape and not (path/'c.vtu').exists()
    reject(iso, src, path/'a_cut.vtu')
    assert src.read_bytes() == original
