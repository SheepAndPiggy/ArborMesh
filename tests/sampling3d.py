"""CLI coverage for IBM bands, probe feedback and posed-wall VTP series."""
from pathlib import Path
from xml.etree import ElementTree as ET
import math
import csv
import struct
import subprocess
import sys
import tempfile

from motion3d import frame
from surface_output3d import read
from deforming_motion import deform_wall


def verify_contacts(mesh, wall):
    # Compare with the full moving surface independently of triangle ordering.
    grid = frame(mesh)
    points = list(struct.iter_unpack('<ddd',grid[b'Points']))
    cells = list(struct.iter_unpack('<8i',grid[b'connectivity']))
    seen = set()
    moments = [[0.]*4 for _ in wall['area']]
    with mesh.with_name(mesh.stem+'_cut_faces.csv').open() as f:
        for row in csv.DictReader(f):
            i,j = int(row['cell']),int(row['input_face_id'])
            assert (i,j) not in seen and grid[b'surface'][i]
            seen.add((i,j))
            for key in ('body_id','region_ids','source_face_ids'):
                assert int(row[key]) == wall[key][j]
            area = float(row['area'])
            assert area >= 0
            if not area:
                assert not any(row[a] for a in ('cx','cy','cz'))
                continue
            moments[j][0] += area
            for k,a in enumerate(('cx','cy','cz')):
                x = float(row[a])
                assert points[cells[i][0]][k]-1e-13 <= x <= points[cells[i][6]][k]+1e-13
                moments[j][k+1] += x*area
    assert {i for i,j in seen} == {i for i,hit in enumerate(grid[b'surface']) if hit}
    for j,area in enumerate(wall['area']):
        corners = [wall['Points'][i] for i in wall['connectivity'][3*j:3*j+3]]
        assert abs(moments[j][0]-area)<2e-13
        for k,axis in enumerate(zip(*corners)):
            assert abs(moments[j][k+1]-area*sum(axis)/3)<2e-13
    return seen


def verify_samples(mesh, surface, samples):
    _, wall = read(surface)
    _, probes = read(samples)
    levels = frame(mesh)[b'level']
    for i, q in enumerate(probes['Points']):
        assert probes['valid'][i] and probes['sample_id'][i] == i
        face = probes['input_face_id'][i]
        assert probes['body_id'][i] == wall['body_id'][face]
        for key in ('region_ids', 'source_face_ids'):
            assert probes[key][i] == wall[key][face]
        corners = [wall['Points'][j] for j in wall['connectivity'][3*face:3*face+3]]
        weights = probes['weights'][i]
        foot = tuple(sum(w*x for w, x in zip(weights, axis)) for axis in zip(*corners))
        assert abs(sum(weights)-1) < 1e-13
        assert math.dist(foot, probes['closest_point'][i]) < 1e-13
        assert abs(math.dist(foot, q)-probes['distance'][i]) < 1e-13
        assert math.dist(probes['face_normal'][i], wall['face_normal'][face]) < 1e-13
        leaf = probes['leaf'][i]
        if leaf != 2**32-1:
            assert levels[leaf] == probes['level'][i]
            assert probes['max_edge'][i] == 2.**(1-levels[leaf])
        else:
            assert probes['target_status'][i] == 2
    verify_contacts(mesh,wall)
    return wall, probes


def series(folder, saved):
    files = []
    for stem in ('motion', 'surface', 'samples'):
        entries = ET.parse(folder/(stem+'.pvd')).findall('.//DataSet')
        assert [float(e.get('timestep')) for e in entries] == saved
        files.append([folder/e.get('file') for e in entries])
    return [verify_samples(*paths) for paths in zip(*files)]


def cli(app, examples, folder):
    samples = folder/'sites.txt'
    samples.write_text('# Coordinates [level [maximum edge]]\n'
                       '0 0 .2\n.45 .02 .035 5\n2.55 1.621 .75 5\n-2.65 1.7 .45 0 .0625 # physical\n'
                       '3.5 0 0 4\n2.7 -.3 -.15 8\n')
    wall = examples/'wall.vtu'
    common = '--seed -2.8 1.8 1.8 --domain -3 -2 -2 3 2 2 --root 1 1 1 --level 5 --cut-layers 1'.split()
    diagnostic = ['--sample-points', samples, '--surface-frames', '--cut-faces']
    band = '--distance-band .1 .28 5'.split()
    field = '--feature-size --gradation 1.6'.split()

    def run(stem, *opts, ok=True):
        result = subprocess.run([app, '--surface', wall, *common, '--out', folder/stem, *opts],
                                capture_output=True)
        assert (result.returncode == 0) == ok, (result.args, result.stderr)
        return result.stdout

    run('base', *field)
    previous = (folder/'base.vtu').read_bytes()
    pure = folder/'pure.txt'
    pure.write_text('0 .4 .3\n')
    run('pure', *field, '--surface-frames', '--sample-points', pure)
    assert (folder/'pure.vtu').read_bytes() == previous
    _, default = read(folder/'pure_surface.vtp')
    assert default['region_ids'] == [0]*12
    assert default['source_face_ids'] == [i//2 for i in range(12)]

    # Six original quads, repeated and full-width IDs. Never infer a group
    # from spatial order, triangle index, or uniqueness of source IDs.
    tagged = folder/'tagged-input.vtu'
    regions = [7, 99, 7, 4, 0, 2**32-1]
    sources = [2**63+1, 12, 12, 2**54+3, 2**64-1, 4]
    data = ET.parse(wall)
    tags = ET.SubElement(data.find('.//Piece'), 'CellData')
    for name, typ, values in [('region_ids','UInt32',regions), ('source_face_ids','UInt64',sources)]:
        ET.SubElement(tags,'DataArray',Name=name,type=typ,format='ascii').text=' '.join(map(str,values))
    data.write(tagged)
    wall = tagged
    run('tagged', *field, '--surface-frames', '--sample-points', pure)
    assert (folder/'tagged.vtu').read_bytes() == previous
    _, labels = read(folder/'tagged_surface.vtp')
    assert labels['region_ids'] == [v for v in regions for _ in range(2)]
    assert labels['source_face_ids'] == [v for v in sources for _ in range(2)]
    run('contacts', '--cut-faces')
    contacts = verify_contacts(folder/'contacts.vtu',labels)
    by_cell = {}
    for i, j in contacts:
        by_cell.setdefault(i,set()).add(labels['region_ids'][j])
    assert max(map(len,by_cell.values())) >= 3
    protected = (folder/'contacts_cut_faces.csv').read_bytes()
    run('contacts','--cut-faces',ok=False)
    assert (folder/'contacts_cut_faces.csv').read_bytes() == protected
    run('compact','--cut-faces','--no-full','--parts',ok=False)
    run('over','--cut-faces','--near-wall',examples/'near-wall.vtu',
        '--near-wall-top',examples/'top.vtu',ok=False)
    run('probes-only', '--sample-points', pure)
    assert read(folder/'probes-only_samples.vtp')[1]['region_ids'] == [4]
    run('invalid-seed', '--seed', '.35', '.1', '.1', *diagnostic, ok=False)
    assert not (folder/'invalid-seed_surface.vtp').exists()
    out = run('cap', *field, *diagnostic, *band, '--leaf-budget', '1')
    assert b'budget exceeded yes' in out and (folder/'cap.vtu').read_bytes() == previous
    assert read(folder/'cap_samples.vtp')[1]['target_status'][2] == 5
    out = run('refined', *field, *diagnostic, *band)
    assert b'unmet points 2, unmet band leaves 0' in out
    body, points = verify_samples(*(folder/('refined'+s) for s in ('.vtu', '_surface.vtp', '_samples.vtp')))
    assert body['displacement'] == [(0, 0, 0)]*8
    assert points['side'][:2] == [-1, 1]
    assert points['requested_level'] == [0, 5, 5, 5, 4, 8]
    assert points['target_status'] == [1, 0, 0, 0, 2, 4]
    assert points['level'] == [5, 5, 5, 5, 0, 5]

    # Independent analytic cube shell on the actual VTU cell bounds.
    mesh = frame(folder/'refined.vtu')
    coords = list(struct.iter_unpack('<ddd', mesh[b'Points']))
    for i, ids in enumerate(struct.iter_unpack('<8i', mesh[b'connectivity'])):
        bounds = [(min(col), max(col)) for col in zip(*(coords[j] for j in ids))]
        interior = min(min(a+.35, .35-b) for a,b in bounds)
        exterior2 = sum(max(0, -.35-b, a-.35)**2 for a,b in bounds)
        if (interior <= .1 if interior>0 else exterior2 <= .28**2):
            assert mesh[b'level'][i] == 5
        assert bool(mesh[b'surface'][i]) == (interior<=0 and exterior2==0)
        assert bool(mesh[b'surface'][i]) == (mesh[b'zone'][i]==1)

    _, manifest = deform_wall(folder, wall)
    fixed = ['--deform', manifest, '--export-every', '3']
    run('plain', *fixed)
    run('assess', *fixed, *diagnostic, *band)
    result = series(folder/'assess', [0, .7, 1])
    for surface, _ in result:
        assert surface['region_ids'] == labels['region_ids']
        assert surface['source_face_ids'] == labels['source_face_ids']
    assert result[0][0] == result[2][0] != result[1][0]
    assert result[0][1]['target_status'][2] == 6
    for path in (folder/'plain').iterdir():
        assert path.read_bytes() == (folder/'assess'/path.name).read_bytes()

    two = ['--surface', examples/'wall.vtu', '--body-motion', examples/'two-bodies.txt', '--adaptive-motion',
           '--export-every', '3', '--body-band', '1', '.12', '.28', '5', *diagnostic]
    run('pair', *two)
    result = series(folder/'pair', [0, .75, 1])
    assert result[0] == result[-1] != result[1]
    assert result[0][0]['body_id'] == [0]*12+[1]*12
    for surface, _ in result:
        for key in ('region_ids', 'source_face_ids'):
            assert surface[key] == labels[key]+default[key]
    assert result[0][1]['target_status'][2] == 0
    run('adaptive', *fixed, '--adaptive-motion', *field, *diagnostic, *band)
    result = series(folder/'adaptive', [0, .7, 1])
    assert all(x['target_status'][2] == 0 for _, x in result)
    assert result[0] == result[-1] != result[1]

    for args in (['--body-band', '1', '0', '.1', '3'], ['--leaf-budget', '8'],
                 ['--distance-band', '-.1', '.2', '3'], ['--sample-points', folder/'absent'],
                 ['--near-wall', examples/'near-wall.vtu', '--near-wall-top', examples/'top.vtu', *band],
                 [*field, '--medial-points', folder/'bad_samples.vtp', *diagnostic]):
        run('bad', *args, ok=False)
    for bad in ('# empty', '1 2', '0 1 2 -1', '0 0 0 4.5', '1 2 3 2 -3', '1 2 3 4 5 6', '1 nan 0', '1 0 0a'):
        pure.write_text(bad)
        run('bad', '--sample-points', pure, ok=False)
    assert not (folder/'bad.vtu').exists()
    run('base', '--sample-points', folder/'base.vtu', ok=False)
    assert (folder/'base.vtu').read_bytes() == previous

    # Keep the reference connectivity when the flatter member of a pair
    # changes during deformation. Only the two conflicted quads are eligible.
    wall = examples/'quad_seam.vtu'
    data = ET.parse(wall)
    coords = data.find('.//Points/DataArray')
    xyz = list(map(float,coords.text.split()))
    xyz[-1]=.4
    coords.text=' '.join(map(str,xyz))
    shape=folder/'changed.vtu'
    data.write(shape)
    poses=folder/'seam-motion.txt'
    poses.write_text('0 -\n1 changed.vtu\n')
    run('seam','--resolve-quad-diagonals','--adaptive-motion','--deform',poses,
        '--cut-faces','--surface-frames')
    for i in range(2):
        path=folder/'seam'/f'frame_{i}_surface.vtp'
        _, sheet=read(path)
        assert sheet['region_ids']==[10,10,20,20,30,40]
        assert sheet['source_face_ids']==[8,8,8,8,9,9]
        assert sheet['connectivity']==[0,1,2,0,2,3,4,2,1,4,1,0,0,3,4,2,4,3]
        verify_contacts(folder/'seam'/f'frame_{i}.vtu',sheet)
    wall=shape
    run('different','--resolve-quad-diagonals','--surface-frames')
    _, sheet=read(folder/'different_surface.vtp')
    assert sheet['connectivity'][:6]==[1,2,3,1,3,0]


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as directory:
        cli(sys.argv[1], Path(sys.argv[2]), Path(directory))
