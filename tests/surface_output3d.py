"""Read appended arrays independently without a Python VTK dependency."""
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET


def read(path):
    prefix, data = path.read_bytes().split(b'<AppendedData encoding="raw">\n_', 1)
    root = ET.fromstring(prefix + b'</VTKFile>')
    assert root.attrib['type'] == 'PolyData' and root.attrib['header_type'] == 'UInt64'
    order = '<' if root.attrib['byte_order'] == 'LittleEndian' else '>'
    piece = root.find('PolyData/Piece')
    values = {}
    cursor = 0
    for array in piece.iter('DataArray'):
        fields = array.attrib
        assert fields['format'] == 'appended' and int(fields['offset']) == cursor
        length, = struct.unpack_from(order+'Q', data, cursor)
        cursor += 8
        fmt = {'UInt8':'B', 'UInt32':'I', 'UInt64':'Q', 'Int32':'i', 'Int64':'q', 'Float64':'d'}[fields['type']]
        count = int(fields.get('NumberOfComponents', 1))
        entries = struct.iter_unpack(order + str(count) + fmt, data[cursor:cursor+length])
        values[fields['Name']] = [x[0] if count == 1 else x for x in entries]
        cursor += length
    assert data[cursor:] == b'\n</AppendedData>\n</VTKFile>\n'
    return piece.attrib, values


def verify(app, work):
    subprocess.run([app, work], check=True)
    cell, wall = read(work/'wall.vtp')
    assert cell['NumberOfPolys'] == '2' and cell['NumberOfPoints'] == '6'
    assert wall['input_face_id'] == wall['body_id'] == [0, 1]
    assert wall['input_vertex_id'] == [0, 2, 3, 4, 6, 7]
    assert wall['nodal_vector'] == [(i, 2*i, 3*i) for i in wall['input_vertex_id']]
    assert wall['offsets'] == [3, 6] and wall['connectivity'] == list(range(6))
    assert wall['area'] == [.5, .5] and wall['face_normal'] == [(0, 0, 1)]*2
    assert wall['displacement'] == [(.5, 0, .25)]*3 + [(-1, 0, -.25)]*3
    assert wall['Points'][0] == (.5, 0, .25) and wall['Points'][3] == (-1, 0, -.25)
    cell, points = read(work/'samples.vtp')
    assert cell['NumberOfVerts'] == '3' and cell['NumberOfPoints'] == '3'
    assert points['sample_id'] == points['connectivity'] == [0, 1, 2]
    assert points['valid'] == [1, 1, 0] and points['side'] == [1, -1, 0]
    assert points['input_face_id'] == points['body_id'] == [0, 1, 2**32-1]
    assert points['distance'] == [.125, .125, math.inf]
    assert points['weights'][:2] == [(.5, .25, .25)]*2
    assert points['closest_point'][:2] == [(.75, .25, .25), (-.75, .25, -.25)]
    assert 'leaf' not in points
    assert 'region_ids' not in wall and 'source_face_ids' not in points
    _, groups = read(work/'groups.vtp')
    _, group_hits = read(work/'group_hits.vtp')
    assert groups['region_ids'] == [0, 2**32-1]
    assert groups['source_face_ids'] == [2**64-1, 42]
    assert group_hits['valid'] == [1, 1, 0]
    for key in ('region_ids', 'source_face_ids'):
        assert group_hits[key] == groups[key]+[0]
    empty, fields = read(work/'empty.vtp')
    assert empty['NumberOfPoints'] == '0' and not any(fields.values())


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as directory:
        verify(sys.argv[1], Path(directory))
