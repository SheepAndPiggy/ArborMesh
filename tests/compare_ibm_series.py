"""Compare a serial or partitioned ArborMesh reference with PVTU/PVD partitions."""
import argparse
import base64
from pathlib import Path
import struct
from xml.etree import ElementTree as ET
import numpy as np


def arrays(file):
    data = file.read_bytes()
    marker = b'<AppendedData encoding="raw">\n_'
    if marker in data:
        header, block = data.split(marker, 1)
        xml = ET.fromstring(header+b'</VTKFile>')
    else:
        block = b''
        xml = ET.fromstring(data)
    if xml.get('byte_order')!='LittleEndian' or xml.get('header_type')!='UInt64':
        raise ValueError(f'{file} requires an ArborMesh little-endian UInt64 header')
    result = {}
    for a in xml.iter('DataArray'):
        if a.get('format')=='binary':
            packet = base64.b64decode(a.text.strip(),validate=True)
        else:
            packet = memoryview(block)[int(a.get('offset')):]
        length, = struct.unpack_from('<Q',packet)
        if length>len(packet)-8:
            raise ValueError(f'{file} truncated packet')
        dtype = {'UInt8':'u1','Int32':'<i4','Int64':'<i8','Float64':'<f8'}[a.get('type')]
        result[a.get('Name')] = np.frombuffer(packet[8:8+length],dtype=dtype)
    cell_count = int(xml.find('.//Piece').get('NumberOfCells'))
    ids = result.pop('connectivity').reshape((cell_count,8))
    points = result.pop('Points').reshape((-1,3))
    ends = result.pop('offsets')
    if (ids<0).any() or (ids>=len(points)).any() or not np.array_equal(ends,8*np.arange(1,cell_count+1)):
        raise ValueError(f'{file} invalid HEX8 connectivity')
    result['corners'] = points[ids]
    return result


def series(pvd):
    result = {}
    for e in ET.parse(pvd).iter('DataSet'):
        time = float(e.get('timestep'))
        if not np.isfinite(time) or (result and time<=next(reversed(result))):
            raise ValueError(f'{pvd} expected strictly increasing times')
        result[time] = pvd.parent/e.get('file')
    return result


def compare(ref,actual,by_position=False):
    original = series(ref)
    computed = series(actual)
    if not original or original.keys()!=computed.keys():
        raise ValueError('time steps differ or missing')
    total = 0
    for time,file in computed.items():
        source = original[time]
        if source.suffix=='.pvtu':
            pieces = [arrays(source.parent/p.get('Source')) for p in ET.parse(source).iter('Piece')]
            if not pieces:
                raise ValueError(f'{source} empty reference partition list')
            expected = {k:np.concatenate([p[k] for p in pieces]) for k in pieces[0]}
        else:
            expected = arrays(source)
        if by_position:
            # Disjoint root windows have independent Morton sequences.
            # A non-overlapping leaf tiling has unique minimum corners.
            index = {tuple(x):i for i,x in enumerate(expected['corners'].min(axis=1))}
            if len(index)!=len(expected['types']):
                raise ValueError('duplicate reference leaf')
        start = 0
        for piece in ET.parse(file).iter('Piece'):
            part = arrays(file.parent/piece.get('Source'))
            end = start+len(part['types'])
            selection = slice(start,end)
            if by_position:
                selection = [index.pop(tuple(x), -1) for x in part['corners'].min(axis=1)]
                if -1 in selection:
                    raise ValueError(f'{file} missing or duplicate leaf at t={time}')
            for name in ('types','level','surface','zone','corners'):
                if not np.array_equal(part[name],expected[name][selection]):
                    raise ValueError(f'{file} {piece.get("Source")} {name} differs at t={time}')
            start = end
        if not start or start!=len(expected['types']):
            raise ValueError(f'{file} incorrect partition total')
        total += start
    print(len(computed),'frames and',total,'cells checked')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference',type=Path)
    parser.add_argument('partitions',type=Path)
    parser.add_argument('--by-position',action='store_true',help='match disjoint regions by minimum corner')
    args=parser.parse_args()
    compare(args.reference,args.partitions,args.by_position)
