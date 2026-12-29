"""Build independent VTK XML packets and compare the public surface and volume paths."""
import base64
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET


app, examples = sys.argv[1:]


def fixture(folder, name, mode, endian='<', header='I'):
    xml = ET.parse(Path(examples)/(name+'.vtu')).getroot()
    xml.set('byte_order', 'LittleEndian' if endian == '<' else 'BigEndian')
    xml.set('header_type', 'UInt32' if header == 'I' else 'UInt64')
    if name == 'wall':
        cells = ET.SubElement(xml.find('.//Piece'), 'CellData')
        for field, typ, start in [('region_ids','UInt32',2**31), ('source_face_ids','UInt64',2**63)]:
            array = ET.SubElement(cells, 'DataArray', Name=field, type=typ, format='ascii')
            array.text = ' '.join(str(start+i) for i in range(6))
    payload = ''
    for array in xml.iter('DataArray'):
        if mode == 'ascii':
            continue
        code = {'Float64':'d', 'Int32':'i', 'UInt8':'B', 'UInt32':'I', 'UInt64':'Q'}[array.get('type')]
        nums = list(map(float if code=='d' else int, array.text.split()))
        data = struct.pack(endian+code*len(nums), *nums)
        size = struct.pack(endian+header, len(data))
        packet = base64.b64encode(size+data).decode('ascii')
        if mode == 'inline':
            array.set('format','binary')
            array.text = '\n  '+packet[:11]+'\n '+packet[11:]+'\n'
        else:
            array.set('format','appended')
            array.set('offset',str(len(payload)))
            array.text = None
            payload += packet
    if payload:
        ET.SubElement(xml,'AppendedData',encoding='base64').text = '\n  _'+payload+'\n'
    path = folder/(name+'.vtu')
    ET.ElementTree(xml).write(path)
    return path


def surface(path, ok=True):
    p = subprocess.run([app,'--check-surface',path,'--require-closed'], capture_output=True)
    assert (p.returncode == 0) == ok, (p.stdout,p.stderr)
    if not ok:
        assert b'VtuReader' in p.stderr
    return p.stdout


def volume(folder, files, stem):
    subprocess.run([app,'--overset-block',*files,'--domain','-3','-2','-2','3','2','2',
                    '--root','1','1','1','--level','5','--seed','-2.8','1.8','1.8',
                    '--donors','--out',folder/stem], check=True, stdout=subprocess.DEVNULL)
    return [(folder/(stem+suffix)).read_bytes() for suffix in ('.vtu','_donors.csv')]


with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    names = ['wall','near-wall','top']
    originals = [fixture(root,name,'ascii') for name in names]
    report = surface(originals[0])
    assert b'source_face_id=9223372036854775808' in report
    reference = volume(root,originals,'ascii')
    for mode in ('inline','appended'):
        for endian in ('<','>'):
            for header in ('I','Q'):
                assert surface(fixture(root,'wall',mode,endian,header)) == report
        files = [fixture(root,name,mode,'>','Q') for name in names]
        assert volume(root,files,mode) == reference

    path = fixture(root,'wall','inline')
    xml = ET.parse(path)
    points = xml.find('.//Points/DataArray')
    good = points.text.strip()
    for bad in ('*'+good[1:], good[:-1], '===='+good, good+'AAAA', 'AAAA', 'AQAAAABC'):
        points.text = bad
        xml.write(path)
        surface(path,False)
    path = fixture(root,'wall','appended')
    xml = ET.parse(path)
    second = xml.find('.//Cells/DataArray')
    second.set('offset',str(int(second.get('offset'))-4))
    xml.write(path)
    surface(path,False)
