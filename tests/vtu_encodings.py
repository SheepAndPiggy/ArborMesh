"""Build independent VTK XML packets and compare the public surface and volume paths."""
import base64
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
import zlib


app, examples, has_zlib, generate = sys.argv[1:]


def fixture(folder, name, mode, endian='<', header='I', compressed=False, extra=0):
    xml = ET.parse(Path(examples)/(name+'.vtu')).getroot()
    xml.set('byte_order', 'LittleEndian' if endian == '<' else 'BigEndian')
    xml.set('header_type', 'UInt32' if header == 'I' else 'UInt64')
    if extra:
        xml.find('.//Piece').set('NumberOfPoints',str(8+extra))
        xml.find('.//Points/DataArray').text += ' 1 2 3'*extra
    if name == 'wall':
        cells = ET.SubElement(xml.find('.//Piece'), 'CellData')
        for field, typ, start in [('region_ids','UInt32',2**31), ('source_face_ids','UInt64',2**63)]:
            array = ET.SubElement(cells, 'DataArray', Name=field, type=typ, format='ascii')
            array.text = ' '.join(str(start+i) for i in range(6))
    payload = bytearray()
    if compressed:
        xml.set('compressor','vtkZLibDataCompressor')
    for array in xml.iter('DataArray'):
        if mode == 'ascii':
            continue
        code = {'Float64':'d', 'Int32':'i', 'UInt8':'B', 'UInt32':'I', 'UInt64':'Q'}[array.get('type')]
        nums = list(map(float if code=='d' else int, array.text.split()))
        data = struct.pack(endian+code*len(nums), *nums)
        if compressed:
            size = 65539 if extra else 32
            blocks = [zlib.compress(data[i:i+size]) for i in range(0,len(data),size)]
            sizes = [len(blocks),size,len(data)%size,*map(len,blocks)]
            prefix = struct.pack(endian+header*len(sizes),*sizes)
            body = b''.join(blocks)
            # VTK pads the compressed header and compressed data separately.
            packet = prefix+body if mode=='raw' else base64.b64encode(prefix)+base64.b64encode(body)
        else:
            packet = struct.pack(endian+header, len(data))+data
            if mode!='raw':
                packet = base64.b64encode(packet)
        if mode == 'inline':
            packet = packet.decode('ascii')
            array.set('format','binary')
            array.text = '\n  '+packet[:11]+'\n '+packet[11:]+'\n'
        else:
            array.set('format','appended')
            array.set('offset',str(len(payload)))
            array.text = None
            payload += packet
    if payload:
        encoding = 'raw' if mode=='raw' else 'base64'
        ET.SubElement(xml,'AppendedData',encoding=encoding).text = '\n  _PACKETS\n'
    path = folder/(name+'.vtu')
    path.write_bytes(ET.tostring(xml).replace(b'PACKETS',payload))
    return path


def surface(path, ok=True):
    p = subprocess.run([app,'--check-surface',path,'--require-closed'], capture_output=True)
    assert (p.returncode == 0) == ok, (p.stdout,p.stderr)
    if not ok:
        assert b'VtuReader' in p.stderr
        return p.stderr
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
    if generate == '1':
        reference = volume(root,originals,'ascii')
    for compressed in (False,True):
        if compressed and has_zlib=='0':
            path = fixture(root,'wall','inline',compressed=True)
            assert b'zlib' in surface(path,False).lower()
            continue
        for mode in ('inline','appended','raw'):
            for endian in ('<','>'):
                for header in ('I','Q'):
                    assert surface(fixture(root,'wall',mode,endian,header,compressed)) == report
            if generate == '1':
                files = [fixture(root,name,mode,'>','Q',compressed) for name in names]
                assert volume(root,files,mode+str(compressed)) == reference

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

    if has_zlib=='1':
        # A block boundary inside a double, crossing two 64 KiB output chunks.
        expected = surface(fixture(root,'wall','ascii',extra=5500))
        assert surface(fixture(root,'wall','appended','>','Q',True,extra=5500)) == expected
        path = fixture(root,'wall','inline',compressed=True)
        xml = ET.parse(path)
        points = xml.find('.//Points/DataArray')
        block = zlib.compress(bytes(24))
        for count,size,last,packed,data in [(2**32-1,32,24,20,block),
                                            (1,32,33,len(block),block),
                                            (1,32,25,len(block),block),
                                            (1,32,24,len(block)+1,block),
                                            (1,32,24,len(block),block[:-1]+b'!')]:
            header = struct.pack('<4I',count,size,last,packed)
            points.text = base64.b64encode(header+data).decode('ascii')
            xml.write(path)
            assert b'zlib' in surface(path,False).lower()
