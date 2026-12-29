"""VTK XML inline payloads must round-trip to exactly the original raw packets."""
import base64
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET


app,wall = sys.argv[1:]


def compare(raw,inline):
    doc,data = raw.read_bytes().split(b'<AppendedData encoding="raw">\n_',1)
    ref = ET.fromstring(doc+b'</VTKFile>')
    text = ET.parse(inline)
    assert text.find('AppendedData') is None
    assert ref.find('.//Piece').attrib == text.find('.//Piece').attrib
    original = list(ref.iter('DataArray'))
    written = list(text.iter('DataArray'))
    assert len(original)==len(written)>0
    for a,b in zip(original,written):
        assert a.attrib.pop('format')=='appended' and b.attrib.pop('format')=='binary'
        offset=int(a.attrib.pop('offset'))
        assert a.attrib==b.attrib
        n=struct.unpack_from('<Q',data,offset)[0]
        assert base64.b64decode(b.text.strip(),validate=True)==data[offset:offset+8+n]


with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    common=[app,'--surface',wall,'--domain','-2','-2','-2','2','2','2',
            '--root-count','4','4','4','--level','6']
    seed=['--seed','-1.9','-1.9','-.9']
    poses=root/'poses.txt'
    poses.write_text('0 0 0 0 0\n1 19 .1 -.1 0\n')
    for index,args in enumerate(([],seed,[*seed,'--motion',poses,'--adaptive-motion','--feature-size'])):
        a,b=root/f'raw{index}',root/f'inline{index}'
        subprocess.run([*common,*args,'--out',a],check=True,stdout=subprocess.DEVNULL)
        subprocess.run([*common,*args,'--inline-vtu','--out',b],check=True,stdout=subprocess.DEVNULL)
        if index==2:
            assert (a/'motion.pvd').read_bytes()==(b/'motion.pvd').read_bytes()
            for i in range(2):
                compare(a/f'frame_{i}.vtu',b/f'frame_{i}.vtu')
        else:
            compare(a.with_suffix('.vtu'),b.with_suffix('.vtu'))
    invalid=subprocess.run([*common,*seed,'--inline-vtu','--no-full','--parts',
                            '--out',root/'bad'],capture_output=True)
    assert invalid.returncode and b'--inline-vtu' in invalid.stderr
