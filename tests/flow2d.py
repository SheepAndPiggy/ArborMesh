"""Check both resident layouts and attach verification fields for ParaView."""
import csv
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET


def combine(folder):
    for file in folder.glob('*.csv'):
        root = ET.parse(file.with_suffix('.vtu'))
        piece = root.find('.//Piece')
        fields = piece.find('CellData')
        with file.open() as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == int(piece.get('NumberOfCells'))
        assert all(math.isfinite(float(v)) for row in rows for v in row.values())
        assert any(row['error_valid']=='1' for row in rows)
        assert any(row['error_valid']=='0' for row in rows)
        for key in rows[0]:
            a = ET.SubElement(fields, 'DataArray', type='Float64', Name=key, format='ascii')
            a.text = ' '.join(row[key] for row in rows)
        root.write(file.with_name(file.stem+'_flow.vtu'), encoding='utf-8', xml_declaration=True)


if __name__ == '__main__':
    if len(sys.argv)==2:
        combine(Path(sys.argv[1]))
    else:
        app,example = sys.argv[1:]
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([sys.executable,example,tmp,'--steps','16'],check=True)
            for mode in ['samples','fixed']:
                subprocess.run([app,tmp,'6','1',mode],check=True)
                path = Path(tmp)/('flow_errors.csv' if mode=='samples' else 'fixed_errors.csv')
                with path.open() as f:
                    data=list(csv.DictReader(f))
                for case in ('ibm','overset'):
                    rows=[d for d in data if d['mode']==case]
                    assert len(rows)==64
                    source='near' if case=='overset' else 'background'
                    assert sum(int(r[source]) for r in rows)>0
                    assert all(int(r['ambient'])==0 for r in rows)
                    def error(method):
                        return sum(float(r['smooth_l1']) for r in rows if r['method']==method)
                    assert error('linear') < error('constant')
                    assert error('limited') < error('constant')
            folder=Path(tmp)/'samples'
            combine(folder)
            assert len(list(folder.glob('*_flow.vtu')))==6
