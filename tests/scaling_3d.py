"""Strong and weak scaling for one shared static surface. Run on a reserved node."""
import argparse
import csv
import os
from pathlib import Path
import subprocess
import sys
import time
from xml.etree import ElementTree as ET

from multi_gpu_check import available, inventory

CASES = [(9,2), (11,2), (12,2), (12,1.5)]


def plate_geometry(template,n):
    tree = ET.parse(template)
    points = tree.find('.//Points/DataArray')
    xyz = list(map(float,points.text.split()))
    if len(xyz)!=24 or any(abs(x)!=.35 for x in xyz):
        raise ValueError('expected examples/wall.vtu')
    points.text = ' '.join(str((4*n-.17 if x>0 else .17) if i%3==0 else
                              ((.37 if i%3==1 else .06)*(1 if x>0 else -1)))
                           for i,x in enumerate(xyz))
    return tree


def run(args):
    inventory()
    ids = args.devices
    if not ids:
        raise ValueError('select idle physical devices with --devices')
    args.output.mkdir()
    template = args.wall
    for n in sorted(set([1,len(ids)]+[i for i in (2,4,8) if i<len(ids)])):
        plate = args.output/f'plate-{n}.vtu'
        plate_geometry(template,n).write(plate)
        which = ['--device','0'] if n==1 else ['--devices',*map(str,range(n))]
        def measure(name,surface,box,roots,seed,level):
            mask = available(ids)
            time.sleep(2)
            if available(ids)!=mask:
                raise RuntimeError('device selection changed')
            cmd = [args.app,*which,'--surface',surface,'--domain',*map(str,box),
                   '--root-count',*map(str,roots),'--seed',*map(str,seed),
                   '--periodic','xz','--level',str(level),'--repeat','3']
            print(name,mask,flush=True)
            with (args.output/(name+'.log')).open('x') as out:
                subprocess.run(cmd,stdout=out,stderr=subprocess.STDOUT,check=True,
                               env=dict(os.environ,CUDA_VISIBLE_DEVICES=mask,CUDA_DEVICE_ORDER='PCI_BUS_ID'))
            time.sleep(1)
        for level,h in CASES:
            measure(f'strong-{n}-l{level}h{h}', template, [-h]*3+[h]*3,
                    (4,4,4), (-1.4,-1.4,-.9), level)
        measure(f'weak-{n}',plate,(0,-2,-2,4*n,2,2),(4*n,4,4),(.05,-1.8,-1.8),10)


def samples(path):
    mode,n,*rest = path.stem.split('-')
    case = rest[0] if rest else 'plate'
    sample = 0
    rows = []
    for line in path.read_text().splitlines():
        if not line.startswith(('sample=','rank=','leaves=','device=')):
            continue
        fields = dict(item.split('=',1) for item in line.split())
        if 'sample' in fields:
            sample = int(fields['sample'])
            rows.append(dict(mode=mode,case=case,gpus=int(n),sample=sample,owned={},peak={},calls={}))
        elif sample and 'leaves' in fields:
            rows[-1].update(fields)
        elif sample and 'rank' in fields:
            rows[-1]['owned'][int(fields['rank'])] = fields['owned']
        elif sample:
            for name,field in [('peak','explicit_peak_bytes'),('calls','allocation_calls')]:
                rows[-1][name][int(fields['device'])] = fields[field]
    if [r['sample'] for r in rows]!=[1,2,3]:
        raise ValueError('incomplete timing series '+str(path))
    for r in rows:
        if int(n)==1:
            r['owned'][0] = r['leaves']
        if sum(map(int,r['owned'].values()))!=int(r['leaves']):
            raise ValueError('ownership mismatch '+str(path))
        for name in ('owned','peak','calls'):
            r[name] = '|'.join(r[name][k] for k in range(int(n))) if r[name] else ''
        yield r


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--summary',action='store_true',help='only read existing logs and write CSV to stdout')
    p.add_argument('--app',type=Path,default=Path('build/arbormesh_multi3d'))
    p.add_argument('--wall',type=Path,default=Path('examples/wall.vtu'))
    p.add_argument('--devices',nargs='+',type=int)
    args = p.parse_args()
    if not args.summary:
        run(args)
        return
    writer = None
    for pattern in ('strong-*.log','weak-*.log'):
        for path in sorted(args.output.glob(pattern)):
            for row in samples(path):
                if writer is None:
                    writer = csv.DictWriter(sys.stdout,fieldnames=row.keys(),lineterminator='\n')
                    writer.writeheader()
                writer.writerow(row)
    if writer is None:
        raise ValueError('no benchmark logs')


if __name__=='__main__':
    main()
