"""Time and hash in separate processes. Reads the data prepared by the two wing examples."""
import argparse
import hashlib
from pathlib import Path
import struct
import subprocess

parser = argparse.ArgumentParser()
parser.add_argument('binary', type=Path)
parser.add_argument('inputs', type=Path)
parser.add_argument('output', type=Path)
parser.add_argument('--levels', type=int, nargs='+', default=[7])
parser.add_argument('--repeats', type=int, default=3)
parser.add_argument('--sized', action='store_true')
parser.add_argument('--stable-contacts', action='store_true')
parser.add_argument('--flex', action='store_true')
parser.add_argument('--periodic', action='store_true', help='identify all three pairs of domain faces')
parser.add_argument('--near-seam', action='store_true', help='place the wing tip or Top 0.01 below zmax')
parser.add_argument('--track-map', action='store_true', help='include automatic mapping and periodic indexing')
parser.add_argument('--topology-only', action='store_true', help='skip IBM zone classification')
parser.add_argument('--layout-hash', action='store_true', help='exclude zone labels from IBM hashes')
parser.add_argument('--kind', choices=['ibm', 'overset'])
parser.add_argument('--mode', choices=['fixed', 'adaptive'])
parser.add_argument('--only', choices=['time', 'verify'])
args = parser.parse_args()
if args.repeats < 1:
    parser.error('--repeats must be positive')
if args.stable_contacts and not args.sized:
    parser.error('--stable-contacts requires --sized')
extra = ['--flex'] if args.flex else []
if args.periodic:
    extra.append('--periodic')
if args.near_seam:
    extra.append('--near-seam')
if args.track_map:
    extra.append('--track-map')
if (args.topology_only or args.layout_hash) and args.kind != 'ibm':
    parser.error('layout comparisons require --kind ibm')
if args.topology_only:
    extra.append('--topology-only')
args.output.mkdir(exist_ok=True, parents=True)
for level in args.levels:
    for kind in ([args.kind] if args.kind else ['ibm','overset']):
        for mode in ([args.mode] if args.mode else ['fixed','adaptive']):
            stem = f'{kind}-{mode}-L{level}' + ('-sized' if args.sized else '')
            if args.stable_contacts:
                stem += '-stable'
            if args.flex:
                stem += '-flex'
            if args.periodic:
                stem += '-periodic'
            if args.near_seam:
                stem += '-seam'
            if args.track_map:
                stem += '-tracked'
            if args.topology_only or args.layout_hash:
                stem += '-layout'
            command = [args.binary.resolve(), args.inputs, kind, mode, str(level),
                       '2' if args.stable_contacts else str(int(args.sized))]
            print(stem,flush=True)
            if args.only != 'verify':
                with (args.output/(stem+'.csv')).open('w') as out:
                    subprocess.run(command+[str(args.repeats),*extra],stdout=out,check=True)
            if args.only == 'time':
                continue
            with (args.output/(stem+'.sha256')).open('w') as out, \
                    subprocess.Popen(command+['0',*extra],stdout=subprocess.PIPE) as job:
                for i in range(65):
                    header=job.stdout.read(24)
                    cells,active,links=struct.unpack('=QQQ',header)
                    labels=kind=='ibm' and not args.topology_only
                    remaining=cells*(11 if labels and not args.layout_hash else 10)+active*8+links*12
                    digest=hashlib.sha256(header)
                    while remaining:
                        data=job.stdout.read(min(remaining,1<<20))
                        if not data:
                            raise RuntimeError('truncated device snapshot')
                        remaining-=len(data)
                        digest.update(data)
                    if labels and args.layout_hash and len(job.stdout.read(cells))!=cells:
                        raise RuntimeError('truncated zone labels')
                    print(i,digest.hexdigest(),file=out)
                if job.stdout.read(1) or job.wait():
                    raise RuntimeError('unexpected device snapshot output')
