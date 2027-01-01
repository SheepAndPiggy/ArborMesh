"""Generate shared weak-scaling inputs or check --repeat MPI logs. Never launches a job."""
import argparse
import csv
from pathlib import Path
import sys

from scaling_3d import plate_geometry


def samples(path,repeat=None):
    # MPI launchers can drain several ranks' stdout out of order.
    groups = {}
    for line in path.read_text().splitlines():
        if not line.startswith(('rank=', 'ranks=')):
            continue
        fields = dict(item.split('=', 1) for item in line.split())
        sample = int(fields.pop('sample'))
        key = int(fields['rank']) if 'rank' in fields else -1
        group = groups.setdefault(sample, {})
        if key in group:
            raise ValueError(f'duplicate row in {path}, sample {sample}, rank {key}')
        group[key] = fields
    if (len(groups)<2 or sorted(groups)!=list(range(len(groups))) or
            (repeat is not None and len(groups)!=repeat+1)):
        raise ValueError(f'incomplete sample sequence in {path}')
    layout = None
    for idx, group in sorted(groups.items()):
        if -1 not in group:
            raise ValueError(f'missing totals in {path}, sample {idx}')
        row = group.pop(-1)
        n = int(row['ranks'])
        if not n or sorted(group)!=list(range(n)):
            raise ValueError(f'missing ranks in {path}, sample {idx}')

        def values(field):
            return [int(group[k][field]) for k in range(n)]

        start = 0
        for base, count in zip(values('base'), values('owned')):
            if base!=start or count<=0:
                raise ValueError(f'invalid partition in {path}, sample {idx}')
            start += count
        if start!=int(row['leaves']) or sum(values('faces'))!=2*int(row['patches']) or \
                sum(values('ghosts'))!=int(row['ghosts']) or sum(values('sent'))!=int(row['split_keys']) or \
                sum(values('received'))!=int(row['received_keys']) or row['split_keys']!=row['received_keys']:
            raise ValueError(f'inconsistent contributions in {path}, sample {idx}')
        shape = [values(k) for k in ('owned','faces','ghosts','primary','sent','received')]
        if idx and shape!=layout:
            raise ValueError(f'layout changed during timing in {path}, sample {idx}')
        layout = shape
        if not idx:
            continue
        fields = ['owned','primary','border','faces','rss_kib']
        if 'explicit_peak_bytes' in group[0]:
            fields += ['explicit_peak_bytes','allocation_calls']
        for k in fields:
            row[k] = '|'.join(map(str,values(k)))
        yield dict(run=path.stem,sample=idx,**row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('files',type=Path,nargs='*',help='MPI logs containing sample=0 and measured runs')
    parser.add_argument('--plate',type=int,help='write a plate for this many MPI ranks to stdout')
    parser.add_argument('--repeat',type=int,help='expected measured builds per log')
    args = parser.parse_args()
    if args.plate is not None:
        if args.plate<1 or args.files or args.repeat is not None:
            parser.error('select a positive rank count without input logs')
        plate_geometry(Path(__file__).resolve().parents[1]/'examples/wall.vtu',args.plate).write(sys.stdout.buffer)
        return
    if not args.files:
        parser.error('provide one or more MPI logs')
    writer = None
    for file in args.files:
        for row in samples(file,args.repeat):
            if writer is None:
                writer = csv.DictWriter(sys.stdout,fieldnames=row,lineterminator='\n')
                writer.writeheader()
            writer.writerow(row)


if __name__=='__main__':
    main()
