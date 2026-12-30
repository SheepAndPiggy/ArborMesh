"""Cross-check a single ArborMesh motion run and a matching Nsight Systems SQLite export."""
import argparse
from contextlib import closing
from pathlib import Path
import sqlite3


def compare(trace,log):
    frames=[]
    for line in log.read_text().splitlines():
        if line.startswith('frame='):
            row=dict(item.split('=',1) for item in line.split())
            if int(row['frame'])!=len(frames):
                raise ValueError('expected one contiguous trajectory starting at frame 0')
            frames.append(row)
    if not frames:
        raise ValueError('missing frame output')
    reported=sum(int(r.get('mapped_peer_bytes',0))+int(r.get('mapped_range_bytes',0)) for r in frames)
    with closing(sqlite3.connect(trace.resolve().as_uri()+'?mode=ro',uri=True)) as db:
        if db.execute('select count(distinct globalPid) from CUPTI_ACTIVITY_KIND_MEMCPY').fetchone()[0]!=1:
            raise ValueError('expected a single profiled process')
        rows=db.execute("""
            select m.srcDeviceId,m.dstDeviceId,count(*),sum(m.bytes)
            from CUPTI_ACTIVITY_KIND_MEMCPY m join ENUM_CUDA_MEMCPY_OPER k on m.copyKind=k.id
            where k.name='CUDA_MEMCPY_KIND_PTOP'
            group by m.srcDeviceId,m.dstDeviceId order by 1,2
        """).fetchall()
        staged=db.execute("""
            select k.label,count(*),sum(m.bytes)
            from CUPTI_ACTIVITY_KIND_RUNTIME r join StringIds s on r.nameId=s.id
            join CUPTI_ACTIVITY_KIND_MEMCPY m on m.correlationId=r.correlationId
            join ENUM_CUDA_MEMCPY_OPER k on m.copyKind=k.id
            where s.value like 'cudaMemcpyPeer%' and k.name in ('CUDA_MEMCPY_KIND_HTOD','CUDA_MEMCPY_KIND_DTOH')
            group by k.label order by k.label
        """).fetchall()
    print('source,destination,copies,bytes')
    for a,b,n,size in rows:
        if a is None or b is None or a==b:
            raise ValueError('invalid peer endpoints')
        print(a,b,n,size,sep=',')
    for kind,n,size in staged:
        print(f'peer_api_leg={kind} copies={n} bytes={size}')
    direct=sum(row[3] for row in rows)
    print(f'frames={len(frames)} pairs={len(rows)} copies={sum(row[2] for row in rows)} '
          f'ptop_bytes={direct} reported_mapped_bytes={reported}')
    # Other transfers may be direct as well, depending on CUDA and topology.
    if direct<reported:
        raise ValueError('insufficient observed peer traffic for reported mappings')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sqlite',type=Path)
    parser.add_argument('frames',type=Path)
    args=parser.parse_args()
    compare(args.sqlite,args.frames)
