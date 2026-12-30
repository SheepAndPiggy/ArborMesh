"""A closed connected body with one or two flexing ends."""
import argparse
import csv
import math
from pathlib import Path
import statistics
import sys


def generate(folder, length, cycles, both=False):
    # Fixed cross-section at the moving-window boundary. Split the long
    # stationary part into identical panels to avoid one giant moving box.
    rings = [(-length-.25+i,.215,.165,0.) for i in range(length)]
    rings += [(-.75,.215,.165,0.), (-.28,.19,.15,.15),
              (.26,.136,.112,.49), (.82,.061,.19,1.)]
    if both:
        rings[:0] = [(-length-1-x,hy,hz,-w) for x,hy,hz,w in reversed(rings[-3:])]
    vertices, mode, faces = [], [], []
    for i,(x,hy,hz,weight) in enumerate(rings):
        for a,b in [(-1,-1),(1,-1),(1,1),(-1,1)]:
            vertices.append((x,a*hy,b*hz))
            mode.append((0.,weight*(.22+.035*b),.026*a*weight))
        if i:
            for a in range(4):
                k=4*(i-1)+a
                j=4*(i-1)+(a+1)%4
                faces.extend([(k,j,j+4),(k,j+4,k+4)])
    m=len(vertices)-4
    faces.extend([(0,3,2),(0,2,1),(m,m+1,m+2),(m,m+2,m+3)])
    write_surface(folder/'body.vtu',vertices,faces)
    with (folder/'tail.disp').open('x') as out:
        for v in mode:
            print(*v,file=out)
    with (folder/'motion.txt').open('x') as out:
        print('@mode tail.disp',file=out)
        for i in range(8*(1+cycles)+1):
            print(i,math.sin((i%8)*math.pi/4),file=out)


def write_surface(path,vertices,faces):
    with path.open('x') as out:
        print('<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">',file=out)
        print(f'<UnstructuredGrid><Piece NumberOfPoints="{len(vertices)}" NumberOfCells="{len(faces)}">',file=out)
        print('<Points><DataArray type="Float64" NumberOfComponents="3" format="ascii">',file=out)
        for v in vertices:
            print(*v,file=out)
        print('</DataArray></Points><Cells>',file=out)
        for name,kind,rows in [('connectivity','Int32',faces),
                               ('offsets','Int32',[(3*(j+1),) for j in range(len(faces))]),
                               ('types','UInt8',[(5,)]*len(faces))]:
            print(f'<DataArray type="{kind}" Name="{name}" format="ascii">',file=out)
            for row in rows:
                print(*row,file=out)
            print('</DataArray>',file=out)
        print('</Cells></Piece></UnstructuredGrid></VTKFile>',file=out)


def summarize(directory, cycles):
    """Accept <variant>-<stationary sections>-<level>.log, one process per case."""
    writer = None
    sizes, changes = {}, {}
    for path in sorted(directory.glob('*.log')):
        variant, length, level = path.stem.rsplit('-', 2)
        frames, peak, mapped = [], {}, {}
        scan = ''
        for line in path.read_text().splitlines():
            if line.startswith('window_roots='):
                scan = dict(token.split('=', 1) for token in line.split())['window_scan_s']
                continue
            if not line.startswith(('frame=', 'device=')):
                continue
            row = dict(token.split('=', 1) for token in line.split())
            if 'device' in row:
                peak[int(row['device'])] = row['explicit_peak_bytes']
                if 'mapped_reserved_bytes' in row:
                    device = int(row['device'])
                    mapped[device] = max(mapped.get(device,0),int(row['mapped_reserved_bytes']))
            else:
                if int(row['frame']) != len(frames) or int(row['held']) or float(row['write_s']):
                    raise ValueError(f'unexpected frame or timing scope in {path}')
                frames.append(row)
        if len(frames) != 1+8*(1+cycles):
            raise ValueError(f'incomplete run in {path}')
        for i, row in enumerate(frames):
            key = (level, length, i%8)
            if row['leaves'] != sizes.setdefault(key, row['leaves']):
                raise ValueError(f'inconsistent leaf count in {path} at frame {i}')
            if i and not int(row['full_change']):
                counters = tuple(int(row[k]) for k in ('added','removed','relabeled','moved_triangles'))
                if counters != changes.setdefault((level,i%8), counters):
                    raise ValueError(f'different local work in {path} at frame {i}')
                if counters[0]-counters[1] != int(row['leaves'])-int(frames[i-1]['leaves']):
                    raise ValueError(f'leaf count mismatch in {path} at frame {i}')
        timed = frames[9:]
        summary = dict(variant=variant,length=length,level=level,steps=len(timed),
                       local_steps=sum(int(r['regions'])==2 for r in timed),
                       window_scan_s=scan,first_s=frames[0]['update_s'],first_update_s=frames[1]['update_s'],
                       first_report_s=frames[1]['changes_s'],
                       trajectory_s=format(math.fsum(float(r['update_s']) for r in frames),'.10g'))
        for field in ('leaves','input_vertices','lbvh_triangles','classified','balance_visits','balance_writes','assembled',
                      'window_pairs','halo_bytes','interface_host_bytes','lbvh_s','refine_s',
                      'balance_s','exchange_s','adjacency_s','classify_s','host_merge_s',
                      'migration_s','changes_s','update_s'):
            summary[field] = format(statistics.median(float(r[field]) for r in timed), '.10g')
        for field in ('added','removed','relabeled','moved_triangles','compared_leaves','comparison_bytes'):
            summary[field] = (format(statistics.median(float(r[field]) for r in timed), '.10g')
                              if all(not int(r['full_change']) for r in timed) else '')
        summary['outside_relabeled'] = (
            format(statistics.median(int(r['outside_relabeled']) for r in timed), '.10g')
            if all('outside_relabeled' in r and not int(r['full_change']) for r in timed) else '')
        summary['restricted_contacts'] = (
            format(statistics.median(int(r['restricted_contacts']) for r in timed), '.10g')
            if all('restricted_contacts' in r for r in timed) else '')
        summary['balance_exchange_s'] = format(statistics.median(
            float(r['balance_s'])+float(r['exchange_s']) for r in timed), '.10g')
        for field in ('balance_peer_bytes','balance_host_bytes','posted_peer_bytes','mapped_peer_bytes','mapped_range_bytes',
                      'migration_peer_bytes','migration_staged_bytes'):
            summary[field] = (format(statistics.median(int(r[field]) for r in timed), '.10g')
                              if all(field in r for r in timed) else '')
        for r in frames:
            if 'posted_peer_bytes' in r:
                peer, host = int(r['balance_peer_bytes']), int(r['balance_host_bytes'])
                migrated = int(r['migration_peer_bytes'])+int(r['migration_staged_bytes'])
                if (not 0<=int(r.get('mapped_peer_bytes',0))<=int(r['posted_peer_bytes'])<=peer
                        or peer+host!=int(r['halo_bytes'])
                        or migrated!=10*int(r['migrated'])):
                    raise ValueError(f'inconsistent transfer accounting in {path}')
        summary['p95_s'] = sorted(float(r['update_s']) for r in timed)[math.ceil(.95*len(timed))-1]
        summary['rss_kib'] = frames[-1]['rss_kib']
        summary['peak_bytes'] = '|'.join(peak[i] for i in sorted(peak))
        summary['mapped_peak_bytes'] = '|'.join(str(mapped[i]) for i in sorted(mapped))
        if writer is None:
            writer = csv.DictWriter(sys.stdout,fieldnames=summary,lineterminator='\n')
            writer.writeheader()
        writer.writerow(summary)
    if writer is None:
        raise ValueError('no benchmark logs')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path)
    p.add_argument('--lengths',type=int,nargs='+',default=[4,16,64,192])
    p.add_argument('--cycles',type=int,default=3)
    p.add_argument('--both-ends',action='store_true',help='bend both ends of one connected surface')
    p.add_argument('--summary',action='store_true',help='read benchmark logs and write CSV to stdout')
    args=p.parse_args()
    if args.cycles<1 or min(args.lengths)<4:
        p.error('need at least one measured cycle and four stationary sections')
    if args.summary:
        summarize(args.directory,args.cycles)
        return
    args.directory.mkdir()
    for n in args.lengths:
        path=args.directory/str(n)
        path.mkdir()
        generate(path,n,args.cycles,args.both_ends)


if __name__=='__main__':
    main()
