"""Subdivide the stationary cap of one closed, flexing surface."""
import argparse
import math
from pathlib import Path

from tail_locality_3d import write_surface


def generate(folder,n):
    folder.mkdir()
    stride=n+1
    points=[(-4.25,.215*(2*i/n-1),.165*(2*j/n-1))
            for j in range(stride) for i in range(stride)]
    faces=[]
    for j in range(n):
        for i in range(n):
            k=j*stride+i
            faces.extend([(k,k+stride,k+stride+1),(k,k+stride+1,k+1)])
    sides=([i for i in range(stride)],
           [n+j*stride for j in range(stride)],
           [n*stride+n-i for i in range(stride)],
           [(n-j)*stride for j in range(stride)])
    rings=[(-3.25,.215,.165,0.),(-2.25,.215,.165,0.),(-1.25,.215,.165,0.),
           (-.75,.215,.165,0.),(-.28,.19,.15,.15),(.26,.136,.112,.49),(.82,.061,.19,1.)]
    modes=[]
    for x,hy,hz,w in rings:
        start=len(points)
        for a,b in [(-1,-1),(1,-1),(1,1),(-1,1)]:
            points.append((x,a*hy,b*hz))
            modes.append(((0.,w*(.22+.035*b),0.),(0.,0.,.026*a*w)))
        for j,side in enumerate(sides):
            a,b=start+j,start+(j+1)%4
            faces.extend((u,v,b) for u,v in zip(side,side[1:]))
            faces.append((side[0],b,a))
        sides=[(start+j,start+(j+1)%4) for j in range(4)]
    faces.extend([(start,start+1,start+2),(start,start+2,start+3)])
    write_surface(folder/'body.vtu',points,faces)
    for col,name in enumerate(('bend','twist')):
        with (folder/(name+'.disp')).open('x') as out:
            for _ in range(stride*stride):
                print('0 0 0',file=out)
            for row in modes:
                print(*row[col],file=out)
    # A nonzero constant mode affects the first frame and the fixed
    # surface. Dropping it from the initial coordinates would be incorrect.
    with (folder/'offset.disp').open('x') as out:
        for _ in points:
            print('0 0 .002',file=out)
    with (folder/'motion.txt').open('x') as out:
        print('@mode bend.disp\n@mode twist.disp\n@mode offset.disp',file=out)
        for i in range(33):
            a=(i%8)*math.pi/4
            print(i,math.sin(a),math.cos(a),.5,file=out)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('--sizes',type=int,nargs='+',default=[1,16,128,512])
    args=parser.parse_args()
    if min(args.sizes)<1:
        parser.error('each cap must have at least one quad')
    args.directory.mkdir()
    for n in args.sizes:
        generate(args.directory/str(n),n)
