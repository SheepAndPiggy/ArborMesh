"""Generate two independently pitching, bending and twisting 3D wings."""
import argparse
from math import sin, tau
from pathlib import Path
from xml.etree import ElementTree as ET

import overset_pitch3d
import pitch3d


def generate(folder, steps, overset, modes=False):
    if overset:
        overset_pitch3d.generate(folder, steps)
    else:
        pitch3d.generate(folder, steps)
    wall = folder/('wall.vtu' if overset else 'wing.vtu')
    array = ET.parse(wall).find('.//Points/DataArray')
    data = list(map(float, array.text.split()))
    points = list(zip(data[0::3], data[1::3], data[2::3]))
    with (folder/'deform.txt').open('w') as frames, (folder/'rigid.txt').open('w') as motion:
        if modes:
            names=['bend.disp','twist.disp','camber.disp']
            for column,name in enumerate(names):
                with (folder/name).open('w') as out:
                    for x,_,z in points:
                        eta=z/.4
                        dy=(.024*eta**2,.022*eta*(x-.25),.035*x*(1-x))[column]
                        print(0,dy,0,file=out)
                print('@mode',name,'-',file=frames)
            for name in names:
                print('@mode','-',name,file=frames)
        for k in range(steps+1):
            def wave(rate):
                return 0. if (2*k*rate) % steps == 0 else sin(rate*tau*k/steps)
            a, b, c = wave(1), wave(2), wave(3)
            print(k/steps, .25, 0, 0, 0, 0, 1, 10*a, 0, .46+.03*b, 0,
                  .25, 0, 0, 0, 0, 1, -7*b, .025*a, -.46+.02*a, 0, file=motion)
            if modes:
                print(k/steps,a,b,c,-b,c,-a,file=frames)
                continue
            paths = []
            for body, (bend, twist, camber) in enumerate(((a,b,c), (-b,c,-a))):
                if bend == twist == camber == 0:
                    paths.append('-')
                    continue
                path = folder/f'wing{body}_{k:04d}.disp'
                with path.open('w') as out:
                    for x, _, z in points:
                        eta = z/.4
                        dy = .024*bend*eta**2 + .022*twist*eta*(x-.25) + .035*camber*x*(1-x)
                        print(0, dy, 0, file=out)
                paths.append(path.name)
            print(k/steps, *paths, file=frames)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    parser.add_argument('--steps', type=int, default=64)
    parser.add_argument('--overset', action='store_true')
    parser.add_argument('--modes', action='store_true', help='store three displacement fields and six time weights')
    args = parser.parse_args()
    if args.steps < 4:
        parser.error('at least four steps required')
    generate(args.folder, args.steps, args.overset, args.modes)
