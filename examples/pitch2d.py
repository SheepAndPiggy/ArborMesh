"""Generate a unit-chord closed-TE NACA 0012, explicit O-grid and rigid poses."""
import argparse
from math import cos, sin, sqrt, tau
from pathlib import Path


def generate(folder, steps=64):
    folder.mkdir(parents=True, exist_ok=True)
    wall, top = [], []
    for i in range(256):
        t = tau*i/256
        x = (1+cos(t))/2
        y = .6*(.2969*sqrt(x) - .126*x - .3516*x**2 + .2843*x**3 - .1036*x**4)
        wall.append((x, 0 if i in (0, 128) else y if i < 128 else -y))
        top.append((.5+.60*cos(t), .17*sin(t)))
    rings = []
    for s in (0, .04, .1, .2, .35, .55, .75, 1):
        rings.append('\n'.join(f'{x+s*(u-x):.17g} {y+s*(v-y):.17g}'
                               for (x,y),(u,v) in zip(wall, top)))
    (folder/'wall.xy').write_text(rings[0]+'\n')
    (folder/'layers.xy').write_text('\n\n'.join(rings)+'\n')
    with (folder/'poses.txt').open('w') as out:
        for i in range(steps+1):
            angle = 0 if 2*i % steps == 0 else 10*sin(tau*i/steps)
            print(i/steps, angle, 0, 0, file=out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    parser.add_argument('--steps', type=int, default=64)
    args = parser.parse_args()
    if args.steps < 4:
        parser.error('at least four steps required')
    generate(args.folder, args.steps)
