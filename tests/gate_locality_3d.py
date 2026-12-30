"""Alternate a hinged lid. Add a fixed cube on the permanently seeded side."""
import argparse
from pathlib import Path

from tail_locality_3d import write_surface


def generate(folder):
    folder.mkdir()
    vertices, faces = [], []

    def panel(a,b,c,d):
        k = len(vertices)
        vertices.extend([(.17,a,c),(.17,b,c),(.17,b,d),(.17,a,d)])
        faces.extend([(k,k+1,k+2),(k,k+2,k+3)])

    panel(-3.999,-.5,-3.999,7.999)
    panel(.5,7.999,-3.999,7.999)
    panel(-.5,.5,-3.999,-.5)
    panel(-.5,.5,.5,7.999)
    hinge = len(vertices)
    panel(-.5,.5,-.5,.5)
    write_surface(folder/'gate.vtu',vertices,faces)
    with (folder/'gate.disp').open('x') as out:
        for i,(_,y,_) in enumerate(vertices):
            d = .5-y if i>=hinge else 0.
            print(d,d,0.,file=out)
    with (folder/'motion.txt').open('x') as out:
        print('@mode gate.disp -',file=out)
        for i in range(33):
            print(i,i%2,file=out)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    generate(parser.parse_args().directory)
