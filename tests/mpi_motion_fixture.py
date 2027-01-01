"""Four stationary boxes and a fifth moving and bending across a partition."""
from pathlib import Path
import argparse
from xml.etree import ElementTree


def create(out):
    template = Path(__file__).resolve().parents[1] / "examples/wall.vtu"
    tree = ElementTree.parse(template)
    piece = tree.find(".//Piece")
    points = piece.find("Points/DataArray")
    ids, offsets, types = piece.findall("Cells/DataArray")
    xyz = list(map(float, points.text.split()))
    base = list(map(int, ids.text.split()))
    assert len(xyz)==24 and len(base)==24
    centers = [(-1.,-8.)] + [(1.,z) for z in (-9.,-3.,3.,9.)]
    values = []
    for x,z in centers:
        for k in range(0,24,3):
            values.extend((x+xyz[k],xyz[k+1],z+xyz[k+2]))
    piece.set("NumberOfPoints","40")
    piece.set("NumberOfCells","30")
    points.text = " ".join(map(str,values))
    ids.text = " ".join(str(i+8*b) for b in range(5) for i in base)
    offsets.text = " ".join(str(4*(i+1)) for i in range(30))
    types.text = " ".join(["9"]*30)
    out.mkdir()
    tree.write(out/"walls.vtu")
    with (out/"bend.disp").open("w") as fp:
        for k in range(40):
            dx = (.08 if k&4 else -.08) if k<8 else 0.
            print(dx,0.,4. if k<8 else 0.,file=fp)
    with (out/"frames.txt").open("w") as fp:
        print("@mode bend.disp",file=fp)
        for t in range(9):
            print(t,1-abs(t-4)/4,file=fp)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    create(parser.parse_args().directory)
