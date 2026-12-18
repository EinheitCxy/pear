"""Export the closed drink envelope in mm, independent of the simulation runtime."""

import argparse
from math import isclose
from pathlib import Path

from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepGProp import BRepGProp
from OCP.BRepPrimAPI import BRepPrimAPI_MakeRevol
from OCP.gp import gp_Ax1, gp_Dir, gp_Pnt
from OCP.GProp import GProp_GProps
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Reader, STEPControl_Writer

from .scenes import cola


def export(path, product):
    poly = BRepBuilderAPI_MakePolygon()
    origin = gp_Pnt(0, 0, 0)
    poly.Add(origin)
    for z, r in product.profile:
        poly.Add(gp_Pnt(1000 * r * product.radius, 0, 1000 * z * product.height))
    poly.Add(gp_Pnt(0, 0, 1000 * product.height))
    poly.Close()
    face = BRepBuilderAPI_MakeFace(poly.Wire()).Face()
    solid = BRepPrimAPI_MakeRevol(face, gp_Ax1(origin, gp_Dir(0, 0, 1))).Shape()
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = STEPControl_Writer()
    if writer.Transfer(solid, STEPControl_AsIs) != IFSelect_RetDone or writer.Write(str(path)) != IFSelect_RetDone:
        raise RuntimeError("STEP export failed")
    reader = STEPControl_Reader()
    if reader.ReadFile(str(path)) != IFSelect_RetDone or reader.TransferRoots() != 1:
        raise RuntimeError("STEP readback failed")
    shape = reader.OneShape()
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, props)
    if not BRepCheck_Analyzer(shape).IsValid() or not isclose(props.Mass(), 1e9 * product.volume(), rel_tol=1e-6):
        raise ValueError("Invalid solid or volume mismatch")
    print(f"{path} verified exterior volume {props.Mass() / 1000:.2f} cm³")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--sku", choices=sorted(cola.PRODUCTS), default="cola")
    args = parser.parse_args()
    export(args.path, cola.PRODUCTS[args.sku])
