"""Export the exact meshes used by Task, without opening Kit or a sensor."""
import json
from pathlib import Path
import struct
import zipfile

import numpy as np

from . import geometry as g


def pieces():
    for c, name in zip((-1, 0, 1), ("left", "center", "right")):
        yield f"cargo_{name}", g.cargo(c), g.CARGO_COLOR, g.DENSITY
    for side, name in zip(g.SHELF_SIDES, ("left", "right")):
        yield f"rack_{name}", g.rack(g.SHELF_SIZE, g.SHELF_TOP, side), g.SHELF_COLOR, None


def _mm(value):
    return (np.round(np.asarray(value) * 1000, 6) + 0.).tolist()


def export_assets(root: Path):
    """Produce individual metric USDs and a single relative-reference assembly."""
    root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "asset_version": g.VERSION,
        "coordinates": "XYZ = depth, length (left to right), height. All dimensions below in mm.",
        "cargo": {"mass_g": g.MASS*1000, "density_kg_m3": g.DENSITY,
                  "effective_skin_mm": _mm(g.WALL), "insert_mm": _mm(g.BALLAST_LENGTH),
                  "end_to_com_mm": _mm(g.END_TO_COM), "visual_mark_width_mm": _mm(g.MARK_LENGTH)},
        "shelf": {"deck_xyz_mm": _mm(g.SHELF_SIZE), "surface_above_table_mm": _mm(g.SHELF_TOP-g.TABLE),
                  "stop_thickness_mm": _mm(g.STOP_THICKNESS), "stop_height_mm": _mm(g.STOP_HEIGHT),
                  "clearance_at_nominal_pose_mm": _mm(g.END_CLEARANCE),
                  "center_support_margin_mm": _mm(g.SHELF_INSET)},
        "meshes": {},
    }
    for name, mesh, color, density in pieces():
        g.write_usda(root / (name+".usda"), mesh, color, density)
        volume, centroid = mesh.integrals
        entry = {"bounds_xyz_mm": _mm(np.ptp(mesh.points, axis=0)), "tets": len(mesh.tets)}
        if density:
            entry.update(mass_g=round(volume*density*1000, 6), com_xyz_mm=_mm(centroid))
        manifest["meshes"][name] = entry
        print(f"{name:14}  {entry}")
    (root / "dimensions.json").write_text(json.dumps(manifest, indent=2) + "\n")

    # The assembly has no dynamic actors or sensors. Show each shelf empty
    # and beside its loaded mirror, so the stop and overhang can be inspected.
    lines = ['#usda 1.0', '(', '    defaultPrim = "Review"', '    metersPerUnit = 1',
             '    upAxis = "Z"', ')', 'def Xform "Review"', '{']

    def place(name, asset, pos):
        coords = tuple(np.round(pos, 9).tolist())
        lines.extend([f'    def Xform "{name}" (', f'        prepend references = @./{asset}.usda@',
                      '    )', '    {', f'        double3 xformOp:translate = {coords}',
                      '        uniform token[] xformOpOrder = ["xformOp:translate"]', '    }'])

    place("Parcel", "cargo_center", (-0.17, 0., g.HEIGHT/2))
    deck_z = g.SHELF_TOP - g.TABLE - g.SHELF_SIZE[2]/2
    for side, end in zip(g.SHELF_SIDES, ("left", "right")):
        y = side * 0.158
        place("Empty_"+end, "rack_"+end, (0., y, deck_z))
        shift = side * (g.SHELF_SIZE[1]/2 - g.SHELF_INSET)
        place("Loaded_"+end, "rack_"+end, (0.22, y+shift, deck_z))
        place("Parcel_"+end, "cargo_"+end, (0.22, y, g.SHELF_TOP-g.TABLE+g.HEIGHT/2))
    (root / "review.usda").write_text("\n".join(lines+["}", ""]))
    _package(root, ["review.usda"] + [name + ".usda" for name in manifest["meshes"]])


def _package(root, names):
    """USDZ stores the root first, with each uncompressed file aligned to 64 bytes."""
    with (root/"review.usdz").open("wb") as stream, zipfile.ZipFile(stream, "w") as archive:
        for name in names:
            info = zipfile.ZipInfo(name)
            # ZIP local header + ASCII filename + extra field header.
            pad = -(stream.tell() + 30 + len(name) + 4) % 64
            info.extra = struct.pack("<HH", 0x1986, pad) + bytes(pad)
            archive.writestr(info, (root/name).read_bytes())
