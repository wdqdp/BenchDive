"""Check the files that must survive a Git clone, without Isaac Sim or CUDA."""
import hashlib
import json
from pathlib import Path
import sys
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]


def check(root=ROOT):
    errors = []
    hashes = json.loads((root / "assets/runtime-sha256.json").read_text())
    for name, expected in hashes.items():
        path = root / name
        if not path.is_file() or path.is_symlink():
            errors.append(f"missing or linked: {name}")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            errors.append(f"mismatch or LFS pointer: {name}")
    urdf = root / "third_party/UniVTAC/assets/embodiments/franka/panda.urdf"
    if urdf.is_file():
        for mesh in ElementTree.parse(urdf).iter("mesh"):
            filename = mesh.attrib["filename"]
            if not (urdf.parent / filename).is_file():
                errors.append(f"missing URDF mesh: {filename}")
    if errors:
        sys.exit("\n".join(errors))
    print(f"Verified {len(hashes)} bundled assets and build inputs.")


if __name__ == "__main__":
    check()
