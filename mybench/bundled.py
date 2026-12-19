"""Keep native code and all scene assets relative to this repository."""
import importlib.util
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
UNI = ROOT / "third_party" / "UniVTAC"
TAC = ROOT / "third_party" / "TacEx" / "source"
PACKAGES = {"envs": UNI, **{name: TAC / name for name in ("tacex", "tacex_assets", "tacex_uipc")}}


def activate():
    """Prepend bundled source even when another editable installation exists."""
    paths = [str(p) for p in PACKAGES.values()]
    sys.path[:] = paths + [p for p in sys.path if p not in paths]
    for name, folder in PACKAGES.items():
        spec = importlib.util.find_spec(name)
        if not spec or not spec.origin or Path(spec.origin).resolve() != folder / name / "__init__.py":
            raise RuntimeError(f"Expected local {name} under {folder}, found {spec}")
