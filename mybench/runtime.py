"""App startup. Import all Isaac task modules *after* launch()."""
import os
from importlib import metadata
from pathlib import Path


def versions():
    result = {}
    for pkg in ("isaacsim", "isaaclab", "pyuipc", "tacex", "tacex-uipc", "torch", "h5py"):
        try:
            result[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            result[pkg] = "unavailable"
    return result


def launch(gpu):
    if gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    if not Path("/dev/nvidiactl").exists():
        raise RuntimeError("NVIDIA GPU is not visible. Run on a GPU node with /dev/nvidia* mounted.")
    from isaaclab.app import AppLauncher
    # CUDA renumbers the selected device to 0. The Kit renderer still
    # enumerates physical devices.
    renderer = os.environ["CUDA_VISIBLE_DEVICES"].split(",")[0]
    kit_args = ["--/renderer/multiGpu/enabled=false", "--/app/extensions/registryEnabled=false",
                "--/app/analytics/enabled=false"]
    if renderer.isdigit():
        kit_args.append(f"--/renderer/activeGpu={renderer}")
    return AppLauncher(
        headless=True, enable_cameras=True, device="cuda:0",
        kit_args=" ".join(kit_args),
    ).app
