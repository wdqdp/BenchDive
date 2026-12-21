#!/usr/bin/env bash
# BenchDive GPU setup. Start inside a dedicated, activated Python 3.11 Conda env.
set -eo pipefail
cd "$(dirname "$0")/.."
root="$PWD"
export PYTHONNOUSERSITE=1
if [[ "${1:-}" == --check ]]; then
    python -B - <<'PY'
import sys
from importlib.metadata import version
from mybench.bundled import activate
activate()
if sys.version_info[:2] != (3, 11):
    sys.exit("Expected Python 3.11")
for name, expected in {"isaacsim":"5.1.0.0","isaaclab":"2.3.0","pyuipc":"0.9.0",
                       "torch":"2.7.0+cu128","torchvision":"0.22.0+cu128",
                       "torch-scatter":"2.1.2+pt27cu128"}.items():
    installed=version(name)
    print(name,installed)
    if installed!=expected:
        sys.exit(f"Expected {name} {expected}")
import torch, torch_scatter, uipc, wildmeshing, cv2, h5py, aiohttp
# Some older 0.9.0 binaries lack the state accessors used by the bundled TacEx.
from uipc.core import AffineBodyStateAccessorFeature, FiniteElementStateAccessorFeature
from uipc.constitution import AffineBodyExternalWrench
AffineBodyExternalWrench(AffineBodyExternalWrench.default_config())
if not torch.cuda.is_available():
    sys.exit("No visible CUDA device")
x=torch.tensor([1.,2.,3.],device="cuda")
assert torch_scatter.scatter_max(x,torch.tensor([0,0,1],device="cuda"))[0].tolist()==[2.,3.]
print("CUDA", torch.version.cuda, torch.cuda.get_device_name(0))
PY
    python -B scripts/check_bundle.py
    exit 0
fi
if [[ $# -ne 0 || -z "${CONDA_PREFIX:-}" || "${CONDA_DEFAULT_ENV:-}" == base ]]; then
    echo "Activate the dedicated BenchDive conda environment. Usage: $0 [--check]" >&2
    exit 2
fi
python -c 'import sys,platform; assert sys.version_info[:2]==(3,11) and platform.system()=="Linux" and platform.machine()=="x86_64"'
python -B scripts/check_bundle.py
src="$root/third_party/TacEx/source"
nvcc="$CONDA_PREFIX/bin/nvcc"
"$nvcc" --version | grep 'release 12\.8'
arch="${BENCHDIVE_ARCH:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | sed -n '1p')}"
arch="${arch//./}"
[[ "$arch" =~ ^[0-9]{2,3}$ ]] || { echo 'Set BENCHDIVE_ARCH to e.g. 89 or 120' >&2; exit 2; }
export CUDA_HOME="$CONDA_PREFIX" CUDA_PATH="$CONDA_PREFIX" CUDACXX="$nvcc"
export CPATH="$CONDA_PREFIX/targets/x86_64-linux/include${CPATH:+:$CPATH}"
export CC="$root/scripts/gcc-host.sh" CXX="$root/scripts/gxx-host.sh" CUDAHOSTCXX="$root/scripts/gxx-host.sh"
export CMAKE_CUDA_ARCHITECTURES="$arch" CMAKE_BUILD_PARALLEL_LEVEL="${BENCHDIVE_JOBS:-4}"
export TORCH_CUDA_ARCH_LIST="${arch:0:${#arch}-1}.${arch: -1}"
# Use an isolated local checkout. Do not modify an existing vcpkg worktree.
commit=dd3097e305afa53f7b4312371f62058d2e665320
export VCPKG_ROOT="${BENCHDIVE_VCPKG:-$root/.cache/vcpkg}"
export CMAKE_TOOLCHAIN_FILE="$VCPKG_ROOT/scripts/buildsystems/vcpkg.cmake"
if [[ ! -d "$VCPKG_ROOT" ]]; then
    git clone --no-checkout https://github.com/microsoft/vcpkg.git "$VCPKG_ROOT"
    git -C "$VCPKG_ROOT" checkout --detach "$commit"
fi
[[ "$(git -C "$VCPKG_ROOT" rev-parse HEAD)" == "$commit" ]] || {
    echo "Expected vcpkg $commit at $VCPKG_ROOT" >&2; exit 1; }
if [[ ! -x "$VCPKG_ROOT/vcpkg" ]]; then "$VCPKG_ROOT/bootstrap-vcpkg.sh" -disableMetrics; fi

install_package() { python -m pip install "$@"; }
install_package setuptools==75.8.2 setuptools-scm==8.1.0 wheel==0.42.0 toml==0.10.2
install_package --no-build-isolation flatdict==4.0.1
install_package --index-url https://download.pytorch.org/whl/cu128 torch==2.7.0+cu128 torchvision==0.22.0+cu128
install_package --extra-index-url https://pypi.nvidia.com --no-build-isolation \
    'isaaclab[isaacsim,all]==2.3.0' 'isaacsim[all,extscache]==5.1.0.0' \
    torch==2.7.0+cu128 torchvision==0.22.0+cu128 -r requirements-offline.txt \
    transforms3d==0.4.2 trimesh==4.5.1 warp-lang==1.9.1 numpy-quaternion==2024.0.10 \
    wildmeshing==0.4.1 tetgen==0.8.4 polyscope==2.5.0 pybind11==2.13.6 mypy==1.16.1 \
    scikit-image==0.24.0 scipy==1.15.3 decorator==5.2.1 omegaconf pyyaml tqdm nvidia-ml-py psutil debugpy
install_package --no-deps 'torch-scatter==2.1.2+pt27cu128' \
    --find-links https://data.pyg.org/whl/torch-2.7.0+cu128.html --only-binary=:all:
install_package --no-build-isolation --no-deps -e "$src/tacex" -e "$src/tacex_assets"
# The vendored build hook compiles the CUDA backend and installs pyuipc in this env.
install_package --no-build-isolation --no-deps -e "$src/tacex_uipc"
"$root/scripts/install_sim.sh" --check
