#!/usr/bin/env bash
# Single host, eight physical GPUs. Pilot is a subset of the full split.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mode="${1:-full}"
case "$mode" in
    pilot) parts=104 ;;
    full) parts=8 ;;
    *) echo "Usage: $0 [pilot|full] [gpu ...]" >&2; exit 2 ;;
esac
if (( $# )); then shift; fi
if (( ! $# )); then set -- 0 1 2 3 4 5 6 7; fi
logs="data/shelf104/logs/$(date +%Y%m%d-%H%M%S)-$mode"
mkdir -p "$logs"
echo "Logs: $logs"
pids=()
declare -A seen=()
for gpu in "$@"; do
    if [[ ! $gpu =~ ^[0-7]$ || -n ${seen[$gpu]:-} ]]; then
        echo "Expected distinct GPU numbers in 0..7" >&2; exit 2
    fi
    seen[$gpu]=1
done
for gpu in "$@"; do
    (
        export CUDA_DEVICE_ORDER=PCI_BUS_ID
        export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1
        affinity=()
        if grep -qE '^Cpus_allowed_list:[[:space:]]+0-263$' /proc/self/status; then
            affinity=(taskset -c "$((gpu*33))-$((gpu*33+32))")
        fi
        exec "${affinity[@]}" ./bench collect --task train104 --mass-g 600 --gpu "$gpu" --shard "$gpu/$parts"
    ) > "$logs/gpu$gpu.log" 2>&1 &
    pids+=("$!")
    echo "GPU $gpu worker $!"
done
status=0
for pid in "${pids[@]}"; do
    if ! wait "$pid"; then echo "Check worker $pid in $logs"; status=1; fi
done
exit "$status"
