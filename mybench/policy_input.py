"""Adapt public sensors to a flat RGB policy observation, without a training dependency."""
import numpy as np


def _array(tensor):
    return tensor.detach().cpu().numpy() if hasattr(tensor, "detach") else np.asarray(tensor)


def inputs(obs):
    """The policy only receives the public sensors and task instruction."""
    touch = "tactile" in obs
    return {
        "prompt": obs["prompt_en"],
        "observation/state": _array(obs["embodiment"]["joint"])[:8].astype(np.float32),
        "observation/head_rgb": _array(obs["observation"]["head"]["rgb"]),
        "observation/wrist_rgb": _array(obs["observation"]["wrist"]["rgb"]),
        # Identical to the mixed-batch training adapter. For B the transform
        # masks both sensor streams, and receives no measured tactile values.
        "observation/tactile_present": touch,
        **{f"observation/{side}_tactile_rgb": (
               _array(obs["tactile"][side + "_tactile"]["rgb"]) if touch
               else np.zeros((240, 320, 3), dtype=np.uint8))
           for side in ("left", "right")},
    }
