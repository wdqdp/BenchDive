from collections import Counter
from itertools import product

import numpy as np

from mybench.protocol import COMS, schedule
from mybench.policy_input import inputs


def test_ab20_coverage_and_partitions():
    layouts = schedule("ab20", 1000)
    shards = [schedule("ab20", 1000, shard=(i, 8)) for i in range(8)]
    assert len(layouts) == len(set(layouts)) == 20
    assert Counter(layouts) == Counter(s for shard in shards for s in shard)
    a = [s for s in layouts if s.case.task == "A"]
    b = [s for s in layouts if s.case.task == "B"]
    assert len(set(s.seed for s in a)) == 10
    assert len(set(s.reference_order for s in a)) == 6
    assert len(set(s.prompt for s in a)) == 3
    pairs = [(s.case.com, s.reference_order.index(s.case.com)-1) for s in a]
    assert Counter(pairs) == Counter([*product(COMS, COMS), (0, 0)])
    assert b == schedule("B", 1000)
    assert all(s.case.with_touch and not s.case.marked for s in a)
    assert all(not s.case.with_touch and s.case.marked for s in b)
    assert not {s.seed for s in layouts} & {s.seed for s in schedule("train104")}


def test_online_sensor_masks_follow_public_streams():
    image = np.full((240, 320, 3), 67, dtype=np.uint8)
    obs = {"prompt_en": "instruction", "embodiment": {"joint": np.arange(9)},
           "observation": {"head": {"rgb": image}, "wrist": {"rgb": image}}}
    without = inputs(obs)
    assert not without["observation/tactile_present"]
    obs["tactile"] = {s + "_tactile": {"rgb": image} for s in ("left", "right")}
    with_touch = inputs(obs)
    assert with_touch["observation/tactile_present"]
    for s in ("left", "right"):
        key = f"observation/{s}_tactile_rgb"
        np.testing.assert_array_equal(without[key], np.zeros_like(image))
        np.testing.assert_array_equal(with_touch[key], image)
