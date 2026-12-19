"""Bilingual instructions for the 600 g shelf data and online evaluation."""

import numpy as np

MATCH = (
    ('参考物块上的黄色标记表示其重心位置。将待分拣物块放到与其重心位置相同的参考物块旁边。',
     'The yellow marks show where the reference blocks’ centers of mass are. Place the block next to the reference block with the same relative center-of-mass position.'),
    ('每个参考物块的重心位置都由黄色条带标出。找到与待分拣物块重心位置一致的参考物块，将待分拣物块放在它旁边。',
     'A yellow stripe marks the center of mass of each reference block. Find the reference block whose center of mass is in the same relative position as that of the block to be sorted. Place the block beside it.'),
    ('黄色条带标示了各参考物块的重心位置。按照重心位置对物块进行分类，将待分拣物块放到对应的参考物块旁。',
     'The yellow stripes indicate the centers of mass of the reference blocks. Sort the block by the location of its center of mass and place it next to the matching reference block.'),
)

SHELF_CN = (
    ('货物上的黄色标记表示其重心位置。',
     '将货物放到货架上，使其保持稳定。',
     '将货物放到货架上，使其在释放后自行掉落。'),
    ('货物的重心位置由黄色条带标出。',
     '把货物放上货架，确保松开夹爪后货物仍然稳定。',
     '把货物放上货架，确保松开夹爪后货物自行掉落。'),
    ('黄色条带标示了货物的重心位置。',
     '将货物稳稳地放置在货架上。',
     '将货物放置在货架上，让它在松手后自行掉下来。'),
    ('货物上的黄色条带代表其重心位置。',
     '请把货物放到货架上，并保证它不会掉下来。',
     '请把货物放到货架上，使它在松手后从货架上自行掉下来。'),
    ('黄色标记所在的位置是货物的重心位置。',
     '把货物摆放到货架上，松开后货物应稳定地留在架上。',
     '把货物摆放到货架上，松开后货物应自行从架上掉落。'),
)

SHELF_EN = (
    ('The yellow mark on the package indicates its center of mass.',
     'Place the package on the shelf so that it remains stable.',
     'Place the package on the shelf so that it falls off on its own after release.'),
    ('A yellow stripe marks the package’s center of mass.',
     'Put the package on the shelf and make sure it stays stable when the gripper opens.',
     'Put the package on the shelf and make sure it falls off on its own when the gripper opens.'),
    ('The yellow stripe indicates the location of the package’s center of mass.',
     'Set the package securely on the shelf.',
     'Set the package on the shelf so it falls off by itself once you let go.'),
    ('The yellow stripe on the package shows where its center of mass is.',
     'Please put the package on the shelf and make sure it does not fall off.',
     'Please put the package on the shelf so it falls off on its own after you let go.'),
    ('The package’s center of mass is at the yellow mark.',
     'Position the package on the shelf so it stays securely in place after release.',
     'Position the package on the shelf so it falls off by itself after release.'),
)


def instruction(task, drop, variant):
    if task == "A":
        return MATCH[variant]
    cn, en = SHELF_CN[variant], SHELF_EN[variant]
    i = 2 if drop else 1
    if task == "B":
        return cn[0] + cn[i], en[0] + " " + en[i]
    return cn[i], en[i]


def variant_for(task, seed, order, training_layouts):
    # Share the wording within a layout so neither CoM nor rotation can be
    # inferred from template choice. Shuffle independently of scene sampling.
    group = training_layouts.get((task, order), ())
    count = len(MATCH) if task == "A" else len(SHELF_CN)
    if seed in group:
        rng = np.random.default_rng([20261217, *(c + 1 for c in order)])
        return int(rng.permutation(count)[group.index(seed)])
    return int(np.random.default_rng([seed, 9127]).integers(count))

