"""Task definitions and reproducible matched blocks of trials. No simulator import."""
from dataclasses import asdict, dataclass
from functools import lru_cache
from itertools import product
import os

import numpy as np

from .geometry import HEIGHT, TABLE, SHELF_TOP
from .prompts import instruction, variant_for

# The CLI selects the historical geometry only when opening a v1 archive.
if os.environ.get("MYBENCH_ARCHIVE_V1") == "1":
    from . import legacy_assets as assets
    from .legacy_assets import TASKS
else:
    from . import TASKS
    from . import geometry as assets

LENGTH, COM_OFFSET = assets.LENGTH, assets.COM_OFFSET
REF_PITCH = assets.REF_PITCH
SHELF_SIZE, SHELF_INSET = assets.SHELF_SIZE, assets.SHELF_INSET
DATA_VERSION = 1 if assets.VERSION == 1 else (2 if os.getenv("MYBENCH_ARCHIVE_V2") == "1" else 3)
A_SEEDS = range(55, 73)
B_SEEDS = range(101, 106)

PROMPTS = {
    "A": ("将待分拣物块放到与其重心位置相同的参考物块旁边。",
          "Place the object next to the reference object with the same center of mass position."),
    "stable": ("将货物放到货架上，使其保持稳定。",
               "Place the object on the shelf so that it remains stable after release."),
    "drop": ("将货物放到货架上，使其在释放后自行掉落。",
             "Place the object on the shelf so that it falls off on its own after release."),
}
COMS = (-1, 0, 1)
SIDES = (-1, 1)
# X is depth away from the arm base. Y is left/right from the head camera.


@dataclass(frozen=True)
class Case:
    task: str
    com: int = 0
    side: int = 0
    drop: bool = False

    def __post_init__(self):
        if self.task not in TASKS or self.com not in COMS:
            raise ValueError("invalid task or centre of mass")
        if self.task in ("B", "eval"):
            if self.side not in SIDES:
                raise ValueError("partial support must be on the left or right")
        elif self.side != 0 or (self.task == "C" and self.com != 0):
            raise ValueError("invalid mass or support for this task")
        if self.drop and (not self.com or not (self.task == "B" or
                                                (DATA_VERSION == 3 and self.task == "eval"))):
            raise ValueError("only offset cargo on a support may receive the drop instruction")

    @property
    def prompt(self):
        if DATA_VERSION == 3:
            return instruction(self.task, self.drop, 0)
        if self.task == "A":
            return PROMPTS["A"]
        if self.legacy_platform:
            return assets.PLATFORM_PROMPTS[self.drop]
        return PROMPTS["drop" if self.drop else "stable"]

    @property
    def legacy_platform(self):
        return assets.VERSION == 1 and self.task == "B"

    @property
    def marked(self):
        """Only the manipulated parcel in B carries a visual CoM band."""
        return self.task == "B"

    @property
    def with_touch(self):
        return self.task != "B"

    @property
    def turn(self):
        """Oracle only. Never use to compute reward or policy observations."""
        return bool(self.side and self.com and ((self.com != self.side) != self.drop))

    @property
    def key(self):
        return f"{self.task}_{self.com:+d}_{self.side:+d}_{'drop' if self.drop else 'stable'}"


def cases(task: str):
    if task == "A":
        return [Case("A", c) for c in COMS]
    if task == "B" or (task == "eval" and DATA_VERSION == 3):
        return [Case(task, c, s, d) for c, s in product((-1, 1, 0), SIDES)
                for d in ([False, True] if c else [False])]
    if task == "C" and assets.VERSION == 1:
        return [Case("C")]
    if task == "eval":
        return [Case("eval", c, s) for c, s in product((-1, 1, 0), SIDES)]
    raise ValueError(task)


@dataclass(frozen=True)
class Scene:
    case: Case
    seed: int
    pick: tuple[float, float, float]
    target: tuple[float, float, float]  # geometric centre at release
    support: tuple[float, float, float] | None
    size: tuple[float, float, float] | None
    reference_order: tuple[int, ...] = ()
    references: tuple[tuple[float, ...], ...] = ()

    @property
    def prompt(self):
        if DATA_VERSION < 3:
            return self.case.prompt
        variant = variant_for(self.case.task, self.seed, self.reference_order, training_layouts())
        return instruction(self.case.task, self.case.drop, variant)

    def audit(self):
        data = asdict(self)
        if assets.VERSION == 1:
            data["platform_id"] = assets.PLATFORM_SIZES.index(self.size) if self.case.legacy_platform else 0
        else:
            data["rack_side"] = self.rack_side
        return data

    @property
    def rack_side(self):
        return 0 if self.case.legacy_platform else self.case.side

    @property
    def surface_z(self):
        return self.target[2] - HEIGHT / 2

    @property
    def support_interval(self):
        if self.support is None:
            return None
        y, half = self.support[1], self.size[1] / 2
        return y - half, y + half


def scene(case: Case, seed: int) -> Scene:
    """One seed per intervention group. All random layout variables are shared."""
    rng = np.random.default_rng([seed, TASKS.index(case.task), 221])
    pick = (rng.uniform(0.335, 0.365), rng.uniform(-0.035, 0.035), TABLE + HEIGHT / 2)
    x, y = rng.uniform(0.537, 0.568), rng.uniform(-0.020, 0.020)
    if case.task == "A":
        order = tuple(int(i) for i in rng.permutation(COMS))
        refs = tuple((x+0.089, y+s*REF_PITCH, TABLE+HEIGHT/2) for s in COMS)
        tgt = (x-0.025, refs[order.index(case.com)][1], TABLE+HEIGHT/2)
        return Scene(case, seed, pick, tgt, None, None, order, refs)
    size, top, inset = SHELF_SIZE, SHELF_TOP, SHELF_INSET
    if case.legacy_platform:
        size = assets.PLATFORM_SIZES[rng.integers(len(assets.PLATFORM_SIZES))]
        top = TABLE + size[2]
        inset = rng.uniform(0.010, 0.014)
    elif assets.VERSION == 1 and case.task == "eval":
        size = assets.SHORT_SHELF
    # The whole deck shifts to the supported side. Its outside edge carries
    # the stop, while the open edge extends just past the cargo centre.
    side = case.side
    support_y = y + side * (size[1]/2 - inset)
    if side and not 0 < inset < COM_OFFSET < LENGTH/2:
        raise ValueError("Invalid support geometry")
    return Scene(case, seed, pick, (x, y, top+HEIGHT/2), (x, support_y, top-size[2]/2), size)


@lru_cache(maxsize=1)
def training_layouts():
    # These consecutive seeds contain three instances of every permutation.
    layouts = {}
    for seed in A_SEEDS:
        order = scene(Case("A"), seed).reference_order
        layouts.setdefault(("A", order), []).append(seed)
    if len(layouts) != 6 or any(len(group) != 3 for group in layouts.values()):
        raise ValueError("Unbalanced A layout seeds")
    layouts["B", ()] = B_SEEDS
    return layouts


def schedule(task="all", seed=0, groups=1, shard=(0, 1), case_key=None):
    """Partition by trial with stable group membership irrespective of sharding."""
    part, total = shard
    if seed < 0 or groups <= 0 or not (0 <= part < total):
        raise ValueError("Expected seed >= 0, groups > 0 and 0 <= shard index < count")
    if task == "tutorials":
        if DATA_VERSION != 3 or seed or groups != 1 or case_key:
            raise ValueError("tutorials uses fixed v3 training layouts, without --seed or --case")
        # A varies only the centre of mass. B varies only the requested outcome.
        demos = [scene(c, A_SEEDS[0]) for c in cases("A")]
        demos += [scene(Case("B", -1, 1, drop), B_SEEDS[0]) for drop in (False, True)]
        return demos[part::total]
    if task == "ab20":
        if DATA_VERSION != 3 or seed != 1000 or groups != 1 or case_key:
            raise ValueError("ab20 uses v3 with --seed 1000 and one group, without --case.")
        # Selected by permutation and target slot only. Each (CoM, slot) appears
        # once, with a second centre/centre trial. All layouts are held out.
        samples = [(1000, 0), (1001, 0), (1003, -1), (1004, -1), (1005, 1),
                   (1006, 0), (1009, -1), (1012, 1), (1013, 1), (1016, 0)]
        a = [scene(Case("A", com), n) for n, com in samples]
        b = [scene(c, seed) for c in cases("B")]
        # With eight GPUs, alternate tasks within each shard and spread B pairs.
        return (a[:8] + b[:8] + a[8:] + b[8:])[part::total]
    if task == "train104":
        if DATA_VERSION != 3 or seed or groups != 1 or case_key:
            raise ValueError("train104 is a fixed v3 split. Only --shard may subdivide it.")
        training_layouts()
        a = [scene(c, i) for i in A_SEEDS for c in cases("A")]
        b = [scene(c, i) for i in B_SEEDS for c in cases("B")]
        # Start with a complete A layout plus both B goals and a centered load.
        first = a[:3] + b[:4] + b[8:9]
        rest = a[3:] + b[4:8] + b[9:]
        # Fixed shuffle gives every GPU 6–7 A trials and 2–3 long turns
        # after the pilot, using the same split when resuming on fewer cards.
        np.random.default_rng(26384).shuffle(rest)
        return (first + rest)[part::total]
    tasks = TASKS if task in ("all", "train") else (task,)
    if task == "train":
        tasks = tuple(t for t in tasks if t != "eval")
    selected = [c for t in tasks for c in cases(t) if case_key is None or c.key == case_key]
    if not selected:
        raise ValueError("Unknown case for this task. Use './bench plan' to list case keys.")
    return [scene(c, seed+g) for g in range(groups) for j, c in enumerate(selected)
            if (g*len(selected)+j) % total == part]
