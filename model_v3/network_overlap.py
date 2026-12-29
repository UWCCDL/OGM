"""Draw what associative overlap (m) means, on a small network: the same network
twice, with a trauma memory that has 2 or 16 features from the shared pool.

    python network_overlap.py        # from model_v3/; writes plots/v3.2/network_overlap.png

A drawing of the network's structure only: it runs no simulation. The network is
built by model.py with v3.2's features (3 per group, 2 per memory from a pool of 50),
but with 6 groups of 6 memories instead of 155 of 20. The pool stays at 50 so that a
memory is as likely to share a feature with the trauma memory as in the main runs.

Red: the trauma memory. Teal: memories outside its group that share a pool feature with
it. Grey: every other memory, its own group included. Line: the two memories share at
least one feature. The figure has no legend, so its caption needs to say this.
"""
import math
import os
import random
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np

import experiments
import model

LEVELS = [2, 16]            # m in each panel
OWN_TURN = 0.72              # turns the trauma's group so that few links cross its memories
GROUPS, SIZE = 6, 6         # ordinary groups, memories per group
POOL, PER_NODE, GROUP_FEATURES = 50, 5, experiments.BASE["group_features"]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots", "v3.2", "network_overlap.png")

SURFACE, INK = "#fcfcfb", "#0b0b0b"
TRAUMA, REACHED, PLAIN, LINK = "#d0453a", "#1f7f7a", "#c3c2b7", "#898781"


def expected(m):
    """Chance that an ordinary memory has at least one of the trauma's m pool features."""
    k = PER_NODE - GROUP_FEATURES
    return 1 - math.comb(POOL - m, k) / math.comb(POOL, k)


def build(seed):
    """Every memory's features, the trauma memory, and its pool features in a fixed
    order: panel m uses the first m, so the panels differ only in the ones added."""
    random.seed(seed)
    net = model.Memory(GROUPS * SIZE, n_features=POOL, features_per_node=PER_NODE, num_groups=GROUPS,
                       group_features=GROUP_FEATURES, max_assoc_strength=experiments.BASE["max_assoc_strength"])
    net.add_memories(SIZE, trauma=-50, overlap=max(LEVELS))
    trauma = next(iter(net.trauma_nodes))
    pool = sorted(f for f in net.node_features[trauma] if f < POOL)
    random.shuffle(pool)
    return net, trauma, pool


def reached(net, pool, m):
    """Memories outside the trauma's group that share a pool feature with it."""
    return {n for n in range(GROUPS * SIZE) if net.node_features[n] & set(pool[:m])}


def typical_seed():
    """The first network in which both panels reach as many memories as expected on average."""
    target = [round(expected(m) * GROUPS * SIZE) for m in LEVELS]
    for seed in range(10_000):
        net, _, pool = build(seed)
        if [len(reached(net, pool, m)) for m in LEVELS] == target:
            return seed
    raise RuntimeError("no typical network found")


def layout(net, trauma):
    """The trauma's group in the middle, the others in a ring around it."""
    pos = {}
    for g, info in net.groups.items():
        centre = np.zeros(2)
        if g < GROUPS:
            a = math.pi / 2 + 2 * math.pi * g / GROUPS
            centre = 1.0 * np.array([math.cos(a), math.sin(a)])
        members = [n for n in info["members"] if n != trauma]
        for k, n in enumerate(members):
            turn = OWN_TURN if g == GROUPS else 0.5 * (g % 2)
            a = math.pi / 2 + 2 * math.pi * (k + turn) / len(members)
            pos[n] = centre + 0.27 * np.array([math.cos(a), math.sin(a)])
    pos[trauma] = np.zeros(2)
    return pos


def main():
    seed = typical_seed()
    net, trauma, pool = build(seed)
    pos = layout(net, trauma)
    fig, axes = plt.subplots(1, len(LEVELS), figsize=(4.8, 2.6), facecolor=SURFACE)   # LNCS text width
    for ax, m in zip(axes, LEVELS):
        feats = dict(net.node_features)
        feats[trauma] = {f for f in feats[trauma] if f >= POOL} | set(pool[:m])
        hit = reached(net, pool, m)
        for a, b in combinations(feats, 2):
            if not feats[a] & feats[b]:
                continue
            strong = trauma in (a, b) and (a in hit or b in hit)
            same = net.node_group[a] == net.node_group[b]
            ax.plot(*zip(pos[a], pos[b]), solid_capstyle="round", color=REACHED if strong else LINK,
                    lw=0.9 if strong else 0.4, alpha=0.8 if strong else 0.45 if same else 0.18,
                    zorder=2 if strong else 1)
        for n, p in pos.items():
            if n == trauma:
                ax.scatter(*p, s=75, color=TRAUMA, edgecolors=INK, linewidths=1.3, zorder=5)
            else:
                ax.scatter(*p, s=26, color=REACHED if n in hit else PLAIN, edgecolors=SURFACE, linewidths=0.6, zorder=4)
        ax.set_title(f"$m = {m}$", fontsize=9, color=INK, pad=3)
        ax.set(xlim=(-1.33, 1.33), ylim=(-1.33, 1.33), aspect="equal")
        ax.axis("off")
        print(f"m={m}: {len(hit)}/{GROUPS * SIZE} reached ({len(hit) / (GROUPS * SIZE):.0%}; expected {expected(m):.0%})")

    fig.subplots_adjust(left=0.01, right=0.99, top=0.92, bottom=0.01, wspace=0.03)
    fig.savefig(OUT, dpi=400, facecolor=SURFACE)
    print("seed", seed, "->", OUT)


if __name__ == "__main__":
    main()
