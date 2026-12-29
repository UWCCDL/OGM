"""Draw what a specific and a general answer are: two retrievals by v3.2's agent on
the small network of network_overlap.py, one that searches on and one that stops at
the cue.

    python network_search.py         # from model_v3/; writes plots/v3.2/network_search.png

Both searches are simulated with model.py and v3.2's protocol: warm-up, the trauma's
first recall, then ordinary retrievals. The network is smaller (as in
network_overlap.py), so two settings are scaled to keep searches like those of the main
runs, which visit 4.4 groups on average and leave a group unfinished before the last
one 99% of the time (m = 2):
- MAX_STEPS 15 instead of 50: 2.5 groups' worth of memories in both.
- LINK_STRENGTH (S) 2.5 instead of 5: features are carried by fewer memories here, so
  S = 5 would tie groups so tightly that searches finish nearly every one. With 2.5
  they visit 4.3 groups and leave one unfinished 98% of the time.
The specific answer comes from an agent whose trauma memory has m = 2, the general one
from an agent with m = 16. Each panel shows the first retrieval, to the same cue, that
is typical of that agent in the main runs (typical) and can be drawn without arrows
running over other memories (readable).

Diamond: the cue (a group's shared features, not a memory). Arrows: the search, from
light (first step) to dark (last). Ring: where it stopped, which is the answer (blue
specific, orange general, as in the other figures). Red: the trauma memory.
"""
import os
import random
from collections import Counter
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np

import experiments
import model
import network_overlap as small

LEVELS = {"specific": 2, "general": 16}     # answer drawn -> m of the agent that gives it
CUE = 1                     # group cued in both panels
MAX_STEPS = 15              # memories per search
LINK_STRENGTH = 2.5         # maximum associative strength S
AFTER = 50                  # retrievals after the trauma before one is picked
MEASURED = 600
SEED = 0
OUT = os.path.join(os.path.dirname(small.OUT), "network_search.png")

COLORS = {"specific": "#2a78d6", "general": "#eb6834"}
CFG = {**experiments.BASE, **experiments.VERSIONS["v3.2"]}


def simulate(m, seed=SEED):
    """The full protocol on the small network, trauma memory with m pool features.
    Returns the network and one (cue group, outcome, memories visited) per retrieval
    after the trauma's first recall."""
    _, _, pool = small.build(small.typical_seed())
    random.seed(small.typical_seed())       # the same ordinary memories as in Fig. 1
    net = model.Memory(small.GROUPS * small.SIZE, n_features=small.POOL, features_per_node=small.PER_NODE,
                       num_groups=small.GROUPS, group_features=small.GROUP_FEATURES,
                       max_assoc_strength=LINK_STRENGTH, choice_temp=CFG["choice_temp"])
    structure = random.getstate()
    net.cue_noise = CFG["cue_noise"]        # drawn after the network, which stays that of Fig. 1
    net._draw_cue_noise(range(small.GROUPS * small.SIZE))
    agent = model.FeatureAgent(net, alpha_psi=CFG["alpha_psi"], alpha_w=CFG["alpha_w"], gamma=CFG["gamma"],
                               temp=CFG["temp"], constant_feature=CFG["constant_feature"],
                               normalized=CFG["normalized"])
    sim = model.Simulator(agent, net)
    random.seed(seed)
    sim.warm_up(CFG["warmup"], MAX_STEPS, time=CFG["trace_time"])
    run = random.getstate()
    random.setstate(structure)              # ... and the same trauma group
    net.add_memories(small.SIZE, trauma=CFG["trauma_valence"], overlap=max(small.LEVELS))
    random.setstate(run)
    trauma = next(iter(net.trauma_nodes))
    keep_first(net, trauma, pool, m)
    sim.run(1, MAX_STEPS, time=CFG["trace_time"], cue=net.node_group[trauma], start=trauma)
    sim.run(MEASURED - 1, MAX_STEPS, time=CFG["trace_time"])
    return net, list(zip(sim.cue_groups, sim.outcomes, sim.record))[1:]


def keep_first(net, trauma, pool, m):
    """Cut the trauma memory's pool features to the first m and redo its links."""
    dropped = set(pool[m:])
    net.node_features[trauma] = net.node_features[trauma] - dropped
    for f in dropped:
        net.feature_fan[f] -= 1
        net.feature_nodes[f].remove(trauma)
    for n in list(net.graph.neighbors(trauma)):
        net.graph.remove_edge(trauma, n)
    for n in net.node_features:
        w = net._edge_weight(net.node_features[trauma], net.node_features[n]) if n != trauma else None
        if w is not None:
            net.graph.add_edge(trauma, n, w)


def typical(path, group):
    """Whether a specific search looks like those of the main runs: it reaches the cap,
    visits 4 groups, leaves the cued one unfinished, does not come back to a group (99%
    do not), and stays out of the trauma's group."""
    seq = [group[n] for n in path]
    visits = [g for k, g in enumerate(seq) if k == 0 or g != seq[k - 1]]
    return (len(path) == MAX_STEPS and len(visits) == len(set(visits)) == 4
            and seq.count(CUE) < small.SIZE and small.GROUPS not in seq)


def readable(path, pos):
    """Whether no arrow of the search would run over a memory it does not connect."""
    return not any(passes(pos[a], pos[b], pos[n], near=0.06)
                   for a, b in zip(path, path[1:]) for n in pos if n not in (a, b))


def usual_search(net, log, answer, pos):
    """The retrieval to draw: the first typical and readable one with this answer to the
    cue, once AFTER have passed; checks that it is the agent's usual answer."""
    counts = Counter(o for g, o, _ in log if g != small.GROUPS)
    print(f"{answer}: m={LEVELS[answer]}, answers to ordinary cues {dict(counts)}")
    assert counts.most_common(1)[0][0] == answer, "not this agent's usual answer"
    return next(path for g, o, path in log[AFTER:]
                if g == CUE and o == answer
                and (o == "general" or typical(path, net.node_group) and readable(path, pos)))


def passes(a, b, point, near=0.08):
    """Whether the straight line from a to b runs within `near` of point."""
    t = np.clip((point - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
    return np.linalg.norm(a + t * (b - a) - point) < near


def shade(x):
    """Arrow colour from the first step (x = 0, light blue) to the last (1, dark blue)."""
    return plt.matplotlib.colors.LinearSegmentedColormap.from_list("steps", ["#9cc3f0", "#2a78d6", "#0d3c78"])(x)


def main():
    fig, axes = plt.subplots(1, 2, figsize=(4.8, 2.6), facecolor=small.SURFACE)
    for ax, (answer, m) in zip(axes, LEVELS.items()):
        net, log = simulate(m)
        trauma = next(iter(net.trauma_nodes))
        pos = small.layout(net, trauma)
        path = usual_search(net, log, answer, pos)
        print("  path", path, [net.node_group[n] for n in path])
        cue = np.mean([pos[n] for n in net.groups[CUE]["members"]], axis=0)
        for a, b in combinations(net.node_features, 2):
            if net.node_features[a] & net.node_features[b]:
                same = net.node_group[a] == net.node_group[b]
                ax.plot(*zip(pos[a], pos[b]), color=small.LINK, lw=0.4, alpha=0.45 if same else 0.15, zorder=1)
        for n, p in pos.items():
            hot = n in path
            ax.scatter(*p, s=75 if n == trauma else 26, color=small.TRAUMA if n == trauma else COLORS[answer] if hot
                       else small.PLAIN, edgecolors=small.INK if n == trauma else small.SURFACE,
                       linewidths=1.3 if n == trauma else 0.6, zorder=4)
        steps = [cue] + [pos[n] for n in path]
        for k, (a, b) in enumerate(zip(steps, steps[1:])):
            # bend an arrow that would run through the cue: the search never goes back there
            # (just enough to clear it: 0.12 from the cue)
            off = abs(np.cross(b - a, cue - a)) / np.linalg.norm(b - a)
            bend = 2 * (0.12 - off) / np.linalg.norm(b - a) if k and passes(a, b, cue) else 0
            ax.annotate("", xy=b, xytext=a, zorder=5, arrowprops=dict(
                arrowstyle="-|>", color=shade(k / max(len(steps) - 2, 1)), lw=1.0, shrinkA=3, mutation_scale=5.5,
                shrinkB=6.4 if k == len(steps) - 2 else 3.2, connectionstyle=f"arc3,rad={bend}"))
        ax.scatter(*cue, s=30, marker="D", color=small.INK, edgecolors=small.SURFACE, linewidths=0.6, zorder=6)
        ax.scatter(*steps[-1], s=130, facecolors="none", edgecolors=COLORS[answer], linewidths=1.6, zorder=7)
        ax.set_title(answer, fontsize=9, color=small.INK, pad=3)
        ax.set(xlim=(-1.33, 1.33), ylim=(-1.33, 1.33), aspect="equal")
        ax.axis("off")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.92, bottom=0.01, wspace=0.03)
    fig.savefig(OUT, dpi=400, facecolor=small.SURFACE)
    print("->", OUT)


if __name__ == "__main__":
    main()
