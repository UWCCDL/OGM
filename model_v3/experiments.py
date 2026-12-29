"""Run the model v3 experiments (v3.1 or v3.2) and save trial-level results for the notebooks.

Two versions share this code; choose one with --version.

v3.1  elaboration  A constant feature ("retrieval in general", present in every
                   memory) and normalized learning (each experience's learning is
                   shared equally among the features in mind). Runs vary the
                   trauma memory's elaboration: its number of distinctive
                   features. The fewer it has, the more of the blame lands on
                   retrieval in general. The network grows by one group per
                   retrieval.
v3.2  overlap      No constant feature and a plain delta rule (every active
                   feature learns at the full rate). Runs vary the trauma
                   memory's associative overlap: its number of features shared
                   with ordinary memories (from the shared pool). Blame on them
                   lowers the value of every search that expects them. The
                   network has a fixed size, and the warm-up is long enough for
                   the agent to learn it. Links from a cue to its group's
                   memories carry the same fixed noise as links between
                   memories (v3.1: none).

Protocol (every run)
--------------------
1. Build a memory network with no trauma memory.
2. Healthy warm-up: WARMUP retrievals, so the agent learns what specific
   memories are worth.
3. Trauma onset: a new 20-memory group whose first memory has valence
   TRAUMA_VALENCE, made of its group's features plus ELABORATION distinctive
   features and OVERLAP shared features (the version's manipulation varies
   one of them; the other is held fixed).
4. MEASURED retrievals. The first is the trauma's first recall: it is cued
   by the trauma group and brings the trauma memory to mind (the agent then
   learns and decides as usual). Every later retrieval is cued by a random
   group, the trauma's included: the trauma gets no special access.
   cue = "trauma" when the trauma group was the cue, otherwise "other".

In the intervention experiment, measured retrievals INTERVENTION_AT + 1 ..
INTERVENTION_AT + N are forced specific retrievals (cue = "forced"): each is
cued by a random non-trauma group and its first step lands on a random
memory of that group (the same mechanism as the first recall); the agent
then learns and decides as usual. Up to INTERVENTION_AT the run is identical
to the matching spectrum run. In the targeted experiment (v3.2) each forced
retrieval instead starts at a random ordinary memory, outside the trauma
group, that carries at least one of the trauma memory's shared features (cued
by that memory's group); the search may then go on to the trauma memory.

With GROWTH, the network grows by one DELTA-memory group after every
retrieval; without it, it keeps its starting size (plus the trauma group).

Experiments
-----------
A level is the value of the version's manipulation (elaboration or overlap).

main         The two MAIN_LEVELS at DEFAULT_DECAY (0: learned values do not
             fade); the other DECAY_RATES show what letting them fade adds.
spectrum     SPECTRUM_LEVELS at the main settings.
runlength    RUNLENGTH_LEVELS with a longer measured phase (LONG_MEASURED).
             Same seeds, so each run continues the matching default-length
             run exactly.
intervention INTERVENTION_LEVELS x INTERVENTION_DOSES forced specific
             retrievals, starting after INTERVENTION_AT measured retrievals.
targeted     TARGETED_LEVELS x INTERVENTION_DOSES forced specific retrievals
             of memories that share content with the trauma (v3.2 only).

A condition is (level, decay_rate, trauma_valence), plus the number of forced
retrievals for the intervention (and "shared" for the targeted one); conditions shared between experiments are
run once.

"Goes general" (an episode): with EPISODE "consecutive", general answers to
other cues spanning at least 50 measured retrievals; with "window", more than
half of 50 consecutive answers to other cues general.

Output (in data/<version>/, or data_quick/<version>/ with --quick)
------
trials.csv   one row per retrieval: the level (column `elaboration` or
             `overlap`), decay_rate, trauma_valence, seed, run_length (measured
             retrievals in that run), n_forced (forced retrievals in that run,
             0 outside the intervention), forced_target (none / random /
             shared), phase (warmup / measured), trial, cue
             (trauma / other / forced), outcome (specific / general),
             stop_cause (agent_stop / dead_end / max_steps), length (memories
             visited), trauma_encounter, and - measured trials only - w_bias
             (the constant feature's weight; v3.1 only), w_trauma (mean weight
             on the trauma group's features) and, in v3.2, w_overlap (mean
             weight on the trauma memory's shared features).
params.json  the configuration below, so the notebooks can label everything.
thresholds.csv (--thresholds) for each trauma valence in THRESHOLD_VALENCES
             and seed, the run's tipping point found by bisection on the level
             (0 .. THRESHOLD_MAX): level_general and level_specific (the
             nearest levels seen to go general and to stay specific),
             threshold, status and runs. v3.1: threshold = the fewest
             distinctive features with which the run stays specific; status
             never (specific even with none) / always (general even with
             THRESHOLD_MAX). v3.2: threshold = the fewest shared features with
             which the run goes general; status never (specific even with
             THRESHOLD_MAX) / always (general even with none). Bisection
             assumes the outcome changes once along the level.
sensitivity.csv (--sensitivity, v3.2 only) the same bisection for each
             variant in SENSITIVITY (one network or learning setting changed
             from the defaults), at SENSITIVITY_VALENCES and SENSITIVITY_SEEDS
             seeds, plus each run's share of general answers over the last
             100 warm-up retrievals (pre_general, from its run with no overlap).
             The variant "default" reuses the main runs.
growth.csv   (--growth, v3.2 only) the same for the GROWTH variants: a new
             group of memories after every growth_every retrievals.
growth_runs.csv (--growth) the time course of the same runs at GROWTH_LEVELS, per
             GROWTH_BLOCK measured retrievals: answers to other cues (n, general),
             and the same for groups added after the trauma, split by whether the
             agent had searched the group before (new_unsearched, new_searched);
             w_overlap at the end of the block.
toy/toy.json (--toy, v3.1 only) the same model on a small network (TOY), at
             TOY elaborations with many seeds.
network/snapshots.json   (--snapshots) SNAPSHOT_RUNS (level, seed) re-run
             with the same seed: their outcomes and, at SNAPSHOT_TIMES, the
             network at the level of groups. Each run is checked against its
             cached CSV.
runs/<config hash>/   one CSV per (condition, seed). Runs already there are
             skipped, so an interrupted run resumes. The hash covers only the
             settings that change a run (RUN_KEYS); MODEL_VERSION marks
             changes to model.py.

Usage
-----
    python experiments.py --version v3.2                # every experiment (long: run in the background)
    python experiments.py --version v3.2 --quick        # tiny smoke test -> data_quick/v3.2/
    python experiments.py --version v3.1 --only main --workers 6 --seeds 5
    python experiments.py --version v3.2 --thresholds   # tipping point per trauma valence and seed
    python experiments.py --version v3.1 --snapshots    # real-network snapshots (after the spectrum runs)
    python experiments.py --version v3.1 --toy          # toy network
"""
import argparse
import hashlib
import json
import os
import random
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from tqdm import tqdm

import model

HERE = os.path.dirname(os.path.abspath(__file__))

# Settings shared by both versions.
BASE = {
    # memory network
    "group_features": 3,
    "max_assoc_strength": 5.0,
    "choice_temp": 1.0,         # softmax temperature of spreading activation
    "trace_time": 0.1,          # trace ageing per retrieval
    "delta": 20,                # memories per group (the trauma group, and each added group with growth)
    "max_steps": 50,
    "gamma": 0.99,
    "temp": 0.1,
    # protocol
    "measured": 600,
    "trauma_valence": -50,
    # value decay: every learned reward weight shrinks by this fraction per
    # retrieval (half-life ~69 retrievals at 0.01). Off by default: learned
    # values change only through learning.
    "default_decay": 0,
    "decay_rates": [0, 0.01, 0.02],     # what fading adds (main experiment)
    "n_seeds": 10,
    "long_measured": 1500,
    # forced-retrieval intervention
    "intervention_doses": [1, 3, 10, 30],    # forced specific retrievals in a row
    "intervention_at": 100,                  # measured retrievals before the first
    # tipping point by bisection (--thresholds)
    "threshold_valences": [-10, -15, -20, -25, -35, -50, -75, -100, -150, -200],
    # network snapshots (--snapshots)
    "snapshot_times": [0, 150, 300, 550],   # measured retrievals done
    "snapshot_group_links": 4,      # strongest links kept per group
}

VERSIONS = {
    "v3.1": {
        "model_version": "v3.1",    # change when model.py or the protocol changes what a run does
        "manipulation": "elaboration",
        "constant_feature": True,
        "normalized": True,         # learning budgets below are shared among the active features
        "alpha_psi": 0.6,           # (an ordinary memory, 5 features + constant: 0.1 per feature)
        "alpha_w": 0.3,             # (0.05 per feature)
        "n_memories": 100,
        "num_groups": 5,
        "growth": True,             # one new group after every retrieval
        "warmup": 150,
        "elaboration": 0,           # trauma memory's distinctive features (the manipulation)
        "overlap": 0,               # trauma memory's shared features (held at 0)
        "episode": "consecutive",
        # levels = distinctive features
        "main_levels": [0, 32],                       # poorly vs well elaborated
        "spectrum_levels": [0, 2, 4, 5, 6, 7, 8, 10, 12, 16, 32],
        "runlength_levels": [0, 4, 6, 8, 32],
        "intervention_levels": [0, 2, 4, 6],
        "targeted_levels": [],                        # no shared features to target
        "threshold_max": 128,
        "snapshot_runs": [[32, 0], [6, 0], [4, 0], [0, 0]],   # [level, seed]
    },
    "v3.2": {
        "model_version": "v3.2",
        "manipulation": "overlap",
        "constant_feature": False,
        "normalized": False,        # plain delta rule: every active feature learns at the full rate
        "cue_noise": True,          # links from a cue carry the same fixed noise as links between memories
        "alpha_psi": 0.1,
        "alpha_w": 0.1,
        "n_memories": 3100,         # fixed size: the v3.1 network's size at trauma onset
        "num_groups": 155,
        "growth": False,
        "warmup": 600,              # long enough to learn the network (pre-trauma general answers ~4%)
        "elaboration": 0,           # trauma memory's distinctive features (held at 0)
        "overlap": 0,               # trauma memory's shared features (the manipulation)
        "episode": "window",
        # levels = shared features (at most the pool size, 50)
        "main_levels": [0, 16],                       # no vs strong overlap
        "spectrum_levels": [0, 2, 4, 5, 6, 7, 8, 10, 12, 16, 24],
        "runlength_levels": [0, 6, 8, 16],
        "intervention_levels": [8, 10, 12, 16],
        "targeted_levels": [8, 10, 12, 16],           # forced retrievals of memories sharing content
        "threshold_max": 50,
        "snapshot_runs": [[16, 0], [8, 0], [4, 0], [0, 0]],
    },
}
LABELS = {"elaboration": "elab", "overlap": "ovl"}   # run-file prefix per manipulation

# Sensitivity check (--sensitivity, v3.2): each variant changes one setting that has no outside
# anchor; the threshold (fewest shared features that make the run go general) is found by
# bisection as in --thresholds. n_features is the shared pool (50); features_per_node counts a
# memory's group features (3) plus its pool features (2).
SENSITIVITY = {
    "default": {},
    "pool 25": {"n_features": 25},
    "pool 100": {"n_features": 100},
    "1 pool feature per memory": {"features_per_node": 4},
    "4 pool features per memory": {"features_per_node": 7},
    "half network (1,560)": {"n_memories": 1560, "num_groups": 78},
    "double network (6,200)": {"n_memories": 6200, "num_groups": 310},
    "warm-up 300": {"warmup": 300},
    "warm-up 1200": {"warmup": 1200},
    "alpha_w 0.05": {"alpha_w": 0.05},
    "alpha_w 0.2": {"alpha_w": 0.2},
    "alpha_psi 0.05": {"alpha_psi": 0.05},
    "alpha_psi 0.2": {"alpha_psi": 0.2},
    "stopping temp 0.05": {"temp": 0.05},
    "stopping temp 0.2": {"temp": 0.2},
    "gamma 0.95": {"gamma": 0.95},
    "gamma 0.995": {"gamma": 0.995},
    "search limit 25": {"max_steps": 25},
    "search limit 100": {"max_steps": 100},
    "trauma group 10": {"delta": 10},
    "trauma group 40": {"delta": 40},
    "spreading temp 0.5": {"choice_temp": 0.5},
    "spreading temp 2": {"choice_temp": 2.0},
    "max link strength 4.5": {"max_assoc_strength": 4.5},
    "max link strength 6": {"max_assoc_strength": 6.0},
}
# Growth check (--growth, v3.2): the same search with a new group of memories after every
# growth_every retrievals, warm-up included, instead of a fixed network. The search covers 0-16
# shared features to save runs (the default threshold is at most 11 at these valences).
GROWTH = {
    "no growth (default)": {},
    "every 50 retrievals": {"growth_every": 50, "threshold_max": 16},
    "every 10 retrievals": {"growth_every": 10, "threshold_max": 16},
    "every 5 retrievals": {"growth_every": 5, "threshold_max": 16},
}
GROWTH_LEVELS = [0, 16]      # overlap levels whose time course growth_runs.csv keeps
GROWTH_BLOCK = 50
SENSITIVITY_VALENCES = [-25, -50, -100]
SENSITIVITY_SEEDS = 3

# Toy network (--toy, v3.1 only): the same model on a small network whose structure is
# the same in every run, to illustrate what elaboration does to retrieval
# and to the network. Shorter searches: the numbers differ from the main
# runs, the direction should not.
TOY = {
    "groups": 6, "events": 6,       # 6 groups of 6 events, plus the trauma group (6 events)
    "group_features": 3, "n_features": 30, "features_per_node": 4,
    "max_assoc_strength": 5.0, "max_steps": 15, "choice_temp": 1.0,
    "warmup": 150, "measured": 600,
    "trauma_valence": -50, "trace_time": 0.1, "decay_rate": 0,
    "elaborations": [16, 8, 4, 2, 0],
    "seeds": 40,
    "net_seed": 7,                  # the network (incl. the trauma group) is the same in every run
    "times": [0, 50, 150, 300, 600],  # measured retrievals done when the network is inspected
    "path_seeds": 3, "paths_per_time": 3,
    "grow_every": 50,               # a new group every this many retrievals (0 = fixed network)
}

QUICK = {"warmup": 10, "measured": 20, "n_seeds": 2, "snapshot_times": [0, 5, 10, 15],
         "long_measured": 40, "intervention_at": 5, "intervention_doses": [1, 3],
         "threshold_valences": [-10, -50]}
QUICK_LEVELS = {"v3.1": {"spectrum_levels": [0, 8, 32], "runlength_levels": [0, 32],
                         "intervention_levels": [0, 4], "targeted_levels": [], "threshold_max": 16},
                "v3.2": {"n_memories": 400, "num_groups": 20, "spectrum_levels": [0, 8, 16],
                         "runlength_levels": [0, 16], "intervention_levels": [8, 16], "targeted_levels": [8, 16],
                         "threshold_max": 16}}

# Settings that change what a single run does (the cache key).
# growth_every, n_features, features_per_node and cue_noise only count when set, so the other runs keep their hash.
RUN_KEYS = ["cue_noise", "growth_every", "n_features", "features_per_node", "model_version", "manipulation", "constant_feature", "normalized", "n_memories", "num_groups",
            "group_features", "max_assoc_strength", "choice_temp", "trace_time", "delta", "growth",
            "max_steps", "alpha_psi", "alpha_w", "gamma", "temp", "warmup", "measured", "elaboration", "overlap"]
EXPERIMENTS = ["main", "spectrum", "runlength", "intervention", "targeted"]


def config_hash(cfg):
    """Short hash of the settings that change a run: names the run cache folder."""
    return hashlib.sha1(json.dumps({k: cfg[k] for k in RUN_KEYS if k in cfg}, sort_keys=True)
                        .encode()).hexdigest()[:10]


def config(version, quick=False):
    cfg = {**BASE, **VERSIONS[version]}
    if quick:
        cfg.update(QUICK)
        cfg.update(QUICK_LEVELS[version])
    return cfg


def experiments(cfg):
    """{experiment: (conditions, n_seeds, measured)}; a condition is
    (level, decay_rate, trauma_valence[, n_forced[, "shared"]])."""
    tv, d0 = cfg["trauma_valence"], cfg["default_decay"]
    main = [(e, d, tv) for d in cfg["decay_rates"] for e in cfg["main_levels"]]
    spectrum = [(e, d0, tv) for e in cfg["spectrum_levels"]]
    runlength = [(e, d0, tv) for e in cfg["runlength_levels"]]
    intervention = [(e, d0, tv, k) for e in cfg["intervention_levels"]
                    for k in cfg["intervention_doses"]]
    targeted = [(e, d0, tv, k, "shared") for e in cfg.get("targeted_levels", [])
                for k in cfg["intervention_doses"]]
    n, m = cfg["n_seeds"], cfg["measured"]
    return {"main": (main, n, m), "spectrum": (spectrum, n, m),
            "runlength": (runlength, n, cfg["long_measured"]), "intervention": (intervention, n, m),
            "targeted": (targeted, n, m)}


def run_one(job, observe=None):
    """One (condition, seed) run of the full protocol -> list of row dicts.

    observe(t, sim, env, agent, trauma_group), if given, is called before
    measured retrieval t + 1 (t = retrievals done so far) and once more at
    the end (t = measured). It must not draw random numbers or change the
    agent, so the run is identical with or without it."""
    (level, decay, trauma_valence, *forced), seed, cfg = job
    n_forced = forced[0] if forced else 0
    target = forced[1] if len(forced) > 1 else "random"   # where forced retrievals start
    what = cfg["manipulation"]
    trauma = {"elaboration": cfg["elaboration"], "overlap": cfg["overlap"], what: level}
    random.seed(seed)
    np.random.seed(seed)
    pick = random.Random(10_000 + seed)     # forced retrievals' cues, kept off the main stream

    env = model.Memory(cfg["n_memories"], num_groups=cfg["num_groups"],
                       n_features=cfg.get("n_features", 50), features_per_node=cfg.get("features_per_node", 5),
                       group_features=cfg["group_features"],
                       max_assoc_strength=cfg["max_assoc_strength"], choice_temp=cfg["choice_temp"],
                       cue_noise=cfg.get("cue_noise", False))
    agent = model.FeatureAgent(env, alpha_psi=cfg["alpha_psi"], alpha_w=cfg["alpha_w"],
                               gamma=cfg["gamma"], temp=cfg["temp"], decay_rate=decay,
                               constant_feature=cfg["constant_feature"], normalized=cfg["normalized"])
    sim = model.Simulator(agent, env)
    every = cfg.get("growth_every")         # slow growth (--growth); growth alone adds a group after every retrieval
    run_kw = dict(time=cfg["trace_time"], delta=cfg["delta"] if cfg["growth"] or every else None, every=every or 1)
    base = {what: level, "decay_rate": decay, "trauma_valence": trauma_valence,
            "seed": seed, "run_length": cfg["measured"], "n_forced": n_forced,
            "forced_target": target if n_forced else "none"}

    def row(logs, i, phase, trial, cue, **extra):
        return {**base, "phase": phase, "trial": trial, "cue": cue,
                "outcome": logs["outcomes"][i], "stop_cause": logs["stop_causes"][i],
                "length": len(logs["record"][i]), "trauma_encounter": logs["trauma_encounters"][i],
                **({"cue_group": logs["cue_groups"][i]} if every else {}),
                **extra}

    sim.warm_up(cfg["warmup"], cfg["max_steps"], **run_kw)
    # v3.2 rows also carry w_overlap (the mean weight on the trauma memory's shared features)
    blank = {"w_bias": np.nan, "w_trauma": np.nan, **({"w_overlap": np.nan} if what == "overlap" else {})}
    rows = [row(sim.warmup, t, "warmup", t + 1, "other", **blank) for t in range(cfg["warmup"])]

    env.add_memories(cfg["delta"], trauma=trauma_valence, **trauma)
    trauma_group = env.n_groups - 1
    trauma_node = next(iter(env.trauma_nodes))
    trauma_idx = [f + agent.N_AGENT for f in env.groups[trauma_group]["features"]]
    shared_idx = [f + agent.N_AGENT for f in env.node_features[trauma_node] if f < env.n_features]
    # targets of the targeted intervention: ordinary memories outside the trauma group that
    # carry at least one of the trauma memory's shared features
    shared = {f for f in env.node_features[trauma_node] if f < env.n_features}
    targets = [m for g, info in env.groups.items() if g != trauma_group
               for m in info["members"] if shared & set(env.node_features[m])]

    def weights():
        w = {"w_bias": agent.w[agent.BIAS] if cfg["constant_feature"] else np.nan,
             "w_trauma": agent.w[trauma_idx].mean()}
        if what == "overlap":
            w["w_overlap"] = agent.w[shared_idx].mean() if shared_idx else np.nan
        return w
    logs = {name: getattr(sim, name) for name in sim.LOGS}
    for t in range(cfg["measured"]):
        if observe:
            observe(t, sim, env, agent, trauma_group)
        t_forced = t - cfg.get("intervention_at", 0)
        if t == 0:   # the trauma's first recall
            sim.run(1, cfg["max_steps"], cue=trauma_group, start=trauma_node, **run_kw)
            cue = "trauma"
        elif 0 <= t_forced < n_forced:   # forced specific retrieval
            if target == "shared":
                m = pick.choice(targets)
                sim.run(1, cfg["max_steps"], cue=env.node_group[m], start=m, **run_kw)
            else:
                g = pick.choice([k for k in env.groups if k != trauma_group])
                sim.run(1, cfg["max_steps"], cue=g, start=pick.choice(env.groups[g]["members"]), **run_kw)
            cue = "forced"
        else:
            sim.run(1, cfg["max_steps"], **run_kw)
            cue = "trauma" if sim.cue_groups[-1] == trauma_group else "other"
        rows.append(row(logs, -1, "measured", t + 1, cue, **weights()))
    if observe:
        observe(cfg["measured"], sim, env, agent, trauma_group)
    return rows


def run_file(runs_dir, cond, seed, prefix, length=None, forced_at=None):
    """Per-run cache file; prefix names the manipulation (LABELS); length is
    given only when it differs from the default measured phase, forced_at
    only for intervention runs."""
    level, decay, tv, *forced = cond
    tag = f"_n{length}" if length else ""
    if forced:
        tag += f"_forced{forced[0]}at{forced_at}" + ("_shared" if len(forced) > 1 else "")
    return os.path.join(runs_dir, f"{prefix}{level:g}_decay{decay:g}_tv{tv:g}{tag}_seed{seed}.csv")


def run_and_save(job):
    cond, seed, cfg, path = job
    t0 = time.time()
    pd.DataFrame(run_one((cond, seed, cfg))).to_csv(path, index=False)
    return path, time.time() - t0


def plan(args):
    """Config, output folders, the jobs to run for these arguments, and
    every job of every experiment (what trials.csv is assembled from)."""
    cfg = config(args.version, args.quick)
    if args.seeds:
        cfg["n_seeds"] = args.seeds
    out_dir = os.path.join(HERE, "data_quick" if args.quick else "data", args.version)
    digest = config_hash(cfg)
    runs_dir = os.path.join(out_dir, "runs", digest)

    def jobs_for(names):
        jobs = {}
        for name in names:
            conds, n_seeds, measured = experiments(cfg)[name]
            run_cfg = {**cfg, "measured": measured}
            length = None if measured == cfg["measured"] else measured
            for c in conds:
                for s in range(n_seeds):
                    path = run_file(runs_dir, c, s, LABELS[cfg["manipulation"]], length, cfg["intervention_at"])
                    jobs.setdefault(path, (c, s, run_cfg, path))
        return list(jobs.values())

    jobs = jobs_for([args.only] if args.only else EXPERIMENTS)
    return cfg, out_dir, runs_dir, digest, jobs, jobs_for(EXPERIMENTS)


def strength(env, n):
    """Memory strength of node n: the base-level term of spreading activation,
    ln(sum of trace ** -0.5) - higher when recalled more often or more
    recently, falling as its traces age."""
    return float(np.log(sum(t ** -0.5 for t in env.graph[n])))


def group_graph(env, k):
    """The network at the level of groups (general events): each group's
    memory strength (mean over its events) and, for each group, its k
    strongest links to other groups (summed weight of the memory-to-memory
    links between the two groups)."""
    nodes = [{"group": g, "event_strength": float(np.mean([strength(env, n) for n in info["members"]]))}
             for g, info in env.groups.items()]
    el = env.graph.weighted_edge_list()
    uv = np.array([(u, v) for u, v, _ in el], dtype=np.int64).reshape(-1, 2)
    w = np.array([wt for _, _, wt in el], dtype=float)
    group_of = np.full(int(uv.max()) + 1 if len(uv) else 1, -1, dtype=np.int64)
    for n, g in env.node_group.items():
        group_of[n] = g
    gu, gv = group_of[uv[:, 0]], group_of[uv[:, 1]]
    cross = gu != gv
    lo, hi = np.minimum(gu, gv)[cross], np.maximum(gu, gv)[cross]
    big = int(max(env.groups)) + 1
    keys, inv = np.unique(lo * big + hi, return_inverse=True)
    tot = np.bincount(inv, weights=w[cross])
    cnt = np.bincount(inv)
    pa, pb = keys // big, keys % big
    keep, taken = set(), {}
    for i in np.argsort(-tot):
        a, b = int(pa[i]), int(pb[i])
        if taken.get(a, 0) < k or taken.get(b, 0) < k:
            keep.add(int(i))
            taken[a] = taken.get(a, 0) + 1
            taken[b] = taken.get(b, 0) + 1
    links = [(int(pa[i]), int(pb[i]), float(tot[i]), int(cnt[i])) for i in sorted(keep)]
    return {"nodes": nodes, "links": links, "n_memory_links": int(len(w))}


def snapshot_run(job):
    """Re-run one spectrum run (same seed, so the same run) and record the
    group-level network at cfg["snapshot_times"]."""
    level, seed, cfg = job
    cond = (level, cfg["default_decay"], cfg["trauma_valence"])
    times = sorted(cfg["snapshot_times"])
    shots = {}

    def observe(t, sim, env, agent, tg):
        if t in times:
            shots[t] = {"t": t, "trauma_group": tg,
                        "group_graph": group_graph(env, cfg["snapshot_group_links"])}

    rows = run_one((cond, seed, cfg), observe=observe)
    outcomes = [r["outcome"] for r in rows if r["phase"] == "measured"]
    return {cfg["manipulation"]: level, "seed": seed, "cond": list(cond),
            "snapshots": [shots[t] for t in times if t in shots], "outcomes": outcomes}


def snapshots(cfg, out_dir, runs_dir, workers):
    """Run the snapshot runs and write <out_dir>/network/snapshots.json,
    checking each against its cached spectrum run."""
    jobs = [(level, seed, cfg) for level, seed in cfg["snapshot_runs"]]
    print(f"{len(jobs)} snapshot runs ({min(workers, len(jobs))} workers)", flush=True)
    with Pool(min(workers, len(jobs))) as pool:
        results = list(tqdm(pool.imap(snapshot_run, jobs), total=len(jobs), unit="run", desc="snapshots"))
    for r in results:
        cached = run_file(runs_dir, tuple(r["cond"]), r["seed"], LABELS[cfg["manipulation"]])
        label = f"{cfg['manipulation']} {r[cfg['manipulation']]:g} seed {r['seed']}"
        if os.path.exists(cached):
            c = pd.read_csv(cached)
            c = c.loc[c["phase"] == "measured", "outcome"].tolist()
            same = np.mean([a == b for a, b in zip(c, r["outcomes"])]) if len(c) == len(r["outcomes"]) else np.nan
            print(f"{label}: {same:.1%} of outcomes match the cached run")
        else:
            print(f"{label}: no cached run to check against")
    os.makedirs(os.path.join(out_dir, "network"), exist_ok=True)
    path = os.path.join(out_dir, "network", "snapshots.json")
    with open(path, "w") as f:
        json.dump({"runs": results}, f)
    print(f"wrote {path}")


def toy_network(T):
    """Build the toy network. Its structure is the same in every run: the
    initial groups come from net_seed, the trauma group and each group added
    later from their own fixed seeds. Returns (env, add_trauma, add_group);
    call add_trauma(elaboration) after warm-up and add_group(k) for the k-th added group."""
    state = random.getstate()
    random.seed(T["net_seed"])
    env = model.Memory(T["groups"] * T["events"], num_groups=T["groups"],
                       group_features=T["group_features"], n_features=T["n_features"],
                       features_per_node=T["features_per_node"],
                       max_assoc_strength=T["max_assoc_strength"], choice_temp=T["choice_temp"])
    random.setstate(state)

    def seeded_add(seed, **kw):
        st = random.getstate()
        random.seed(seed)
        env.add_memories(T["events"], **kw)
        random.setstate(st)
        return env.n_groups - 1

    def add_trauma(elaboration):
        return seeded_add(T["net_seed"] + 1, trauma=T["trauma_valence"], elaboration=elaboration)

    def add_group(k):
        return seeded_add(T["net_seed"] + 100 + k)
    return env, add_trauma, add_group


def toy_run(job):
    """One toy run: warm-up, trauma, measured phase (a new group every
    grow_every retrievals); records outcomes, every node's memory strength
    at T["times"], and, for the first path_seeds seeds, the paths of a few
    retrievals after each time."""
    elaboration, seed, T = job
    random.seed(1000 + seed)
    np.random.seed(1000 + seed)
    env, add_trauma, add_group = toy_network(T)
    C = config("v3.1")
    agent = model.FeatureAgent(env, alpha_psi=C["alpha_psi"], alpha_w=C["alpha_w"],
                               gamma=C["gamma"], temp=C["temp"], decay_rate=T["decay_rate"])
    sim = model.Simulator(agent, env)
    sim.warm_up(T["warmup"], T["max_steps"], time=T["trace_time"])
    tg = add_trauma(elaboration)
    trauma_node = next(iter(env.trauma_nodes))
    shots, added = {}, 0

    def inspect(t):
        shots[t] = {n: strength(env, n) for n in env.graph.node_indices()}

    for t in range(T["measured"]):
        if t in T["times"]:
            inspect(t)
        if t == 0:   # the trauma's first recall
            sim.run(1, T["max_steps"], cue=tg, start=trauma_node, time=T["trace_time"])
        else:
            sim.run(1, T["max_steps"], time=T["trace_time"])
        if T["grow_every"] and (t + 1) % T["grow_every"] == 0:
            add_group(added)
            added += 1
    if T["measured"] in T["times"]:
        inspect(T["measured"])
    paths = []
    if seed < T["path_seeds"]:
        for t in T["times"]:
            for i in range(t, min(t + T["paths_per_time"], T["measured"])):
                paths.append({"after": t, "trial": i + 1, "cue_group": sim.cue_groups[i],
                              "path": sim.record[i], "outcome": sim.outcomes[i]})
    code = {"specific": "s", "general": "g"}
    return {"elaboration": elaboration, "seed": seed, "nodes": sorted(env.graph.node_indices()),
            "outcomes": "".join(code[o] for o in sim.outcomes),
            "cues": "".join("t" if c == tg else "o" for c in sim.cue_groups),
            "shots": shots, "paths": paths}


def toy(out_dir, workers, quick=False):
    """Run the toy experiment and write <out_dir>/toy/toy.json: the final
    network's structure (with when each group was added), per-seed outcome
    and cue strings, mean memory strength per node at each inspection time,
    and example paths."""
    T = dict(TOY)
    if quick:
        T.update(seeds=2, measured=60, times=[0, 20, 60], path_seeds=1, grow_every=20)
    jobs = [(e, seed, T) for e in T["elaborations"] for seed in range(T["seeds"])]
    with Pool(workers) as pool:
        res = list(tqdm(pool.imap(toy_run, jobs), total=len(jobs), unit="run", desc="toy"))
    env, add_trauma, add_group = toy_network(T)
    tg = add_trauma(0)    # structure only: the trauma memory's distinctive features add no links
    added_at = {g: 0 for g in env.groups}
    for k in range(T["measured"] // T["grow_every"] if T["grow_every"] else 0):
        added_at[add_group(k)] = (k + 1) * T["grow_every"]
    nodes = sorted(env.graph.node_indices())
    structure = {"nodes": [{"id": n, "group": env.node_group[n], "trauma": n in env.trauma_nodes}
                           for n in nodes],
                 "edges": [(u, v, float(w)) for u, v, w in env.graph.weighted_edge_list()],
                 "trauma_group": tg, "added_at": added_at}
    assert all(r["nodes"] == nodes for r in res), "toy network differs between runs"
    by_elaboration = {}
    for elaboration in T["elaborations"]:
        rs = [r for r in res if r["elaboration"] == elaboration]
        mean = {t: {"strength": {n: float(np.mean([r["shots"][t][n] for r in rs])) for n in rs[0]["shots"][t]}}
                for t in T["times"]}
        by_elaboration[f"{elaboration:g}"] = {"outcomes": [r["outcomes"] for r in rs], "cues": [r["cues"] for r in rs],
                                  "mean": mean, "paths": [dict(p, seed=r["seed"]) for r in rs for p in r["paths"]]}
    os.makedirs(os.path.join(out_dir, "toy"), exist_ok=True)
    path = os.path.join(out_dir, "toy", "toy.json")
    with open(path, "w") as f:
        json.dump({"config": T, "structure": structure, "elaborations": by_elaboration}, f)
    print(f"wrote {path}")

def went_general(rows, rule="consecutive", min_len=50):
    """Whether a run had an episode (cues of the trauma group are skipped).
    rule "consecutive": general answers to other cues spanning at least
    min_len measured retrievals, as episodes() in analysis_v3.1.ipynb.
    rule "window": more than half of min_len consecutive answers to other
    cues general."""
    if rule == "window":
        g = np.array([r["outcome"] == "general" for r in rows
                      if r["phase"] == "measured" and r["cue"] == "other"], dtype=float)
        return len(g) >= min_len and bool((np.convolve(g, np.ones(min_len), "valid") > min_len / 2).any())
    start = None
    for r in rows:
        if r["phase"] != "measured" or r["cue"] != "other":
            continue
        if r["outcome"] != "general":
            start = None
            continue
        start = r["trial"] if start is None else start
        if r["trial"] - start + 1 >= min_len:
            return True
    return False


def threshold_chain(job):
    """Bisection on the level (integers 0 .. threshold_max) for one (trauma
    valence, seed); each run is read from or saved to the run cache like any
    other. Elaboration protects (more of it, specific); overlap harms (more
    of it, general). threshold is the fewest features with which the outcome
    is the one more of them brings."""
    valence, seed, cfg, runs_dir = job
    d0, top = cfg["default_decay"], cfg["threshold_max"]
    prefix = LABELS[cfg["manipulation"]]

    def general(level):
        path = run_file(runs_dir, (level, d0, valence), seed, prefix)
        if os.path.exists(path):
            rows = pd.read_csv(path).to_dict("records")
        else:
            rows = run_one(((level, d0, valence), seed, cfg))
            pd.DataFrame(rows).to_csv(path, index=False)
        return went_general(rows, cfg["episode"])

    out = {"trauma_valence": valence, "seed": seed}
    protective = cfg["manipulation"] == "elaboration"
    g0 = general(0)
    if protective and not g0:
        return {**out, "status": "never", "level_general": np.nan, "level_specific": 0, "threshold": 0, "runs": 1}
    if not protective and g0:
        return {**out, "status": "always", "level_general": 0, "level_specific": np.nan, "threshold": 0, "runs": 1}
    gt = general(top)
    if protective and gt:
        return {**out, "status": "always", "level_general": top, "level_specific": np.nan,
                "threshold": np.nan, "runs": 2}
    if not protective and not gt:
        return {**out, "status": "never", "level_general": np.nan, "level_specific": top,
                "threshold": np.nan, "runs": 2}
    lo, hi, runs = 0, top, 2          # the outcome at lo is the one at 0; at hi, the one at top
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (mid, hi) if general(mid) == g0 else (lo, mid)
        runs += 1
    lg, ls = (lo, hi) if protective else (hi, lo)
    return {**out, "status": "found", "level_general": lg, "level_specific": ls, "threshold": hi, "runs": runs}


def thresholds(cfg, out_dir, runs_dir, digest, workers):
    """Run the bisections and write <out_dir>/thresholds.csv."""
    os.makedirs(runs_dir, exist_ok=True)
    jobs = [(v, s, cfg, runs_dir) for v in cfg["threshold_valences"] for s in range(cfg["n_seeds"])]
    print(f"{len(jobs)} bisections ({workers} workers)", flush=True)
    with Pool(workers) as pool:
        rows = list(tqdm(pool.imap_unordered(threshold_chain, jobs), total=len(jobs),
                         unit="seed", desc="thresholds", smoothing=0))
    df = pd.DataFrame(rows).sort_values(["trauma_valence", "seed"], ascending=[False, True])
    path = os.path.join(out_dir, "thresholds.csv")
    df.to_csv(path, index=False)
    with open(os.path.join(out_dir, "params.json"), "w") as f:
        json.dump({**cfg, "config_hash": digest}, f, indent=2)
    print(f"wrote {path} ({df['runs'].sum()} runs looked up or run)")


def sensitivity(cfg, out_dir, workers, variants=SENSITIVITY, name="sensitivity"):
    """Bisect the threshold for every variant and write <out_dir>/<name>.csv."""
    jobs = []
    for variant, change in variants.items():
        v = {**cfg, **change}
        v["threshold_max"] = min(v["threshold_max"], v.get("n_features", 50))
        runs_dir = os.path.join(out_dir, "runs", config_hash(v))
        os.makedirs(runs_dir, exist_ok=True)
        jobs += [(tv, s, v, runs_dir, variant) for tv in SENSITIVITY_VALENCES for s in range(SENSITIVITY_SEEDS)]
    print(f"{len(jobs)} bisections in {len(variants)} variants ({workers} workers)", flush=True)
    with Pool(workers) as pool:
        rows = list(tqdm(pool.imap_unordered(sensitivity_chain, jobs), total=len(jobs),
                         unit="seed", desc=name, smoothing=0))
    df = pd.DataFrame(rows)
    df["variant"] = pd.Categorical(df["variant"], list(variants))
    df = df.sort_values(["variant", "trauma_valence", "seed"], ascending=[True, False, True])
    path = os.path.join(out_dir, f"{name}.csv")
    df.to_csv(path, index=False)
    print(f"wrote {path} ({df['runs'].sum()} runs looked up or run)")


def sensitivity_chain(job):
    """One bisection (threshold_chain) plus the run's pre-trauma general answers (from its run
    with no overlap, which every bisection reads first)."""
    tv, seed, v, runs_dir, name = job
    out = threshold_chain((tv, seed, v, runs_dir))
    r = pd.read_csv(run_file(runs_dir, (0, v["default_decay"], tv), seed, LABELS[v["manipulation"]]))
    w = r[(r["phase"] == "warmup") & (r["trial"] > v["warmup"] - 100)]
    return {"variant": name, **out, "pre_general": (w["outcome"] == "general").mean()}


def growth_course(job):
    """One GROWTH run's rows of growth_runs.csv (the run is read from or saved to the cache)."""
    tv, seed, v, runs_dir, name, level = job
    path = run_file(runs_dir, (level, v["default_decay"], tv), seed, LABELS[v["manipulation"]])
    if not os.path.exists(path):
        pd.DataFrame(run_one(((level, v["default_decay"], tv), seed, v))).to_csv(path, index=False)
    r = pd.read_csv(path)
    r["general"] = r["outcome"] == "general"
    if "cue_group" in r:
        trauma_group = r.loc[(r["phase"] == "measured") & (r["trial"] == 1), "cue_group"].iloc[0]
        before = (~r["general"]).groupby(r["cue_group"]).cumsum() - (~r["general"]) > 0
        new = r["cue_group"] > trauma_group
    else:       # fixed network: no groups after the trauma's
        before = new = pd.Series(False, index=r.index)
    r["new_unsearched"], r["new_searched"] = new & ~before, new & before
    out = []
    m = r[r["phase"] == "measured"]
    for b, x in m.groupby((m["trial"] - 1) // GROWTH_BLOCK):
        o = x[x["cue"] == "other"]
        row = {"variant": name, "overlap": level, "trauma_valence": tv, "seed": seed,
               "first": int(b) * GROWTH_BLOCK + 1, "n": len(o), "general": int(o["general"].sum())}
        for k in ("new_unsearched", "new_searched"):
            row[f"n_{k}"], row[f"general_{k}"] = int(o[k].sum()), int((o[k] & o["general"]).sum())
        out.append({**row, "w_overlap": x["w_overlap"].iloc[-1]})
    return out


def growth(cfg, out_dir, workers):
    """The threshold for every GROWTH variant (growth.csv) and the runs' time course (growth_runs.csv)."""
    sensitivity(cfg, out_dir, workers, GROWTH, "growth")
    jobs = []
    for name, change in GROWTH.items():
        v = {**cfg, **change}
        runs_dir = os.path.join(out_dir, "runs", config_hash(v))
        jobs += [(tv, s, v, runs_dir, name, e) for tv in SENSITIVITY_VALENCES
                 for s in range(SENSITIVITY_SEEDS) for e in GROWTH_LEVELS]
    with Pool(workers) as pool:
        rows = [row for part in pool.map(growth_course, jobs, chunksize=1) for row in part]
    path = os.path.join(out_dir, "growth_runs.csv")
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"wrote {path} ({len(jobs)} runs)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--version", required=True, choices=list(VERSIONS),
                    help="v3.1: elaboration (constant feature, normalized); v3.2: overlap (neither)")
    ap.add_argument("--quick", action="store_true", help="tiny smoke test, writes data_quick/<version>/")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--seeds", type=int, help="override n_seeds")
    ap.add_argument("--only", choices=EXPERIMENTS)
    ap.add_argument("--toy", action="store_true", help="run the toy network (TOY) and write toy/toy.json")
    ap.add_argument("--snapshots", action="store_true",
                    help="re-run SNAPSHOT_RUNS and write network/snapshots.json")
    ap.add_argument("--sensitivity", action="store_true",
                    help="v3.2: the threshold under each SENSITIVITY variant; writes sensitivity.csv")
    ap.add_argument("--growth", action="store_true",
                    help="v3.2: the same check for the GROWTH variants (slow network growth); writes growth.csv, growth_runs.csv")
    ap.add_argument("--thresholds", action="store_true",
                    help="find each run's tipping point in the level and write thresholds.csv")
    args = ap.parse_args()

    cfg, out_dir, runs_dir, digest, jobs, all_jobs = plan(args)
    if args.toy:
        if args.version != "v3.1":
            sys.exit("--toy is set up for v3.1 only")
        return toy(out_dir, args.workers, quick=args.quick)
    if args.snapshots:
        return snapshots(cfg, out_dir, runs_dir, args.workers)
    if args.sensitivity or args.growth:
        if args.version != "v3.2":
            sys.exit("--sensitivity and --growth are set up for v3.2 only")
        if args.growth:
            return growth(cfg, out_dir, args.workers)
        return sensitivity(cfg, out_dir, args.workers)
    if args.thresholds:
        return thresholds(cfg, out_dir, runs_dir, digest, args.workers)
    os.makedirs(runs_dir, exist_ok=True)

    todo = [j for j in jobs if not os.path.exists(j[3])]
    print(f"{len(jobs)} runs ({len(jobs) - len(todo)} cached, {len(todo)} to run, "
          f"{args.workers} workers)", flush=True)
    with Pool(args.workers) as pool, \
            tqdm(total=len(jobs), initial=len(jobs) - len(todo), unit="run",
                 desc="experiments", smoothing=0) as bar:
        for path, secs in pool.imap_unordered(run_and_save, todo):
            bar.set_postfix_str(f"last: {os.path.basename(path)[:-4]} ({secs:.0f}s)")
            bar.update(1)

    have = [j[3] for j in all_jobs if os.path.exists(j[3])]
    trials = pd.concat([pd.read_csv(p) for p in have], ignore_index=True)
    # runs cached before forced_target existed: random forced retrievals or none
    old = np.where(trials["n_forced"] > 0, "random", "none")
    trials["forced_target"] = trials["forced_target"].fillna(pd.Series(old)) if "forced_target" in trials else old
    trials.to_csv(os.path.join(out_dir, "trials.csv"), index=False)
    with open(os.path.join(out_dir, "params.json"), "w") as f:
        json.dump({**cfg, "config_hash": digest}, f, indent=2)
    print(f"wrote {len(trials)} rows to {os.path.join(out_dir, 'trials.csv')}")


if __name__ == "__main__":
    sys.exit(main())
