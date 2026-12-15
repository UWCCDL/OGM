"""Run the model v2 experiments and save trial-level results for the notebooks.

Protocol (every run)
--------------------
1. Build a memory network with no trauma memory.
2. Healthy warm-up: WARMUP retrievals, so the agent learns what specific
   memories are worth.
3. Trauma onset: a new 20-memory group whose first memory has valence
   TRAUMA_VALENCE.
4. MEASURED retrievals. The first is the trauma's first recall: it is cued
   by the trauma group and brings the trauma memory to mind (the agent then
   learns and decides as usual). Every later retrieval is cued by a random
   group, the trauma's included: the trauma gets no special access.
   cue = "trauma" when the trauma group was the cue, otherwise "other".

The network grows by one 20-memory group after every retrieval (DELTA).

Experiments
-----------
Every agent is a FeatureAgent placed on one axis, credit specificity (kappa):
how the reward-learning rate alpha_w is split between memory content
(kappa x alpha_w) and "retrieval in general", the bias feature
((1 - kappa) x alpha_w). 1 = local credit, 0 = global credit.

main         Local vs global credit (kappa 1 and 0) at DEFAULT_DECAY
             (0: learned values do not fade); the other DECAY_RATES show what
             letting them fade adds.
spectrum     Credit specificities (SPECTRUM_KAPPAS) at the main settings, for each
             trauma valence in SPECTRUM_VALENCES (adding milder valences
             explores how the tipping point depends on severity).
runlength    RUNLENGTH_KAPPAS with a longer measured phase (LONG_MEASURED).
             Same seeds, so each run continues the matching default-length
             run exactly.

A condition is (credit_specificity, decay_rate, trauma_valence); conditions shared
between experiments are run once.

Output (in data/, or data_quick/ with --quick)
------
trials.csv   one row per retrieval: credit_specificity, decay_rate,
             trauma_valence, seed, run_length (measured retrievals in that
             run), phase (warmup / measured), trial, cue (trauma / other),
             outcome (specific / general), stop_cause (agent_stop /
             dead_end / max_steps), length (memories visited),
             trauma_encounter, and - measured trials only - w_bias (the
             weight on retrieval in general) and w_trauma (mean weight on the
             trauma group's features).
params.json  the configuration below, so the notebooks can label everything.
toy/toy.json (--toy) the same model on a small network (TOY), at TOY
             credit specificities with many seeds: the network's structure, every
             run's outcomes, mean memory strength per node at TOY times, and a
             few example search paths.
network/snapshots.json   (--snapshots) SNAPSHOT_RUNS (credit_specificity, seed)
             re-run with the same seed: their outcomes and, at
             SNAPSHOT_TIMES, the network at the level of groups (each group's
             memory strength and its SNAPSHOT_GROUP_LINKS strongest links).
             Each run is checked against its cached CSV.
runs/<config hash>/   one CSV per (condition, seed). Runs already there are
             skipped, so an interrupted run resumes. The hash covers only the
             settings that change a run (RUN_KEYS); MODEL_VERSION marks
             changes to model.py.

Usage
-----
    python experiments.py                 # every experiment (long: run in the background)
    python experiments.py --quick         # tiny smoke test -> data_quick/
    python experiments.py --only main --workers 6 --seeds 5
    python experiments.py --snapshots     # real-network snapshots (after the spectrum runs)
    python experiments.py --toy           # toy network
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

CONFIG = {
    "model_version": "v2.1",    # change when model.py or the protocol changes what a run does
    # memory network
    "n_memories": 100,
    "num_groups": 5,
    "group_features": 3,
    "max_assoc_strength": 5.0,
    "choice_temp": 1.0,         # softmax temperature of spreading activation
    "trace_time": 0.1,          # trace ageing per retrieval
    "delta": 20,                # new memories (one new group) added per retrieval
    "max_steps": 50,
    # agent
    "alpha_psi": 0.1,
    "alpha_w": 0.1,
    "gamma": 0.99,
    "temp": 0.1,
    # protocol
    "warmup": 150,
    "measured": 600,
    "trauma_valence": -50,
    # experiments
    # value decay: every learned reward weight shrinks by this fraction per
    # retrieval (half-life ~69 retrievals at 0.01). Off by default: learned
    # values change only through learning.
    "default_decay": 0,
    "decay_rates": [0, 0.01, 0.02],     # what fading adds (main experiment)
    "n_seeds": 10,
    "spectrum_kappas": [1, 0.9, 0.85, 0.8, 0.75, 0.5, 0.25, 0],
    "spectrum_valences": [-50],     # trauma severity; add milder values (e.g. -25, -10) to explore it
    "runlength_kappas": [1, 0.8, 0.75, 0.5, 0],   # run-length check
    "long_measured": 1500,
    # network snapshots (--snapshots)
    "snapshot_runs": [[1, 0], [0.8, 3], [0.5, 0], [0, 0]],   # [credit_specificity, seed]
    "snapshot_times": [0, 150, 300, 550],   # measured retrievals done
    "snapshot_group_links": 4,      # strongest links kept per group
}

# Toy network (--toy): the same model on a small network whose structure is
# the same in every run, to illustrate what credit specificity does to retrieval
# and to the network. Shorter searches: the numbers differ from the main
# runs, the direction should not.
TOY = {
    "groups": 6, "events": 6,       # 6 groups of 6 events, plus the trauma group (6 events)
    "group_features": 3, "n_features": 30, "features_per_node": 4,
    "max_assoc_strength": 5.0, "max_steps": 15, "choice_temp": 1.0,
    "warmup": 150, "measured": 600,
    "trauma_valence": -50, "trace_time": 0.1, "decay_rate": 0,
    "kappas": [1, 0.5, 0.2, 0.1, 0],
    "seeds": 40,
    "net_seed": 7,                  # the network (incl. the trauma group) is the same in every run
    "times": [0, 50, 150, 300, 600],  # measured retrievals done when the network is inspected
    "path_seeds": 3, "paths_per_time": 3,
    "grow_every": 50,               # a new group every this many retrievals (0 = fixed network)
}

QUICK = {"warmup": 10, "measured": 20, "n_seeds": 2, "snapshot_times": [0, 5, 10, 15],
         "long_measured": 40}

# Settings that change what a single run does (the cache key).
RUN_KEYS = ["model_version", "n_memories", "num_groups", "group_features", "max_assoc_strength",
            "choice_temp", "trace_time", "delta", "max_steps", "alpha_psi", "alpha_w", "gamma", "temp",
            "warmup", "measured"]
EXPERIMENTS = ["main", "spectrum", "runlength"]


def experiments(cfg):
    """{experiment: (conditions, n_seeds, measured)}; a condition is
    (credit_specificity, decay_rate, trauma_valence)."""
    tv, d0 = cfg["trauma_valence"], cfg["default_decay"]
    main = [(c, d, tv) for d in cfg["decay_rates"] for c in (1, 0)]
    spectrum = [(c, d0, v) for v in cfg["spectrum_valences"] for c in cfg["spectrum_kappas"]]
    runlength = [(c, d0, tv) for c in cfg["runlength_kappas"]]
    n, m = cfg["n_seeds"], cfg["measured"]
    return {"main": (main, n, m), "spectrum": (spectrum, n, m),
            "runlength": (runlength, n, cfg["long_measured"])}


def run_one(job, observe=None):
    """One (condition, seed) run of the full protocol -> list of row dicts.

    observe(t, sim, env, agent, trauma_group), if given, is called before
    measured retrieval t + 1 (t = retrievals done so far) and once more at
    the end (t = measured). It must not draw random numbers or change the
    agent, so the run is identical with or without it."""
    (kappa, decay, trauma_valence), seed, cfg = job
    random.seed(seed)
    np.random.seed(seed)

    env = model.Memory(cfg["n_memories"], num_groups=cfg["num_groups"],
                       group_features=cfg["group_features"],
                       max_assoc_strength=cfg["max_assoc_strength"], choice_temp=cfg["choice_temp"])
    agent = model.FeatureAgent(env, credit_specificity=kappa, alpha_psi=cfg["alpha_psi"],
                               alpha_w=cfg["alpha_w"], gamma=cfg["gamma"], temp=cfg["temp"],
                               decay_rate=decay)
    sim = model.Simulator(agent, env)
    run_kw = dict(time=cfg["trace_time"], delta=cfg["delta"])
    base = {"credit_specificity": kappa, "decay_rate": decay, "trauma_valence": trauma_valence,
            "seed": seed, "run_length": cfg["measured"]}

    def row(logs, i, phase, trial, cue, **extra):
        return {**base, "phase": phase, "trial": trial, "cue": cue,
                "outcome": logs["outcomes"][i], "stop_cause": logs["stop_causes"][i],
                "length": len(logs["record"][i]), "trauma_encounter": logs["trauma_encounters"][i],
                **extra}

    sim.warm_up(cfg["warmup"], cfg["max_steps"], **run_kw)
    rows = [row(sim.warmup, t, "warmup", t + 1, "other", w_bias=np.nan, w_trauma=np.nan)
            for t in range(cfg["warmup"])]

    env.add_memories(cfg["delta"], trauma=trauma_valence)
    trauma_group = env.n_groups - 1
    trauma_node = next(iter(env.trauma_nodes))
    trauma_idx = [f + agent.N_AGENT for f in env.groups[trauma_group]["features"]]
    logs = {name: getattr(sim, name) for name in sim.LOGS}
    for t in range(cfg["measured"]):
        if observe:
            observe(t, sim, env, agent, trauma_group)
        if t == 0:   # the trauma's first recall
            sim.run(1, cfg["max_steps"], cue=trauma_group, start=trauma_node, **run_kw)
        else:
            sim.run(1, cfg["max_steps"], **run_kw)
        rows.append(row(logs, -1, "measured", t + 1,
                        "trauma" if sim.cue_groups[-1] == trauma_group else "other",
                        w_bias=agent.w[agent.BIAS], w_trauma=agent.w[trauma_idx].mean()))
    if observe:
        observe(cfg["measured"], sim, env, agent, trauma_group)
    return rows


def run_file(runs_dir, cond, seed, length=None):
    """Per-run cache file; length is given only when it differs from the
    default measured phase."""
    kappa, decay, tv = cond
    tag = f"_n{length}" if length else ""
    return os.path.join(runs_dir, f"kappa{kappa:g}_decay{decay:g}_tv{tv:g}{tag}_seed{seed}.csv")


def run_and_save(job):
    cond, seed, cfg, path = job
    t0 = time.time()
    pd.DataFrame(run_one((cond, seed, cfg))).to_csv(path, index=False)
    return path, time.time() - t0


def plan(args):
    """Config, output folders, the jobs to run for these arguments, and
    every job of every experiment (what trials.csv is assembled from)."""
    cfg = dict(CONFIG)
    if args.quick:
        cfg.update(QUICK)
    if args.seeds:
        cfg["n_seeds"] = args.seeds
    out_dir = os.path.join(HERE, "data_quick" if args.quick else "data")
    digest = hashlib.sha1(json.dumps({k: cfg[k] for k in RUN_KEYS}, sort_keys=True).encode()).hexdigest()[:10]
    runs_dir = os.path.join(out_dir, "runs", digest)

    def jobs_for(names):
        jobs = {}
        for name in names:
            conds, n_seeds, measured = experiments(cfg)[name]
            run_cfg = {**cfg, "measured": measured}
            length = None if measured == cfg["measured"] else measured
            for c in conds:
                for s in range(n_seeds):
                    path = run_file(runs_dir, c, s, length)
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
    kappa, seed, cfg = job
    cond = (kappa, cfg["default_decay"], cfg["trauma_valence"])
    times = sorted(cfg["snapshot_times"])
    shots = {}

    def observe(t, sim, env, agent, tg):
        if t in times:
            shots[t] = {"t": t, "trauma_group": tg,
                        "group_graph": group_graph(env, cfg["snapshot_group_links"])}

    rows = run_one((cond, seed, cfg), observe=observe)
    outcomes = [r["outcome"] for r in rows if r["phase"] == "measured"]
    return {"credit_specificity": kappa, "seed": seed, "cond": list(cond),
            "snapshots": [shots[t] for t in times if t in shots], "outcomes": outcomes}


def snapshots(cfg, out_dir, runs_dir, workers):
    """Run the snapshot runs and write <out_dir>/network/snapshots.json,
    checking each against its cached spectrum run."""
    jobs = [(kappa, seed, cfg) for kappa, seed in cfg["snapshot_runs"]]
    print(f"{len(jobs)} snapshot runs ({min(workers, len(jobs))} workers)", flush=True)
    with Pool(min(workers, len(jobs))) as pool:
        results = list(tqdm(pool.imap(snapshot_run, jobs), total=len(jobs), unit="run", desc="snapshots"))
    for r in results:
        cached = run_file(runs_dir, tuple(r["cond"]), r["seed"])
        label = f"kappa {r['credit_specificity']:g} seed {r['seed']}"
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
    call add_trauma() after warm-up and add_group(k) for the k-th added group."""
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

    def add_trauma():
        return seeded_add(T["net_seed"] + 1, trauma=T["trauma_valence"])

    def add_group(k):
        return seeded_add(T["net_seed"] + 100 + k)
    return env, add_trauma, add_group


def toy_run(job):
    """One toy run: warm-up, trauma, measured phase (a new group every
    grow_every retrievals); records outcomes, every node's memory strength
    at T["times"], and, for the first path_seeds seeds, the paths of a few
    retrievals after each time."""
    kappa, seed, T = job
    random.seed(1000 + seed)
    np.random.seed(1000 + seed)
    env, add_trauma, add_group = toy_network(T)
    agent = model.FeatureAgent(env, credit_specificity=kappa, alpha_psi=0.1, alpha_w=0.1, gamma=0.99,
                               temp=0.1, decay_rate=T["decay_rate"])
    sim = model.Simulator(agent, env)
    sim.warm_up(T["warmup"], T["max_steps"], time=T["trace_time"])
    tg = add_trauma()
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
    return {"kappa": kappa, "seed": seed, "nodes": sorted(env.graph.node_indices()),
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
    jobs = [(s, seed, T) for s in T["kappas"] for seed in range(T["seeds"])]
    with Pool(workers) as pool:
        res = list(tqdm(pool.imap(toy_run, jobs), total=len(jobs), unit="run", desc="toy"))
    env, add_trauma, add_group = toy_network(T)
    tg = add_trauma()
    added_at = {g: 0 for g in env.groups}
    for k in range(T["measured"] // T["grow_every"] if T["grow_every"] else 0):
        added_at[add_group(k)] = (k + 1) * T["grow_every"]
    nodes = sorted(env.graph.node_indices())
    structure = {"nodes": [{"id": n, "group": env.node_group[n], "trauma": n in env.trauma_nodes}
                           for n in nodes],
                 "edges": [(u, v, float(w)) for u, v, w in env.graph.weighted_edge_list()],
                 "trauma_group": tg, "added_at": added_at}
    assert all(r["nodes"] == nodes for r in res), "toy network differs between runs"
    by_kappa = {}
    for kappa in T["kappas"]:
        rs = [r for r in res if r["kappa"] == kappa]
        mean = {t: {"strength": {n: float(np.mean([r["shots"][t][n] for r in rs])) for n in rs[0]["shots"][t]}}
                for t in T["times"]}
        by_kappa[f"{kappa:g}"] = {"outcomes": [r["outcomes"] for r in rs], "cues": [r["cues"] for r in rs],
                                  "mean": mean, "paths": [dict(p, seed=r["seed"]) for r in rs for p in r["paths"]]}
    os.makedirs(os.path.join(out_dir, "toy"), exist_ok=True)
    path = os.path.join(out_dir, "toy", "toy.json")
    with open(path, "w") as f:
        json.dump({"config": T, "structure": structure, "kappas": by_kappa}, f)
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true", help="tiny smoke test, writes data_quick/")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--seeds", type=int, help="override n_seeds")
    ap.add_argument("--only", choices=EXPERIMENTS)
    ap.add_argument("--toy", action="store_true", help="run the toy network (TOY) and write toy/toy.json")
    ap.add_argument("--snapshots", action="store_true",
                    help="re-run SNAPSHOT_RUNS and write network/snapshots.json")
    args = ap.parse_args()

    cfg, out_dir, runs_dir, digest, jobs, all_jobs = plan(args)
    if args.toy:
        return toy(out_dir, args.workers, quick=args.quick)
    if args.snapshots:
        return snapshots(cfg, out_dir, runs_dir, args.workers)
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
    trials.to_csv(os.path.join(out_dir, "trials.csv"), index=False)
    with open(os.path.join(out_dir, "params.json"), "w") as f:
        json.dump({**cfg, "config_hash": digest}, f, indent=2)
    print(f"wrote {len(trials)} rows to {os.path.join(out_dir, 'trials.csv')}")


if __name__ == "__main__":
    sys.exit(main())
