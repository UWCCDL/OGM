"""Run the model v2 experiments and save trial-level results for analysis.ipynb.

Protocol (every run)
--------------------
1. Build a memory network with no trauma memory.
2. Healthy warm-up: WARMUP retrievals under the original stop rule (no report
   option), so the agent learns what specific memories are worth.
3. Trauma onset: a new 20-memory group whose first memory has valence
   TRAUMA_VALENCE.
4. MEASURED retrievals. Each is cued by the trauma group with probability
   P_TRAUMA_CUE, otherwise by a random group (cue = "other").

Experiments
-----------
main         The two poles of the spectrum, crossed with value decay:
             SV (SingleValueAgent) vs SF (FeatureAgent, alpha_bias = 0)
             x decay_rate in DECAY_RATES.
sensitivity  Where between the poles SF stops localizing avoidance:
             SF over ALPHA_BIAS_VALUES (plus SV as the pole) at SENS_DECAY.
spectrum     The OGM spectrum itself: SF over CONTENT_SHARES (content_share
             = how the total reward-learning rate alpha_w is split between
             memory content and the bias; 1 = content-specific blame, 0 = the
             pole, where only retrieval in general carries value), at
             moderate trauma (SPECTRUM_VALENCE),
             general-answer payoff SPECTRUM_GENERAL_REPORT and SENS_DECAY, with a
             long measured phase (SPECTRUM_MEASURED) to see where each agent
             settles. Main and sensitivity predate the merged axis
             and are parameterised by alpha_bias with content learning at
             alpha_w (content_share = 1 is alpha_bias = 0 there too).

Conditions shared between experiments are run once. Every condition is
(agent, alpha_bias, decay_rate, trauma_valence, general_report,
alpha_content); alpha_content is None (= alpha_w) unless lowered. A spectrum
point is stored as its (alpha_bias, alpha_content) pair, so it shares cached
runs with any earlier condition that had the same rates. Main and
sensitivity use the default TRAUMA_VALENCE and GENERAL_REPORT. An experiment
may also override the measured-phase length; such runs carry it in their file
name and in the run_length column, so they never mix with 600-trial runs.

Output (in data/, or data_quick/ with --quick)
------
trials.csv   one row per retrieval, for every condition whose runs exist
             (so --only adds to it rather than replacing it): agent,
             alpha_bias, decay_rate, trauma_valence, general_report, seed,
             phase (warmup / measured), trial, cue (trauma / other), outcome
             (specific / general), stop_cause, length, reward,
             trauma_encounter, alpha_content (content-feature learning
             rate; 0 for SV), content_share (alpha_content / (alpha_bias +
             alpha_content); 0 for SV), on_spectrum (True for SV and for SF
             runs whose two rates sum to alpha_w), run_length (measured trials in that run),
             and - measured trials only - w_bias (the
             agent's "retrieval in general" weight; SV's single value) and
             w_trauma (mean weight of the trauma group's features; SF only).
params.json  the configuration below, so the notebook can label everything.
toy/toy.json (--toy) the same model on a small network (TOY): 6 groups of
             6 events plus a trauma group, growing by one group every
             GROW_EVERY retrievals, run at TOY content shares with many
             seeds. Holds the network's structure, every run's outcomes, the
             network state (memory strength and P(continue) per node)
             averaged over seeds at TOY times, and a few example paths.
network/snapshots.json   (--snapshots) a few spectrum runs (SNAPSHOT_RUNS:
             content_share, seed) re-run with the same seed and inspected at
             SNAPSHOT_TIMES: the agent's probability of continuing at each
             node (and at the cue) of the trauma group, SNAPSHOT_OLD_GROUPS and the
             newest group, plus the paths of the next SNAPSHOT_WALKS
             retrievals, and the whole network at the level of groups (each
             group's memory strength and its SNAPSHOT_GROUP_LINKS strongest
             links to other groups). Each run is checked against its cached CSV.
runs/<config hash>/   one CSV per (condition, seed). Runs already there are
             skipped, so an interrupted run resumes. The hash covers only the
             settings that change a run (RUN_KEYS), so adding experiments
             reuses cached runs while a model/protocol change starts fresh.

Usage
-----
    python experiments.py                 # full run (long: run in background)
    python experiments.py --quick         # tiny smoke test -> data_quick/
    python experiments.py --workers 6 --seeds 5 --only main
    python experiments.py --only spectrum
    python experiments.py --snapshots     # network snapshots (after --only spectrum)
    python experiments.py --toy           # toy network across content shares (about a minute)
    python experiments.py --watch         # progress bar for a run already going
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
from tqdm.auto import tqdm

import model

HERE = os.path.dirname(os.path.abspath(__file__))

CONFIG = {
    # memory network
    "n_memories": 100,
    "num_groups": 5,
    "group_features": 3,
    "max_assoc_strength": 5.0,
    "trauma_boost": 1,          # extra activation of trauma memories in spreading activation
    "general_report": 0.5,      # payoff of a general answer (stopping at the cue)
    "event_report": 0.5,        # payoff of reporting a specific memory
    "trace_time": 0.1,          # Memory.decay time step per retrieval
    "delta": 20,                # new memories (one new group) added per retrieval
    "max_steps": 50,
    "levels": 2,                # response levels: specific vs general (omissions count as general)
    "cue_reward": "none",       # stopping at the cue teaches no reward (the cue is not a memory)
    # agent
    "alpha_psi": 0.1,
    "alpha_w": 0.1,
    "gamma": 0.99,
    "temp": 0.1,
    # protocol
    "warmup": 150,
    "measured": 600,
    "trauma_valence": -50,
    "p_trauma_cue": 0.25,
    # experiments
    "decay_rates": [0, 0.01, 0.02],
    "alpha_bias_values": [0, 0.0025, 0.005, 0.01, 0.02, 0.03, 0.1],
    "sens_decay": 0.01,
    "n_seeds": 10,
    "content_shares": [1, 0.75, 0.5, 0.3, 0.2, 0.1, 0.05, 0],
    "spectrum_valence": -10,
    "spectrum_general_report": 1,
    "spectrum_measured": 1500,
    "spectrum_seeds": 10,
    # network snapshots (--snapshots): spectrum runs re-run with the same
    # seed, inspected at these measured-phase times (retrievals done)
    "snapshot_runs": [[0.2, 5], [0.1, 4], [0.1, 1], [0.05, 4]],   # [content_share, seed]
    "snapshot_times": [0, 300, 700, 1400],
    "snapshot_walks": 5,            # retrievals recorded after each snapshot time
    "snapshot_old_groups": [0, 75, 150],   # pre-trauma groups shown (ids; 0-4 initial, then warm-up)
    "snapshot_group_links": 4,      # group-level network: strongest links kept per group
}

# Toy network (--toy): the same model on a small, fixed network, to illustrate
# what content share does to retrieval and to the network itself. Smaller
# network, shorter searches: the numbers differ from the main runs, the
# direction should not.
TOY = {
    "groups": 6, "events": 6,       # 6 groups of 6 events, plus the trauma group (6 events)
    "group_features": 3, "n_features": 30, "features_per_node": 4,
    "max_assoc_strength": 5.0, "max_steps": 15,
    "warmup": 150, "measured": 600, "p_trauma_cue": 0.25,
    "trauma_valence": -10, "general_report": 1.0, "event_report": 0.5, "trauma_boost": 1,
    "trace_time": 0.1, "decay_rate": 0.01,
    "content_shares": [1, 0.5, 0.2, 0.1, 0],
    "seeds": 40,
    "net_seed": 7,                  # the network (incl. the trauma group) is the same in every run
    "times": [0, 50, 150, 300, 600],  # measured retrievals done when the network is inspected
    "path_seeds": 3, "paths_per_time": 3,
    "grow_every": 50,               # a new group of `events` memories every this many retrievals (0 = fixed network)
}

QUICK = {"warmup": 10, "measured": 20, "n_seeds": 2,
         "spectrum_measured": 40, "spectrum_seeds": 1,
         "snapshot_times": [0, 10, 20, 30], "snapshot_old_groups": [0, 3, 8]}

# Settings that change what a single run does (the cache key). Experiment
# design lists, seed counts and the per-condition trauma_valence /
# general_report are not part of it. "levels" marks the model version.
RUN_KEYS = ["levels", "cue_reward", "n_memories", "num_groups", "group_features", "max_assoc_strength",
            "trauma_boost", "event_report", "trace_time", "delta", "max_steps",
            "alpha_psi", "alpha_w", "gamma", "temp", "warmup", "measured", "p_trauma_cue"]
EXPERIMENTS = ["main", "sensitivity", "spectrum"]


def share_rates(share, alpha_w):
    """(alpha_bias, alpha_content) of a content_share, as stored in a
    condition: rounded so float noise doesn't change file names, and
    alpha_content None when it equals alpha_w (the default)."""
    ab = round((1 - share) * alpha_w, 12)
    ac = round(share * alpha_w, 12)
    return ab, (None if ac == alpha_w else ac)


def experiments(cfg):
    """{experiment: (conditions, n_seeds, measured)}. A condition is
    (agent, alpha_bias, decay_rate, trauma_valence, general_report,
    alpha_content); alpha_bias is None for SV, which has no separate bias
    rate, and alpha_content is None for the default (alpha_w). measured is
    the length of the measured phase for that experiment's runs."""
    tv, sr, d0 = cfg["trauma_valence"], cfg["general_report"], cfg["sens_decay"]
    main = [(a, ab, d, tv, sr, None) for d in cfg["decay_rates"] for a, ab in (("SV", None), ("SF", 0))]
    sens = [("SV", None, d0, tv, sr, None)] + [("SF", ab, d0, tv, sr, None) for ab in cfg["alpha_bias_values"]]
    spv, sps = cfg["spectrum_valence"], cfg["spectrum_general_report"]
    spectrum = [("SF", *share_rates(c, cfg["alpha_w"]), d0, spv, sps) for c in cfg["content_shares"]]
    # Share 0 is the pole. SV is not included: it learns value like share 0
    # but cannot tell memories apart in psi either.
    spectrum = [(a, ab, d, v, s, ac) for a, ab, ac, d, v, s in spectrum]
    m = cfg["measured"]
    return {"main": (main, cfg["n_seeds"], m), "sensitivity": (sens, cfg["n_seeds"], m),
            "spectrum": (spectrum, cfg["spectrum_seeds"], cfg["spectrum_measured"])}


def run_one(job, observe=None):
    """One (condition, seed) run of the full protocol -> list of row dicts.

    observe(t, sim, env, agent, trauma_group), if given, is called before
    measured retrieval t + 1 (t = retrievals done so far) and once more at
    the end (t = measured). It must not draw random numbers or change the
    agent, so the run is identical with or without it."""
    (agent_name, alpha_bias, decay, trauma_valence, general_report, alpha_content), seed, cfg = job
    random.seed(seed)
    np.random.seed(seed)

    env = model.Memory(cfg["n_memories"], {i: 1 for i in range(cfg["n_memories"])},
                       num_groups=cfg["num_groups"], group_features=cfg["group_features"],
                       max_assoc_strength=cfg["max_assoc_strength"],
                       trauma=(None, cfg["trauma_boost"]),
                       general_report=general_report, event_report=cfg["event_report"])
    kw = dict(alpha_psi=cfg["alpha_psi"], alpha_w=cfg["alpha_w"], gamma=cfg["gamma"],
              temp=cfg["temp"], decay_rate=decay)
    if agent_name == "SV":
        agent = model.SingleValueAgent(env, **kw)
    else:
        agent = model.FeatureAgent(env, alpha_bias=alpha_bias, alpha_content=alpha_content, **kw)
    sim = model.Simulator(agent, env)
    run_kw = dict(time=cfg["trace_time"], delta=cfg["delta"])

    base = {"agent": agent_name, "alpha_bias": alpha_bias, "decay_rate": decay,
            "trauma_valence": trauma_valence, "general_report": general_report, "seed": seed,
            "alpha_content": 0.0 if agent_name == "SV" else agent.alpha_content,
            "run_length": cfg["measured"]}
    rows = []

    sim.warm_up(cfg["warmup"], cfg["max_steps"], **run_kw)
    wu = sim.warmup
    for t in range(cfg["warmup"]):
        rows.append({**base, "phase": "warmup", "trial": t + 1, "cue": "other",
                     "outcome": wu["outcomes"][t], "stop_cause": wu["stop_causes"][t],
                     "length": len(wu["record"][t]), "reward": wu["reward_totals"][t],
                     "trauma_encounter": wu["trauma_encounters"][t],
                     "w_bias": np.nan, "w_trauma": np.nan})

    env.add_memories(cfg["delta"], trauma=trauma_valence)
    trauma_group = env.n_groups - 1
    trauma_idx = ([f + agent.N_AGENT for f in env.groups[trauma_group]["features"]]
                  if agent.content else None)

    for t in range(cfg["measured"]):
        if observe:
            observe(t, sim, env, agent, trauma_group)
        cue = trauma_group if random.random() < cfg["p_trauma_cue"] else None
        sim.run(1, cfg["max_steps"], cue=cue, **run_kw)
        rows.append({**base, "phase": "measured", "trial": t + 1,
                     "cue": "trauma" if sim.cue_groups[-1] == trauma_group else "other",
                     "outcome": sim.outcomes[-1], "stop_cause": sim.stop_causes[-1],
                     "length": len(sim.record[-1]), "reward": sim.reward_totals[-1],
                     "trauma_encounter": sim.trauma_encounters[-1],
                     "w_bias": agent.w[agent.BIAS],
                     "w_trauma": agent.w[trauma_idx].mean() if trauma_idx else np.nan})
    if observe:
        observe(cfg["measured"], sim, env, agent, trauma_group)
    return rows


def run_file(runs_dir, cond, seed, length=None):
    """Per-run cache file. length is given only when it differs from the
    default measured phase (so the default runs keep their original names)."""
    f = lambda x: "None" if x is None else f"{x:g}"   # 0.0 and 0 name the same run
    agent, ab, d, tv, gr, ac = (cond[0],) + tuple(f(x) for x in cond[1:])
    tag = (f"_ac{ac}" if cond[5] is not None else "") + (f"_n{length}" if length else "")
    return os.path.join(runs_dir, f"{agent}_ab{ab}_decay{d}_tv{tv}_gr{gr}{tag}_seed{seed}.csv")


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
        cfg["n_seeds"] = cfg["spectrum_seeds"] = args.seeds
    out_dir = os.path.join(HERE, "data_quick" if args.quick else "data")
    run_cfg = {k: cfg[k] for k in RUN_KEYS}
    digest = hashlib.sha1(json.dumps(run_cfg, sort_keys=True).encode()).hexdigest()[:10]
    runs_dir = os.path.join(out_dir, "runs", digest)

    def jobs_for(names):
        jobs = {}
        for name in names:
            conds, n_seeds, measured = experiments(cfg)[name]
            run_cfg = cfg if measured == cfg["measured"] else {**cfg, "measured": measured}
            length = None if measured == cfg["measured"] else measured
            for c in conds:
                for s in range(n_seeds):
                    path = run_file(runs_dir, c, s, length)
                    jobs.setdefault(path, (c, s, run_cfg, path))
        return list(jobs.values())

    jobs = jobs_for([args.only] if args.only else EXPERIMENTS)
    return cfg, out_dir, runs_dir, digest, jobs, jobs_for(EXPERIMENTS)


def _node_info(env, agent, n):
    """A memory's place in the network and what the agent would do there:
    q = value of continuing, p = probability of continuing rather than
    reporting it as a specific memory."""
    q, p = agent.p_continue(env.node_features[n], env.event_report)
    return {"id": n, "group": env.node_group[n],
            "trauma": n in env.trauma[0], "q": q, "p": p}


def landscape(env, agent, gids):
    """The agent's stop/continue map over whole groups: for each group, the
    value and probability of continuing at its cue (stopping there is a
    general answer) and at each of its memories."""
    out = []
    for g in gids:
        q, p = agent.p_continue(env.groups[g]["features"], env.general_report)
        out.append({"group": g, "cue_q": q, "cue_p": p,
                    "nodes": [_node_info(env, agent, n) for n in env.groups[g]["members"]]})
    return out


def all_groups(env, agent):
    """Compact version of landscape() for every group in the network: value
    of continuing at the cue, and the mean and lowest over the group's
    events."""
    out = []
    for g, info in env.groups.items():
        eq = [agent.p_continue(env.node_features[n], env.event_report)[0] for n in info["members"]]
        out.append({"group": g, "cue_q": agent.p_continue(info["features"], env.general_report)[0],
                    "event_q_mean": float(np.mean(eq)), "event_q_min": float(np.min(eq))})
    return out


def group_edges(env, gids):
    """Every edge (u, v, weight) among the nodes of the given groups: the
    links inside each group and the cross-group links between them."""
    nodes = set()
    for g in gids:
        nodes.update(env.groups[g]["members"])
    return [(u, v, float(w)) for u in nodes for v, w in env.graph.adj(u).items() if v in nodes and u < v]


def strength(env, n):
    """Memory strength of node n: the base-level term of spreading activation,
    ln(sum of trace ** -0.5) - higher when recalled more often or more
    recently, falling as its traces age."""
    return float(np.log(sum(t ** -0.5 for t in env.graph[n])))


def group_graph(env, k):
    """The network at the level of groups (general events): each group's
    memory strength (mean over its events) and, for
    each group, its k strongest links to other groups (summed weight of the
    memory-to-memory links between the two groups)."""
    nodes = {}
    for g, info in env.groups.items():
        ev = [strength(env, n) for n in info["members"]]
        nodes[g] = {"group": g, "event_strength": float(np.mean(ev))}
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
    keep = set()
    order = np.argsort(-tot)
    taken = {}
    for i in order:
        a, b2 = int(pa[i]), int(pb[i])
        if taken.get(a, 0) < k or taken.get(b2, 0) < k:
            keep.add(int(i))
            taken[a] = taken.get(a, 0) + 1
            taken[b2] = taken.get(b2, 0) + 1
    links = [(int(pa[i]), int(pb[i]), float(tot[i]), int(cnt[i])) for i in sorted(keep)]
    return {"nodes": list(nodes.values()), "links": links,
            "n_memory_links": int(len(w)), "n_cross_links": int(cross.sum())}


def snapshot_run(job):
    """Re-run one spectrum run (same seed, so the same run) and inspect it at
    cfg["snapshot_times"]: the stop/continue map over the trauma group, a few
    pre-trauma groups and the newest group, with every edge among their nodes
    (and, in brief, over every group: all_groups), plus the next snapshot_walks
    retrievals (path, outcome, edges among the visited nodes), with values
    taken just after those retrievals."""
    share, seed, cfg = job
    ab, ac = share_rates(share, cfg["alpha_w"])
    cond = ("SF", ab, cfg["sens_decay"], cfg["spectrum_valence"], cfg["spectrum_general_report"], ac)
    run_cfg = {**cfg, "measured": cfg["spectrum_measured"]}
    times, k = sorted(cfg["snapshot_times"]), cfg["snapshot_walks"]
    shots = {}

    def observe(t, sim, env, agent, tg):
        if t in times:
            newest = max(g for g in env.groups if g != tg)
            shots[t] = {"t": t, "trauma_group": tg, "newest_group": newest, "n_groups": len(env.groups),
                        "w_bias": float(agent.w[agent.BIAS]), "w_gen": float(agent.w[agent.R_GEN]),
                        "w_spec": float(agent.w[agent.R_SPEC]),
                        "groups": landscape(env, agent, [tg] + list(cfg["snapshot_old_groups"]) + [newest]),
                        "all_groups": all_groups(env, agent),
                        "edges": group_edges(env, [tg] + list(cfg["snapshot_old_groups"]) + [newest]),
                        "group_graph": group_graph(env, cfg["snapshot_group_links"]),
                        "walks": []}
        if t - k in shots:
            for i in range(t - k, t):
                path = sim.record[i]
                visited = set(path)
                edges = [(u, v, float(w)) for u in visited for v, w in env.graph.adj(u).items()
                         if v in visited and u < v]
                cue_q, cue_p = agent.p_continue(env.groups[sim.cue_groups[i]]["features"], env.general_report)
                shots[t - k]["walks"].append({
                    "trial": i + 1, "cue_group": sim.cue_groups[i],
                    "cue": "trauma" if sim.cue_groups[i] == tg else "other",
                    "outcome": sim.outcomes[i], "stop_cause": sim.stop_causes[i],
                    "cue_q": cue_q, "cue_p": cue_p,
                    "nodes": [_node_info(env, agent, n) for n in path], "edges": edges})

    rows = run_one((cond, seed, run_cfg), observe=observe)
    outcomes = [r["outcome"] for r in rows if r["phase"] == "measured"]
    return {"content_share": share, "seed": seed, "cond": cond,
            "snapshots": [shots[t] for t in times if t in shots], "outcomes": outcomes}


def snapshots(cfg, out_dir, runs_dir, workers):
    """Run the snapshot runs and write <out_dir>/network/snapshots.json,
    checking each against its cached spectrum run."""
    jobs = [(share, seed, cfg) for share, seed in cfg["snapshot_runs"]]
    print(f"{len(jobs)} snapshot runs ({min(workers, len(jobs))} workers)", flush=True)
    with Pool(min(workers, len(jobs))) as pool:
        results = list(tqdm(pool.imap(snapshot_run, jobs), total=len(jobs), unit="run", desc="snapshots"))
    for r in results:
        cached = run_file(runs_dir, r["cond"], r["seed"], cfg["spectrum_measured"])
        if os.path.exists(cached):
            c = pd.read_csv(cached)
            c = c.loc[c["phase"] == "measured", "outcome"].tolist()
            same = np.mean([a == b for a, b in zip(c, r["outcomes"])]) if len(c) == len(r["outcomes"]) else np.nan
            print(f"share {r['content_share']:g} seed {r['seed']}: {same:.1%} of outcomes match the cached run")
        else:
            print(f"share {r['content_share']:g} seed {r['seed']}: no cached run to check against")
        r["cond"] = list(r["cond"])
    os.makedirs(os.path.join(out_dir, "network"), exist_ok=True)
    path = os.path.join(out_dir, "network", "snapshots.json")
    with open(path, "w") as f:
        json.dump({"walks_per_snapshot": cfg["snapshot_walks"], "runs": results}, f)
    print(f"wrote {path}")


def toy_network(T):
    """Build the toy network. Its structure is the same in every run: the
    initial groups come from net_seed, the trauma group and each group added
    later from their own fixed seeds. Returns (env, add_trauma, add_group);
    call add_trauma() after warm-up and add_group(k) for the k-th added group."""
    state = random.getstate()
    random.seed(T["net_seed"])
    n = T["groups"] * T["events"]
    env = model.Memory(n, {i: 1 for i in range(n)}, num_groups=T["groups"], group_features=T["group_features"],
                       n_features=T["n_features"], features_per_node=T["features_per_node"],
                       max_assoc_strength=T["max_assoc_strength"], trauma=(None, T["trauma_boost"]),
                       general_report=T["general_report"], event_report=T["event_report"])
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
    grow_every retrievals); records outcomes, every existing node's memory
    strength and P(continue) at T["times"], and, for the first path_seeds
    seeds, the paths of a few retrievals after each time."""
    share, seed, T = job
    random.seed(1000 + seed)
    np.random.seed(1000 + seed)
    env, add_trauma, add_group = toy_network(T)
    ab, ac = share_rates(share, 0.1)
    agent = model.FeatureAgent(env, alpha_psi=0.1, alpha_w=0.1, gamma=0.99, temp=0.1,
                               decay_rate=T["decay_rate"], alpha_bias=ab, alpha_content=ac)
    sim = model.Simulator(agent, env)
    sim.warm_up(T["warmup"], T["max_steps"], time=T["trace_time"])
    tg = add_trauma()
    shots, added = {}, 0

    def inspect(t):
        st, pc = {}, {}
        for n in env.graph.node_indices():
            st[n] = strength(env, n)
            pc[n] = agent.p_continue(env.node_features[n], env.event_report)[1]
        shots[t] = {"strength": st, "p": pc,
                    "cue_p": {g: agent.p_continue(info["features"], env.general_report)[1]
                              for g, info in env.groups.items()}}

    for t in range(T["measured"]):
        if t in T["times"]:
            inspect(t)
        cue = tg if random.random() < T["p_trauma_cue"] else None
        sim.run(1, T["max_steps"], cue=cue, time=T["trace_time"])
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
    return {"share": share, "seed": seed, "trauma_group": tg, "nodes": sorted(env.graph.node_indices()),
            "outcomes": "".join(code[o] for o in sim.outcomes),
            "cues": "".join("t" if c == tg else "o" for c in sim.cue_groups),
            "shots": shots, "paths": paths}


def toy(cfg, out_dir, workers, quick=False):
    """Run the toy experiment and write <out_dir>/toy/toy.json: the final
    network's structure (with when each group was added), per-seed outcome
    strings, and the network state averaged over seeds at each inspection
    time (node -> value, for the nodes that existed then)."""
    T = dict(cfg["toy"])
    if quick:
        T.update(seeds=2, measured=60, times=[0, 20, 60], path_seeds=1, grow_every=20)
    jobs = [(s, seed, T) for s in T["content_shares"] for seed in range(T["seeds"])]
    with Pool(workers) as pool:
        res = list(tqdm(pool.imap(toy_run, jobs), total=len(jobs), unit="run", desc="toy"))
    env, add_trauma, add_group = toy_network(T)
    tg = add_trauma()
    added_at = {g: 0 for g in env.groups}
    for k in range(T["measured"] // T["grow_every"] if T["grow_every"] else 0):
        added_at[add_group(k)] = (k + 1) * T["grow_every"]
    nodes = sorted(env.graph.node_indices())
    structure = {"nodes": [{"id": n, "group": env.node_group[n],
                            "trauma": n in env.trauma[0]} for n in nodes],
                 "edges": [(u, v, float(w)) for u, v, w in env.graph.weighted_edge_list()],
                 "trauma_group": tg, "added_at": added_at}
    assert all(r["nodes"] == nodes for r in res), "toy network differs between runs"
    by_share = {}
    for share in T["content_shares"]:
        rs = [r for r in res if r["share"] == share]
        mean = {}
        for t in T["times"]:
            ids = list(rs[0]["shots"][t]["strength"])
            mean[t] = {key: {n: float(np.mean([r["shots"][t][key][n] for r in rs])) for n in ids}
                       for key in ("strength", "p")}
            mean[t]["cue_p"] = {g: float(np.mean([r["shots"][t]["cue_p"][g] for r in rs]))
                                for g in rs[0]["shots"][t]["cue_p"]}
        by_share[f"{share:g}"] = {"outcomes": [r["outcomes"] for r in rs], "cues": [r["cues"] for r in rs],
                                  "mean": mean, "paths": [dict(p, seed=r["seed"]) for r in rs for p in r["paths"]]}
    os.makedirs(os.path.join(out_dir, "toy"), exist_ok=True)
    path = os.path.join(out_dir, "toy", "toy.json")
    with open(path, "w") as f:
        json.dump({"config": T, "structure": structure, "shares": by_share}, f)
    print(f"wrote {path}")


def watch(jobs, interval=5):
    """Progress bar for a run started elsewhere (e.g. in the background):
    counts finished per-run CSVs until all jobs are done. Ctrl-C stops
    watching without affecting the run."""
    done = lambda: sum(os.path.exists(j[3]) for j in jobs)
    with tqdm(total=len(jobs), initial=done(), unit="run", desc="experiments", smoothing=0) as bar:
        while bar.n < len(jobs):
            time.sleep(interval)
            bar.update(done() - bar.n)
    print("all runs finished - trials.csv is written once the experiment process wraps up")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true", help="tiny smoke test, writes data_quick/")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--seeds", type=int, help="override n_seeds")
    ap.add_argument("--only", choices=EXPERIMENTS)
    ap.add_argument("--toy", action="store_true",
                    help="run the toy-network experiment (TOY) and write toy/toy.json")
    ap.add_argument("--snapshots", action="store_true",
                    help="re-run SNAPSHOT_RUNS and write network/snapshots.json")
    ap.add_argument("--watch", action="store_true",
                    help="show a progress bar for a run already in progress (same other flags)")
    args = ap.parse_args()

    cfg, out_dir, runs_dir, digest, jobs, all_jobs = plan(args)
    if args.watch:
        return watch(jobs)
    if args.toy:
        return toy({**cfg, "toy": TOY}, out_dir, args.workers, quick=args.quick)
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
    # runs cached before run_length existed are default-length runs
    trials["run_length"] = trials.get("run_length", np.nan)
    trials["run_length"] = trials["run_length"].fillna(cfg["measured"]).astype(int)
    # runs cached before alpha_content existed: SF learned content at alpha_w,
    # SV has no content features
    trials["alpha_content"] = trials.get("alpha_content", np.nan)
    trials["alpha_content"] = trials["alpha_content"].fillna(
        trials["agent"].map({"SV": 0.0}).fillna(cfg["alpha_w"]))
    # position on the merged spectrum; only meaningful where on_spectrum
    total = trials["alpha_bias"].fillna(0) + trials["alpha_content"]
    trials["content_share"] = np.where(trials["agent"] == "SV", 0.0,
                                       (trials["alpha_content"] / total.where(total > 0)).round(10))
    trials["on_spectrum"] = (trials["agent"] == "SV") | np.isclose(total, cfg["alpha_w"])
    trials.to_csv(os.path.join(out_dir, "trials.csv"), index=False)
    with open(os.path.join(out_dir, "params.json"), "w") as f:
        json.dump({**cfg, "config_hash": digest}, f, indent=2)
    print(f"wrote {len(trials)} rows to {os.path.join(out_dir, 'trials.csv')}")


if __name__ == "__main__":
    sys.exit(main())
