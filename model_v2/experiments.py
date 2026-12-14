"""Run the model v2 experiments and save trial-level results for analysis.ipynb.

Protocol (every run)
--------------------
1. Build a memory network with no trauma memory.
2. Healthy warm-up: WARMUP retrievals with no trauma in the network, so the
   agent learns what specific memories are worth.
3. Trauma onset: a new 20-memory group whose first memory has valence
   TRAUMA_VALENCE.
4. MEASURED retrievals. Each is cued by the trauma group with probability
   P_TRAUMA_CUE, otherwise by a random group (cue = "other").

Experiments
-----------
Every agent is a successor-feature learner (FeatureAgent) placed on one
axis, content_share: how the total reward-learning rate alpha_w is split
between memory content (alpha_content = share x alpha_w) and the bias
feature, "retrieval in general" (alpha_bias = (1 - share) x alpha_w).
1 = local credit (blame stays on content); 0 = global credit, where only
retrieval in general carries value.

main         The two ends of the spectrum (content share 1 vs 0) at strong
             trauma. The notebook's main result uses DEFAULT_DECAY; the
             other DECAY_RATES are a robustness check.
spectrum     Content shares (SPECTRUM_SHARES) at the main settings (MEASURED,
             DEFAULT_DECAY) for each trauma valence in
             SPECTRUM_VALENCES: where along content share runs tip into OGM.
             At the main trauma (-50) the tipping happens close to share 1,
             so the grid is finest there. Adding milder valences explores
             how the tipping point depends on severity.
runlength    A few of those shares (RUNLENGTH_SHARES) with a longer measured
             phase (LONG_MEASURED retrievals): does time in OGM depend on how
             long the runs are, and does relapse repeat? Same seeds, so each
             run continues the matching 600-retrieval run exactly.

Conditions shared between experiments are run once. Every condition is
(agent, alpha_bias, decay_rate, trauma_valence, alpha_content), agent always
"SF"; alpha_content is None (= alpha_w) unless lowered. A content share is stored as its (alpha_bias, alpha_content) pair,
so it shares cached runs with any earlier condition that had the same rates. Main uses
the default TRAUMA_VALENCE. An experiment
may also override the measured-phase length; such runs carry it in their file
name and in the run_length column, so they never mix with 600-trial runs.

Output (in data/, or data_quick/ with --quick)
------
trials.csv   one row per retrieval, for every condition whose runs exist
             (so --only adds to it rather than replacing it): agent,
             alpha_bias, decay_rate, trauma_valence, seed,
             phase (warmup / measured), trial, cue (trauma / other), outcome
             (specific / general), stop_cause, length, reward,
             trauma_encounter, alpha_content (content-feature learning
             rate), content_share (alpha_content / (alpha_bias +
             alpha_content)), on_spectrum (True when the two rates sum to
             alpha_w), run_length (measured trials in that run),
             and - measured trials only - w_bias (the
             agent's "retrieval in general" weight) and
             w_trauma (mean weight of the trauma group's features).
params.json  the configuration below, so the notebook can label everything.
toy/toy.json (--toy) the same model on a small network (TOY): 6 groups of
             6 events plus a trauma group, growing by one group every
             GROW_EVERY retrievals, run at TOY content shares with many
             seeds. Holds the network's structure, every run's outcomes, the
             network state (memory strength and P(continue) per node)
             averaged over seeds at TOY times, and a few example paths.
network/snapshots.json   (--snapshots) a few spectrum runs at the main settings
             (SNAPSHOT_RUNS: content_share, seed) re-run with the same seed and inspected at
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
    # extra activation of the trauma memory in spreading activation (an odds
    # ratio of e**boost under softmax). Off: the trauma is as accessible as its
    # links and memory strength make it; a boost only moves the threshold
    # along content share, like trauma severity.
    "trauma_boost": 0,
    # spreading activation picks the next memory by softmax over activation
    # (ACT-R's noisy-max rule; depends only on differences in activation)
    "choice": "softmax",
    "choice_temp": 1.0,
    "trace_time": 0.1,          # Memory.decay time step per retrieval
    "delta": 20,                # new memories (one new group) added per retrieval
    "max_steps": 50,
    "levels": 2,                # response levels: specific vs general (omissions count as general)
    "stop_rule": "value_positive",  # model version: search on while searching is expected to pay; no cost or payoffs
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
    # value decay: every learned reward weight shrinks by this fraction per
    # retrieval (half-life ~69 retrievals at 0.01). Slow against learning
    # (alpha_w) and the gap between trauma encounters, fast against a run.
    "default_decay": 0.01,
    "decay_rates": [0, 0.01, 0.02],     # robustness check (main experiment)
    "n_seeds": 10,
    "spectrum_shares": [1, 0.99, 0.975, 0.95, 0.9, 0.8, 0.75, 0.5, 0],
    "spectrum_valences": [-50],     # trauma severity; add milder values (e.g. -25, -10) to explore it
    "runlength_shares": [1, 0.9, 0.8, 0.75, 0],   # run-length check
    "long_measured": 1500,
    # network snapshots (--snapshots): spectrum runs at the main settings re-run
    # with the same seed, inspected at these measured-phase times (retrievals done)
    "snapshot_runs": [[1, 0], [0.95, 0], [0.9, 0], [0, 0]],   # [content_share, seed]
    "snapshot_times": [0, 150, 300, 550],
    "snapshot_walks": 5,            # retrievals recorded after each snapshot time
    "snapshot_old_groups": [0, 75, 150],   # pre-trauma groups shown (ids; 0-4 initial, then warm-up)
    "snapshot_group_links": 4,      # group-level network: strongest links kept per group
}

# Toy network (--toy): the same model on a small, fixed network, to illustrate
# what content share does to retrieval and to the network itself. Smaller
# network, shorter searches: the numbers differ from the main runs, the
# direction should not. Trauma valence and decay match the main settings.
TOY = {
    "groups": 6, "events": 6,       # 6 groups of 6 events, plus the trauma group (6 events)
    "group_features": 3, "n_features": 30, "features_per_node": 4,
    "max_assoc_strength": 5.0, "max_steps": 15,
    "warmup": 150, "measured": 600, "p_trauma_cue": 0.25,
    "trauma_valence": -50, "trauma_boost": 0,
    "trace_time": 0.1, "decay_rate": 0.01, "choice": "softmax", "choice_temp": 1.0,
    "content_shares": [1, 0.5, 0.2, 0.1, 0],
    "seeds": 40,
    "net_seed": 7,                  # the network (incl. the trauma group) is the same in every run
    "times": [0, 50, 150, 300, 600],  # measured retrievals done when the network is inspected
    "path_seeds": 3, "paths_per_time": 3,
    "grow_every": 50,               # a new group of `events` memories every this many retrievals (0 = fixed network)
}

QUICK = {"warmup": 10, "measured": 20, "n_seeds": 2,
         "snapshot_times": [0, 5, 10, 15], "snapshot_old_groups": [0, 3, 8],
         "long_measured": 40}

# Settings that change what a single run does (the cache key). Experiment
# design lists, seed counts and the per-condition trauma_valence are not part
# of it. "levels" and "stop_rule" mark the model version.
RUN_KEYS = ["levels", "stop_rule", "cue_reward", "n_memories", "num_groups", "group_features", "max_assoc_strength",
            "trauma_boost", "choice", "choice_temp", "trace_time", "delta", "max_steps",
            "alpha_psi", "alpha_w", "gamma", "temp", "warmup", "measured", "p_trauma_cue"]
EXPERIMENTS = ["main", "spectrum", "runlength"]


def share_rates(share, alpha_w):
    """(alpha_bias, alpha_content) of a content_share, as stored in a
    condition: rounded so float noise doesn't change file names, and
    alpha_content None when it equals alpha_w (the default)."""
    ab = round((1 - share) * alpha_w, 12)
    ac = round(share * alpha_w, 12)
    return ab, (None if ac == alpha_w else ac)


def experiments(cfg):
    """{experiment: (conditions, n_seeds, measured)}. A condition is
    (agent, alpha_bias, decay_rate, trauma_valence, alpha_content);
    alpha_content is None for the default (alpha_w). measured is the length
    of the measured phase for that experiment's runs."""
    tv, d0 = cfg["trauma_valence"], cfg["default_decay"]

    def cond(share, decay, valence):
        ab, ac = share_rates(share, cfg["alpha_w"])
        return ("SF", ab, decay, valence, ac)

    main = [cond(c, d, tv) for d in cfg["decay_rates"] for c in (1, 0)]
    spectrum = [cond(c, d0, v) for v in cfg["spectrum_valences"] for c in cfg["spectrum_shares"]]
    m = cfg["measured"]
    runlength = [cond(c, d0, tv) for c in cfg["runlength_shares"]]
    return {"main": (main, cfg["n_seeds"], m), "spectrum": (spectrum, cfg["n_seeds"], m),
            "runlength": (runlength, cfg["n_seeds"], cfg["long_measured"])}


def run_one(job, observe=None):
    """One (condition, seed) run of the full protocol -> list of row dicts.

    observe(t, sim, env, agent, trauma_group), if given, is called before
    measured retrieval t + 1 (t = retrievals done so far) and once more at
    the end (t = measured). It must not draw random numbers or change the
    agent, so the run is identical with or without it."""
    (agent_name, alpha_bias, decay, trauma_valence, alpha_content), seed, cfg = job
    random.seed(seed)
    np.random.seed(seed)

    env = model.Memory(cfg["n_memories"], {i: 1 for i in range(cfg["n_memories"])},
                       num_groups=cfg["num_groups"], group_features=cfg["group_features"],
                       max_assoc_strength=cfg["max_assoc_strength"],
                       trauma=(None, cfg["trauma_boost"]),
                       choice=cfg["choice"], choice_temp=cfg["choice_temp"])
    kw = dict(alpha_psi=cfg["alpha_psi"], alpha_w=cfg["alpha_w"], gamma=cfg["gamma"],
              temp=cfg["temp"], decay_rate=decay)
    agent = model.FeatureAgent(env, alpha_bias=alpha_bias, alpha_content=alpha_content, **kw)
    sim = model.Simulator(agent, env)
    run_kw = dict(time=cfg["trace_time"], delta=cfg["delta"])

    base = {"agent": agent_name, "alpha_bias": alpha_bias, "decay_rate": decay,
            "trauma_valence": trauma_valence, "seed": seed,
            "alpha_content": agent.alpha_content,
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
    agent, ab, d, tv, ac = (cond[0],) + tuple(f(x) for x in cond[1:])
    tag = (f"_ac{ac}" if cond[4] is not None else "") + (f"_n{length}" if length else "")
    return os.path.join(runs_dir, f"{agent}_ab{ab}_decay{d}_tv{tv}{tag}_seed{seed}.csv")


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
    stopping there with it as a specific answer."""
    q, p = agent.p_continue(env.node_features[n])
    return {"id": n, "group": env.node_group[n],
            "trauma": n in env.trauma[0], "q": q, "p": p}


def landscape(env, agent, gids):
    """The agent's stop/continue map over whole groups: for each group, the
    value and probability of continuing at its cue (stopping there is a
    general answer) and at each of its memories."""
    out = []
    for g in gids:
        q, p = agent.p_continue(env.groups[g]["features"])
        out.append({"group": g, "cue_q": q, "cue_p": p,
                    "nodes": [_node_info(env, agent, n) for n in env.groups[g]["members"]]})
    return out


def all_groups(env, agent):
    """Compact version of landscape() for every group in the network: value
    of continuing at the cue, and the mean and lowest over the group's
    events."""
    out = []
    for g, info in env.groups.items():
        eq = [agent.p_continue(env.node_features[n])[0] for n in info["members"]]
        out.append({"group": g, "cue_q": agent.p_continue(info["features"])[0],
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
    cond = ("SF", ab, cfg["default_decay"], cfg["trauma_valence"], ac)
    run_cfg = cfg
    times, k = sorted(cfg["snapshot_times"]), cfg["snapshot_walks"]
    shots = {}

    def observe(t, sim, env, agent, tg):
        if t in times:
            newest = max(g for g in env.groups if g != tg)
            shots[t] = {"t": t, "trauma_group": tg, "newest_group": newest, "n_groups": len(env.groups),
                        "w_bias": float(agent.w[agent.BIAS]),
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
                cue_q, cue_p = agent.p_continue(env.groups[sim.cue_groups[i]]["features"])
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
        cached = run_file(runs_dir, r["cond"], r["seed"], None)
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
                       choice=T.get("choice", "proportional"), choice_temp=T.get("choice_temp", 1.0))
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
            pc[n] = agent.p_continue(env.node_features[n])[1]
        shots[t] = {"strength": st, "p": pc,
                    "cue_p": {g: agent.p_continue(info["features"])[1]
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
    # runs cached before alpha_content existed learned content at alpha_w
    trials["alpha_content"] = trials.get("alpha_content", np.nan)
    trials["alpha_content"] = trials["alpha_content"].fillna(cfg["alpha_w"])
    # position on the spectrum; only meaningful where on_spectrum
    total = trials["alpha_bias"] + trials["alpha_content"]
    trials["content_share"] = (trials["alpha_content"] / total.where(total > 0)).round(10)
    trials["on_spectrum"] = np.isclose(total, cfg["alpha_w"])
    trials.to_csv(os.path.join(out_dir, "trials.csv"), index=False)
    with open(os.path.join(out_dir, "params.json"), "w") as f:
        json.dump({**cfg, "config_hash": digest}, f, indent=2)
    print(f"wrote {len(trials)} rows to {os.path.join(out_dir, 'trials.csv')}")


if __name__ == "__main__":
    sys.exit(main())
