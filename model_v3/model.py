"""OGM model v3 (v3.1 and v3.2): functional avoidance in cued autobiographical retrieval.

Retrieval is a walk through an associative memory network (Memory) of
specific events organised in groups (general events). Each retrieval starts
at the general level - the cue, which names a general event - and can
descend into the cued group's events and on through the network. At every
step an RL agent (FeatureAgent) decides whether searching on is worth it: it
keeps going while it expects the memories ahead to pay, and stops otherwise.
A retrieval ends as a specific answer (stopped on a memory) or a general one
(stopped at the cue); omissions count as general.

Where the blame for an aversive memory lands follows from how that memory is
encoded. Two versions share this code (experiments.py --version):

v3.1  Each experience supports a fixed amount of learning (alpha_w), shared
      equally among the features in mind (normalized=True): the memory's
      content features and "retrieval in general", a constant feature present
      in every memory (constant_feature=True). The trauma memory's
      elaboration - how many distinctive features it has, features no other
      memory shares - sets how much of the blame retrieval in general takes.
v3.2  No constant feature and a plain delta rule (every active feature
      learns at the full rate). The trauma memory's associative overlap -
      how many features it shares with ordinary memories - carries its blame
      to the searches that expect those features.

Value decay (decay_rate) lets learned values fade.

Simulator runs retrievals, including a healthy warm_up before trauma onset.
experiments.py runs the experiments; analysis.ipynb and network.ipynb show
the results.
"""
import math
import random
from collections import Counter, defaultdict

import numpy as np
import rustworkx as rx


class Memory:
    """Associative memory network with a two-level hierarchy (Conway's
    Self-Memory System): each group is a general event and its member nodes
    are specific events. The general level has no node of its own: it is the
    cue (the group's defining features), where every retrieval starts.

    Each node carries a set of features: group_features exclusive to its
    group plus random individual features from a pool of n_features. Edge
    weights follow ACT-R's fan effect (_edge_weight). Each node's data is
    its list of trace ages; memory strength (the base-level term of
    activation) is ln(sum of age ** -0.5). Every ordinary memory pays reward
    +1 when visited; a trauma memory pays its valence.

    A trauma memory (add_memories(..., trauma=...)) has its group's features
    plus `elaboration` distinctive features of its own (fresh indices no other
    memory carries, so they add detail but no links) and `overlap`
    individual features from the shared pool (features ordinary memories
    carry too, so they link it to them).
    """

    def __init__(self, n, n_features=50, features_per_node=5, num_groups=0, group_features=0,
                 max_assoc_strength=1.6, sigma=0.1, var=1, thres=0, choice_temp=1.0,
                 cue_noise=False):
        self.n_features = n_features
        self.features_per_node = features_per_node
        self.group_features = group_features
        self.max_assoc_strength = max_assoc_strength
        self.var = var          # SD of the noise on structural edge weights
        # cue_noise: links from a group's cue to its memories get the same fixed
        # noise as links between memories (v3.2). Off: they carry none (v3.1).
        self.cue_noise = cue_noise
        self.cue_link_noise = {}    # memory -> noise on the link from its group's cue
        self.sigma = sigma      # SD of the noise on activation at each step
        self.thres = thres      # activation a neighbour must exceed to be reachable
        # Spreading activation picks the next memory in proportion to
        # exp(activation / choice_temp) (ACT-R's noisy-max rule).
        self.choice_temp = choice_temp

        # node_group labels every node; groups maps a group id to its
        # defining features and member nodes.
        self.node_group = {}
        self.groups = {}
        self.n_groups = num_groups
        self.cue = None
        self.cue_group = None
        self.state = None

        # Group-defining features live in their own index range after the
        # n_features pool, so they never collide with individual features.
        # total_features grows each time a group is created.
        self.total_features = n_features

        # feature_fan counts, for every feature, how many nodes carry it (the
        # ACT-R fan); feature_nodes indexes the nodes carrying each feature.
        self.node_features = {}
        self.feature_fan = Counter()
        self.feature_nodes = defaultdict(list)
        group_size = n // num_groups if num_groups else 0
        group_blocks = [self._new_group_features() for _ in range(num_groups)]
        for node in range(n):
            if group_size and node < group_size * num_groups:
                gid = node // group_size
                group_feats = group_blocks[gid]
            else:
                gid = None
                group_feats = set()
            individual_count = max(features_per_node - len(group_feats), 0)
            feats = group_feats | set(random.sample(range(n_features), individual_count))
            self._set_features(node, feats)
            self.node_group[node] = gid

        if group_features > 0:
            for gid, group_feats in enumerate(group_blocks):
                members = [node for node in range(n) if self.node_group[node] == gid]
                self.groups[gid] = {"features": set(group_feats), "members": members}

        graph = rx.PyGraph()
        graph.add_nodes_from([[1]] * n)
        edges = []
        for i in range(n):
            for j in range(i + 1, n):
                w = self._edge_weight(self.node_features[i], self.node_features[j])
                if w is not None:
                    edges.append((i, j, w))
        graph.add_edges_from(edges)
        self.graph = graph
        self.current_graph = graph.copy()
        self.rewards = {i: 1 for i in range(n)}
        self.trauma_nodes = set()
        self._draw_cue_noise(range(n))

    def _set_features(self, idx, feats):
        """Give node idx its feature set, updating the fan counts and the
        feature -> nodes index used to find edge candidates."""
        self.node_features[idx] = feats
        self.feature_fan.update(feats)
        for f in feats:
            self.feature_nodes[f].append(idx)

    def _new_group_features(self):
        """Allocate a fresh block of group_features indices, exclusive to one
        group, from the growing group-feature pool beyond n_features."""
        start = self.total_features
        self.total_features += self.group_features
        return set(range(start, self.total_features))

    def _edge_weight(self, features_a, features_b):
        """ACT-R fan-effect strength of association between two feature sets.

        Each shared feature contributes S_ji = max_assoc_strength -
        ln(fan(feature)), where fan is the number of nodes carrying it, so
        nodes sharing more, or more distinctive, features are linked more
        strongly. Returns None (no edge) if nothing is shared or the summed
        strength plus noise is non-positive.
        """
        shared = features_a & features_b
        if not shared:
            return None
        strength = sum(
            self.max_assoc_strength - math.log(self.feature_fan[f]) for f in shared
        ) + random.gauss(0, self.var)
        return strength if strength > 0 else None

    def add_memories(self, n, trauma=None, elaboration=0, overlap=0):
        """Add n new memories as one new group (a new general event): they
        share group_features features exclusive to the group plus random
        individual features, and are linked to each other and to existing
        memories by the same fan-effect rule. trauma: if given, the first new
        memory is a trauma memory with this reward (e.g. -50), made of the
        group's features, `elaboration` distinctive features of its own and
        `overlap` individual features from the shared pool."""
        existing = set(self.graph.node_indices())
        new_indices = list(self.graph.add_nodes_from([[1]] * n))

        group_feats = self._new_group_features()
        gid = self.n_groups
        self.n_groups += 1
        individual_count = max(self.features_per_node - len(group_feats), 0)
        for idx in new_indices:
            if trauma is not None and idx == new_indices[0]:
                start = self.total_features
                self.total_features += elaboration
                own = set(range(start, self.total_features))
                feats = group_feats | own | set(random.sample(range(self.n_features), overlap))
            else:
                feats = group_feats | set(random.sample(range(self.n_features), individual_count))
            self._set_features(idx, feats)
            self.node_group[idx] = gid
        if group_feats:
            self.groups[gid] = {"features": set(group_feats), "members": list(new_indices)}

        # Edges within the new group.
        intra_edges = []
        for i in range(n):
            for j in range(i + 1, n):
                a, b = new_indices[i], new_indices[j]
                w = self._edge_weight(self.node_features[a], self.node_features[b])
                if w is not None:
                    intra_edges.append((a, b, w))
        self.graph.add_edges_from(intra_edges)

        # Edges to existing memories. Only memories sharing a feature can be
        # linked, so candidates come from the feature -> nodes index, in
        # ascending order.
        cross_edges = []
        for ni in new_indices:
            candidates = set()
            for f in self.node_features[ni]:
                candidates.update(self.feature_nodes[f])
            for ei in sorted(candidates & existing):
                w = self._edge_weight(self.node_features[ni], self.node_features[ei])
                if w is not None:
                    cross_edges.append((ni, ei, w))
        self.graph.add_edges_from(cross_edges)

        self.rewards.update({idx: 1 for idx in new_indices})
        if trauma is not None:
            self.rewards[new_indices[0]] = trauma
            self.trauma_nodes.add(new_indices[0])
        self._draw_cue_noise(new_indices)

    def _draw_cue_noise(self, nodes):
        """With cue_noise, draw each new memory's noise on the link from its
        group's cue: once, like the noise on a link between memories."""
        if self.cue_noise:
            for node in nodes:
                self.cue_link_noise[node] = random.gauss(0, self.var)

    def initialize_state(self, cue=None):
        """Start a retrieval at a cue, as in the Autobiographical Memory Test:
        the cue is a group's defining features and also the general level
        (state = None), so stopping there is a general answer. cue: a group
        id, or None for a random group."""
        if cue is None:
            cue = random.choice(list(self.groups))
        self.cue_group = cue
        self.cue = set(self.groups[cue]["features"])
        self.state = None

    def current_features(self):
        """Features of what is in mind: the cue before any memory has been
        reached, otherwise the current memory's features."""
        return self.cue if self.state is None else self.node_features[self.state]

    def _cue_strength(self, node):
        """Fan-effect strength from the cue to one of its group's memories: as
        _edge_weight, including the fixed noise if cue_noise."""
        shared = self.cue & self.node_features[node]
        if not shared:
            return None
        strength = sum(self.max_assoc_strength - math.log(self.feature_fan[f]) for f in shared)
        strength += self.cue_link_noise.get(node, 0)
        return strength if strength > 0 else None

    def spreading_activation(self):
        """One step of the search: pick the next memory among the neighbours
        of what is in mind, by softmax over activation (link strength +
        memory strength + noise; neighbours at or below thres are out). From
        the cue, the neighbours are the cued group's memories. The memory
        reached gets a new trace; the one left is removed from this
        retrieval's working copy of the network, so a search cannot go back.
        Returns the next memory, or False at a dead end."""
        graph = self.current_graph
        if self.state is None:
            adj = {}
            for n in self.groups[self.cue_group]["members"]:
                s = self._cue_strength(n)
                if s is not None:
                    adj[n] = s
        else:
            adj = graph.adj(self.state)
        neighbors = list(adj.keys())
        activations = []
        for j in neighbors:
            sum_t = sum(trace ** -0.5 for trace in graph[j])
            activation = adj[j] + math.log(sum_t) + random.gauss(0, self.sigma)
            activations.append(activation if activation > self.thres else 0)
        if sum(activations) == 0:
            return False
        top = max(a for a in activations if a > 0)
        weights = [math.exp((a - top) / self.choice_temp) if a > 0 else 0 for a in activations]
        next_state = random.choices(neighbors, weights=weights, k=1)[0]
        self.graph[next_state] = self.graph[next_state] + [1]
        if self.state is not None:
            graph.remove_node(self.state)
        return next_state

    def decay(self, time):
        """Age every trace by time, so memory strength fades."""
        for node in self.graph.node_indices():
            self.graph[node] = [trace + time for trace in self.graph[node]]


class FeatureAgent:
    """Successor-feature agent over the network's per-memory feature sets.

    A memory's state representation phi(s) is multi-hot over its features
    (and the cue's over the cue's features), plus, if constant_feature, a
    constant feature (BIAS, index 0) that is on in every state, like a
    regression intercept: its weight learns the reward common to all
    memories, so never-searched groups inherit a baseline value. Network
    feature k is agent index k + 1 (index 0 stays unused without the constant
    feature).

    Two successor matrices: psi is the on-policy SR (target
    phi(s) + gamma * psi(s'), or phi(s) when retrieval ends at s); psi_c is
    the SR *given the agent continues* (target gamma * psi(s'), learned only
    on transitions where it continued), so w @ psi_c(s) is the value of
    continuing: the memory rewards the agent expects to collect if it
    searches on from s.

    Stop rule: continue with probability sigmoid(value of continuing / temp).
    Stopping pays nothing, at the cue (a general answer) or on a memory (a
    specific one), so neither kind of answer is preferred for itself.

    normalized=True: each update has a fixed budget (alpha_w for the reward
    weights, alpha_psi for the successor matrices) shared equally among the
    features active in the state, the constant feature included, so each
    learns at budget / (number of active features). A state with more
    features spreads the same change in prediction over more of them.
    normalized=False: the plain delta rule, every active feature learns at
    the full alpha. decay_rate shrinks every reward weight by that fraction
    per retrieval; psi does not decay.
    """

    BIAS = 0
    N_AGENT = 1
    GROW_CHUNK = 256

    def __init__(self, network, alpha_psi=0.6, alpha_w=0.3, gamma=0.9, temp=0.1, decay_rate=0.0,
                 constant_feature=True, normalized=True):
        self.network = network
        self.constant_feature = constant_feature
        self.normalized = normalized
        self.alpha_psi = alpha_psi
        self.alpha_w = alpha_w
        self.gamma = gamma
        self.temp = temp
        self.decay_rate = decay_rate
        n = self._n_needed()
        self.psi = np.zeros((n, n))    # expected discounted future feature occupancy, per feature
        self.psi_c = np.zeros((n, n))  # same, given the search continues
        self.w = np.zeros(n)           # reward weight per feature
        self._prev = None     # (indices, reward) of a state the agent continued from, awaiting its successor
        self._current = None  # (indices, reward) of the state the agent is in

    def _n_needed(self):
        return self.network.total_features + self.N_AGENT

    def _idx(self, features):
        idx = [f + self.N_AGENT for f in features]
        return idx + [self.BIAS] if self.constant_feature else idx

    def _rate(self, alpha, idx):
        """Per-feature learning rate: the budget shared among the active
        features (normalized) or the full alpha (plain delta rule)."""
        return alpha / len(idx) if self.normalized else alpha

    def _learn_w(self, idx, target):
        """Delta rule for the reward weights of the active features idx."""
        err = target - self.w[idx].sum()
        self.w[idx] += self._rate(self.alpha_w, idx) * err

    def _phi(self, idx):
        v = np.zeros(len(self.w))
        v[idx] = 1.0
        return v

    def _psi_of(self, idx):
        return self.psi[idx].sum(axis=0)

    def _psi_c_of(self, idx):
        return self.psi_c[idx].sum(axis=0)

    def _grow_to(self, n):
        """Pad psi/psi_c/w with zeros when the network has allocated new
        features (a new group) - in chunks, so the matrices aren't copied on
        every retrieval. The extra rows and columns stay zero."""
        if n <= len(self.w):
            return
        pad = max(n - len(self.w), self.GROW_CHUNK)
        self.psi = np.pad(self.psi, ((0, pad), (0, pad)))
        self.psi_c = np.pad(self.psi_c, ((0, pad), (0, pad)))
        self.w = np.pad(self.w, (0, pad))

    def policy(self, r, force=False):
        """Learn from the step just taken and decide whether to keep
        searching (True) or stop here (False). r is the reward of the memory
        in mind, or None at the cue: no memory is experienced there, so no
        reward is learned for it (the move from the cue to the first memory
        is still learned in psi). force: keep searching whatever the agent
        would decide (the decision is still drawn, so the random stream is
        the same)."""
        self._grow_to(self._n_needed())
        i1 = self._idx(self.network.current_features())
        if self._prev is not None:
            ip, r_prev = self._prev
            nxt = self._psi_of(i1)
            a = self._rate(self.alpha_psi, ip)
            self.psi[ip] += a * (self._phi(ip) + self.gamma * nxt - self._psi_of(ip))
            self.psi_c[ip] += a * (self.gamma * nxt - self._psi_c_of(ip))
            if r_prev is not None:
                self._learn_w(ip, r_prev)

        q = self.w @ self._psi_c_of(i1)
        x = q / self.temp
        # For very negative x, e ** (-x) overflows; the sigmoid is ~0 there.
        recall = x >= -50 and 1 / (1 + np.e ** (-x)) > random.random()
        recall = recall or force
        self._current = (i1, r)
        self._prev = (i1, r) if recall else None
        return recall

    def p_continue(self, features):
        """(value of continuing, probability policy() would continue) from a
        state with these features, without learning or randomness, so a run
        can be inspected without being changed."""
        idx = [i for i in self._idx(features) if i < len(self.w)]
        q = float(self.w @ self._psi_c_of(idx))
        x = q / self.temp
        return q, (0.0 if x < -50 else float(1 / (1 + np.exp(-x))))

    def end_retrieval(self):
        """The state the retrieval ended on is terminal: psi learns that
        nothing follows it, and its reward is learned unless it is the cue.
        Clears pending state so nothing is learned across retrievals."""
        cur = self._current
        self._prev = None
        self._current = None
        if cur is None:
            return
        i1, r = cur
        self.psi[i1] += self._rate(self.alpha_psi, i1) * (self._phi(i1) - self._psi_of(i1))
        if r is not None:
            self._learn_w(i1, r)

    def decay(self):
        """Value decay: shrink every reward weight toward 0."""
        self.w *= (1 - self.decay_rate)


class Simulator:
    """Runs retrievals and logs one entry per retrieval in each of LOGS:
    record (memories visited), reward_totals, trauma_encounters, cue_groups,
    outcomes ("specific" or "general") and stop_causes ("agent_stop": the
    agent chose to stop; "dead_end": no neighbour cleared the activation
    threshold; "max_steps": the step cap)."""

    LOGS = ("record", "reward_totals", "trauma_encounters", "cue_groups", "outcomes", "stop_causes")

    def __init__(self, agent, network):
        self.agent = agent
        self.network = network
        self.warmup = None  # warm_up() moves its retrievals' logs here
        self.n_done = 0     # retrievals so far, warm-up included
        self._reset_logs()

    def _reset_logs(self):
        for name in self.LOGS:
            setattr(self, name, [])

    def warm_up(self, n, max_steps, **run_kwargs):
        """Healthy retrieval history before trauma onset: n retrievals on a
        network without a trauma memory. A fresh agent, whose values start at
        0, searches about half the time at first and learns what memories are
        worth. Its logs are moved to self.warmup, so the logs hold only
        post-onset retrievals. Add the trauma (network.add_memories(20,
        trauma=-50)) after this and before the measured run."""
        self.run(n, max_steps, **run_kwargs)
        self.warmup = {name: getattr(self, name) for name in self.LOGS}
        self._reset_logs()

    def retrieve(self, max_steps, cue=None, start=None):
        """One cued retrieval; returns its log entries. start: a memory of
        the cued group that comes to mind whatever the agent would do - the
        agent leaves the cue and lands on it, then learns and decides as
        usual (used for the trauma's first recall)."""
        net = self.network
        net.initialize_state(cue)
        net.current_graph = net.graph.copy()
        visited, total_reward, encountered = [], 0, False
        while True:
            state = net.state
            if state is None:
                r = None  # at the cue: no memory, no reward to learn
            else:
                visited.append(state)
                encountered = encountered or state in net.trauma_nodes
                r = net.rewards[state]
                total_reward += r
            forced = state is None and start is not None
            if not self.agent.policy(r, force=forced):
                cause = "agent_stop"
                break
            if len(visited) >= max_steps:
                cause = "max_steps"
                break
            if forced:
                s = start
                net.graph[s] = net.graph[s] + [1]  # the memory reached gets a new trace
            else:
                s = net.spreading_activation()
            if s is False:
                cause = "dead_end"
                break
            net.state = s
        self.agent.end_retrieval()
        return {"record": visited, "reward_totals": total_reward, "trauma_encounters": encountered,
                "cue_groups": net.cue_group, "outcomes": "general" if net.state is None else "specific",
                "stop_causes": cause}

    def run(self, n, max_steps, time=10, delta=None, cue=None, start=None, every=1):
        """n retrievals. After each, traces age by time, the agent's values
        decay, and (if delta) a new group of delta memories is added after
        every `every`-th retrieval (counted from the start of the warm-up). cue:
        None draws a random group for every retrieval; an int cues that
        group every time. start: as in retrieve."""
        for _ in range(n):
            trial = self.retrieve(max_steps, cue=cue, start=start)
            for name in self.LOGS:
                getattr(self, name).append(trial[name])
            self.network.decay(time)
            self.agent.decay()
            self.n_done += 1
            if delta is not None and self.n_done % every == 0:
                self.network.add_memories(delta)
