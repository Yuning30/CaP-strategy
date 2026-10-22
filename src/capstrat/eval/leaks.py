"""Leak report: where a best-responding opponent wins against a program.

For each seat p (the program plays both), the opponent is fixed to a best
response against our policy. Against that fixed exploiter we compute, for
every information state I where we act, counterfactual action values

    v(I, a) = sum over histories h in I of  pi_chance,opp(h) * u_p(h, a)

and regret(I) = max_a v(I, a) - sum_a sigma(a|I) v(I, a). Programs see an
observation, not the OpenSpiel infostate (Leduc hides suits, for example), so
infostates with equal observations get one output from the program; leaks are
reported per observation ("situation"), weighted by our own reach:

    value_lost(S) = max_a V(S, a) - sum_a sigma(a|S) V(S, a),
    V(S, a) = sum over I in S of  pi_p(I) * v(I, a).

value_lost is in payoff units per hand played in that seat: what we would gain
per hand against this fixed exploiter by playing the best action at S.

It is a poor ranking on its own: the exploiter re-adapts as soon as we move,
and a tuned program sits where many such "leaks" vanish after a tiny change.
So leaks are ranked by fix_gain, the drop in the exploiter's per-hand win in
that seat when we change ONLY situation S (moving part- or all-way toward
one of its best actions) and the exploiter re-best-responds. By convexity
fix_gain <= value_lost, so candidates are searched in value_lost order and the
search stops once no remaining candidate can enter the top k.

Everything theta-independent (the flattened game tree, slot layout, situation
groups) is built once per game. Best responses are solved by a vectorized
pass over the tree (< 2 ms per seat on every game), which is what makes the
per-situation search affordable; OpenSpiel's best-response value is used
once per call as a cross-check.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from capstrat.eval.exploitability import _fresh_obs, _table, _to_distribution, freeze_obs
from capstrat.games.base import GameAdapter
from capstrat.program.contract import Program

# Observation fields tried (in order) when feedback_fields cannot tell two
# situations apart; "history" settles it in Leduc.
_DISAMBIGUATE = ("history", "position")
_EPS = 1e-12
# Exploiter infostates we never reach are solved against our policy with this
# much uniform trembling (see _Tree.seat_pass).
_TREMBLE = 1e-6
# The local-fix search: step sizes toward a target action, and how many of the
# best actions (by value against the fixed exploiter) are tried as targets.
_FIX_STEPS = (0.25, 0.5, 1.0)
_FIX_TARGETS = 3
#: Most situations the fix search evaluates per report (bounds the cost when
#: many situations have similar value_lost).
MAX_FIX_CANDIDATES = 64


@dataclass
class Leak:
    seat: int  # 0 or 1: which player we are in this situation
    situation: str  # compact obs (feedback fields + legal_actions), for the LLM
    obs: dict[str, Any]  # the full observation the program receives
    policy: dict[str, float]  # our current distribution over legal actions
    best_action: str  # the action that does best against the fixed exploiter
    action_values: dict[str, float]  # our payoff per action vs the exploiter, given we reach here
    value_lost: float  # per hand in this seat, vs the fixed exploiter (see module docstring)
    reach: float  # probability the situation occurs, in hands we play in this seat, vs the exploiter
    cf_regret: float  # max over member infostates of the (unweighted) counterfactual regret
    fix_gain: float | None = None  # per hand in this seat, exploiter re-adapting; None if not searched
    fix_policy: dict[str, float] | None = None  # the distribution that achieved fix_gain
    infostates: tuple[str, ...] = field(repr=False, default=())  # OpenSpiel keys in the situation

    @property
    def score(self) -> float:
        return self.fix_gain if self.fix_gain is not None else -1.0


@dataclass
class LeakReport:
    game: str
    exploitability: float  # raw, payoff units; equals evaluate().exploitability
    normalized: float
    uniform_exploitability: float
    br_values: tuple[float, float]  # what the exploiter wins per hand when we sit in seat 0 / seat 1
    leaks: list[Leak]  # ranked: by fix_gain where searched, then by value_lost
    n_situations: int  # our decision situations (both seats)
    n_repaired: int  # infostates whose output evaluate() would repair
    check_error: float  # |our best-response value - OpenSpiel's|, max over seats
    n_fix_evals: int = 0  # best-response solves spent on the fix search
    elapsed_ms: float = 0.0

    def top(self, k: int) -> list[Leak]:
        return self.leaks[:k]

    def to_text(self, k: int = 8, min_value: float = 1e-6) -> str:
        """Compact rendering for the LLM: totals, then the top-k leaks."""
        lines = [
            f"Exploitability: {self.exploitability:.4f} per hand, averaged over the two seats "
            f"(normalized: {self.normalized:.4f} of the uniform-random policy's {self.uniform_exploitability:.4f}).",
            f"A best-responding opponent wins {self.br_values[0]:.4f} per hand when your program is player 0 "
            f"and {self.br_values[1]:.4f} per hand when it is player 1.",
        ]
        shown = [lk for lk in self.leaks[:k] if lk.value_lost > min_value]
        if not shown:
            lines.append("No decision loses value against the best-responding opponent.")
            return "\n".join(lines)
        lines += [
            "",
            f"The {len(shown)} decisions where changing your play would cut the opponent's winnings the most. "
            "'reached': how often the situation occurs in hands where you are that player; 'you play': your current "
            "probabilities; 'value if': your average payoff from there for each action against the opponent's best "
            "response to your current program; 'lost': payoff per hand (as that player) you give up by not playing "
            "the best of those actions; 'fix': changing ONLY this decision to the given probabilities gains that "
            "much per hand even after the opponent re-adapts. These are symptoms: the fix usually belongs in the "
            "program's structure (what a decision depends on), not in a special case for one situation.",
        ]
        for i, lk in enumerate(shown, 1):
            dist = ", ".join(f"{a}: {p:.2f}" for a, p in lk.policy.items())
            vals = ", ".join(f"{a}: {v:+.3f}" for a, v in lk.action_values.items())
            line = (
                f"{i}. player {lk.seat}, {lk.situation}; reached {100 * lk.reach:.2f}%; you play {{{dist}}}; "
                f"value if {{{vals}}}; best: {lk.best_action!r}; lost {lk.value_lost:.4f}"
            )
            if lk.fix_gain is not None and lk.fix_gain > min_value and lk.fix_policy is not None:
                fix = ", ".join(f"{a}: {p:.2f}" for a, p in lk.fix_policy.items())
                line += f"; fix {{{fix}}} gains {lk.fix_gain:.4f}"
            lines.append(line)
        return "\n".join(lines)

    def summary(self, k: int = 8) -> dict:
        """JSON-friendly record of the top k (per-leak obs omitted; the situation text identifies it)."""
        return {
            "exploitability": self.exploitability,
            "normalized": self.normalized,
            "br_values": list(self.br_values),
            "check_error": self.check_error,
            "n_fix_evals": self.n_fix_evals,
            "elapsed_ms": self.elapsed_ms,
            "leaks": [
                {
                    "seat": lk.seat,
                    "situation": lk.situation,
                    "policy": lk.policy,
                    "best_action": lk.best_action,
                    "value_lost": lk.value_lost,
                    "fix_gain": lk.fix_gain,
                    "fix_policy": lk.fix_policy,
                    "reach": lk.reach,
                }
                for lk in self.leaks[:k]
            ],
        }


class _Tree:
    """Flattened game tree plus slot and situation layout for one game, built once.

    Nodes are in BFS order, so every node's parent precedes it and each depth
    is a contiguous range. A slot is one (infostate, legal action) pair; a
    situation is one distinct observation (a set of infostates of one player).
    """

    def __init__(self, adapter: GameAdapter):
        table = _table(adapter)
        self.table = table
        infos = table.infostates
        self.key_index = index = {info.key: i for i, info in enumerate(infos)}
        self.info_player = np.zeros(len(infos), dtype=np.int64)

        # Slots: infostate i owns slots offset[i] .. offset[i] + len(legal_ids) - 1.
        sizes = [len(info.legal_ids) for info in infos]
        self.offset = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
        self.n_slots = int(sum(sizes))
        self.slot_info = np.repeat(np.arange(len(infos)), sizes)

        parent, depth, edge_slot, chance_p, kind, info_of, util0 = [], [], [], [], [], [], []
        frontier = [(table.game.new_initial_state(), -1, -1, 1.0, 0)]
        while frontier:
            nxt = []
            for state, par, slot, cp, d in frontier:
                me = len(parent)
                parent.append(par)
                depth.append(d)
                edge_slot.append(slot)
                chance_p.append(cp)
                if state.is_terminal():
                    kind.append(2)
                    info_of.append(-1)
                    util0.append(state.returns()[0])
                elif state.is_chance_node():
                    kind.append(0)
                    info_of.append(-1)
                    util0.append(0.0)
                    nxt += [(state.child(a), me, -1, p, d + 1) for a, p in state.chance_outcomes()]
                else:
                    i = index[state.information_state_string()]
                    self.info_player[i] = state.current_player()
                    kind.append(1)
                    info_of.append(i)
                    util0.append(0.0)
                    pos = {a: j for j, a in enumerate(infos[i].legal_ids)}
                    nxt += [(state.child(a), me, int(self.offset[i]) + pos[a], 1.0, d + 1) for a in state.legal_actions()]
            frontier = nxt

        self.parent = np.array(parent, dtype=np.int64)
        self.edge_slot = np.array(edge_slot, dtype=np.int64)  # -1 for chance edges and the root
        self.chance_p = np.array(chance_p, dtype=float)
        self.kind = np.array(kind, dtype=np.int8)
        self.info_of = np.array(info_of, dtype=np.int64)
        self.util0 = np.array(util0, dtype=float)
        depth_arr = np.array(depth, dtype=np.int64)
        self.levels = [np.flatnonzero(depth_arr == d) for d in range(1, int(depth_arr.max()) + 1)]
        self.n_nodes = len(parent)
        # Player who chose the edge into each node (-1 for chance edges / root).
        par = np.maximum(self.parent, 0)
        self.edge_player = np.where(self.edge_slot >= 0, self.info_player[np.maximum(self.info_of[par], 0)], -1)
        self.edge_player[0] = -1
        self.decision_nodes = np.flatnonzero(self.kind == 1)
        self.slot_uniform = 1.0 / np.repeat(np.array(sizes, dtype=float), sizes)

        # Best responses are solved level by level, which needs every history
        # of an infostate at one depth (true for all our games: the betting /
        # bidding / card-play sequence is public or of fixed length).
        info_depth = np.full(len(infos), -1)
        dn = self.decision_nodes
        info_depth[self.info_of[dn]] = depth_arr[dn]
        if np.any(info_depth[self.info_of[dn]] != depth_arr[dn]):
            raise ValueError(f"{adapter.name}: an infostate spans several tree depths; leak reports need one depth")
        # Per parent depth d: the edges into depth d+1 chosen by each player,
        # and each player's infostates at depth d.
        self.edges_by = [[np.flatnonzero(self.edge_player[lvl] == q) for q in (0, 1)] for lvl in self.levels]
        self.infos_at = [
            [np.flatnonzero((info_depth == d) & (self.info_player == q)) for q in (0, 1)] for d in range(len(self.levels))
        ]
        max_a = max(sizes)
        self.pad = np.full((len(infos), max_a), -1, dtype=np.int64)
        for i, n in enumerate(sizes):
            self.pad[i, :n] = np.arange(self.offset[i], self.offset[i] + n)

        # Situations: infostates grouped by frozen observation, per player.
        groups: dict[tuple, int] = {}
        self.info_group = np.zeros(len(infos), dtype=np.int64)
        self.group_obs: list[dict[str, Any]] = []
        self.group_members: list[list[int]] = []
        for i, info in enumerate(infos):
            key = (int(self.info_player[i]), freeze_obs(info.obs))
            g = groups.setdefault(key, len(groups))
            if g == len(self.group_obs):
                self.group_obs.append(info.obs)
                self.group_members.append([])
            self.group_members[g].append(i)
            self.info_group[i] = g
        self.group_player = np.array([int(self.info_player[m[0]]) for m in self.group_members], dtype=np.int64)
        # Group slots: one per (situation, legal action name), aligned by name.
        self.group_actions = [list(o["legal_actions"]) for o in self.group_obs]
        gsizes = [len(a) for a in self.group_actions]
        self.g_offset = np.concatenate([[0], np.cumsum(gsizes)[:-1]]).astype(np.int64)
        self.n_gslots = int(sum(gsizes))
        self.slot_gslot = np.zeros(self.n_slots, dtype=np.int64)
        for i, info in enumerate(infos):
            g = self.info_group[i]
            pos = {n: j for j, n in enumerate(self.group_actions[g])}
            id_to_name = {a: n for n, a in info.name_to_id.items()}
            for j, a in enumerate(info.legal_ids):
                self.slot_gslot[self.offset[i] + j] = self.g_offset[g] + pos[id_to_name[a]]
        self.situation_fields = _situation_fields(adapter, self.group_obs)

    def reach(self, w: np.ndarray) -> np.ndarray:
        r = np.ones(self.n_nodes)
        for lvl in self.levels:
            r[lvl] = r[self.parent[lvl]] * w[lvl]
        return r

    def seat_pass(self, sigma: np.ndarray, p: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Solve the exploiter of seat p and evaluate seat p against it.

        Returns (v, r_ours, r_rest, br): player p's expected payoff at every
        node, our reach, the reach through chance and the exploiter, and the
        exploiter's pure strategy as a 0/1 mask over slots.

        At exploiter infostates we never reach, any action is a best response,
        but the choice decides how good our unplayed actions look. There the
        exploiter best-responds to a slightly trembling version of our policy
        (each action with probability >= ~1e-6), i.e. it plays well even after
        our "impossible" moves, so a leak never comes from a careless exploiter.
        """
        q = 1 - p
        if not hasattr(self, "_chance_reach"):  # sigma-independent parts, computed once
            self._slot_idx = np.maximum(self.edge_slot, 0)
            self._chance_reach = self.reach(np.where(self.edge_slot < 0, self.chance_p, 1.0))
            self._mine = [self.edge_player == pl for pl in (0, 1)]
        s, mine, r_c = self._slot_idx, self._mine[p], self._chance_reach
        ours_w = np.where(mine, sigma[s], 1.0)
        tremble = (1 - _TREMBLE) * sigma + _TREMBLE * self.slot_uniform
        ours_t = np.where(mine, tremble[s], 1.0)
        ours_w[0] = ours_t[0] = 1.0
        r_ours = self.reach(ours_w)
        w_opp = r_ours * r_c  # counterfactual weight of exploiter nodes: us and chance
        w_opp_t = self.reach(ours_t) * r_c
        chance_w = np.where(self.edge_slot < 0, self.chance_p, 1.0)
        chance_w[0] = 1.0

        br = np.zeros(self.n_slots)
        edge_w = ours_w * chance_w  # exploiter edges filled in level by level
        v = self.util0 * (1.0 if p == 0 else -1.0)
        neg = -v  # the exploiter maximizes its own payoff, i.e. minimizes ours
        for d in range(len(self.levels) - 1, -1, -1):
            lvl = self.levels[d]
            e = lvl[self.edges_by[d][q]]
            if len(e):
                par = self.parent[e]
                slots = self.edge_slot[e]
                qv = np.bincount(slots, weights=w_opp[par] * neg[e], minlength=self.n_slots)
                qt = np.bincount(slots, weights=w_opp_t[par] * neg[e], minlength=self.n_slots)
                infos = self.infos_at[d][q]
                reached = np.bincount(self.info_of[par], weights=w_opp[par], minlength=len(self.pad))[infos] > 0
                rows = self.pad[infos]
                vals = np.where(reached[:, None], qv[rows], qt[rows])
                vals = np.where(rows >= 0, vals, -np.inf)
                br[rows[np.arange(len(infos)), np.argmax(vals, axis=1)]] = 1.0
                edge_w[e] = br[slots]
            v = v + np.bincount(self.parent[lvl], weights=edge_w[lvl] * v[lvl], minlength=self.n_nodes)
            neg = -v
        r_rest = self.reach(np.where(mine, 1.0, edge_w))
        return v, r_ours, r_rest, br


def _situation_fields(adapter: GameAdapter, group_obs: list[dict[str, Any]]) -> tuple[str, ...]:
    """feedback_fields, extended until every situation of a player renders differently."""
    keys = list(group_obs[0]) if group_obs else []
    base = adapter.feedback_fields if adapter.feedback_fields is not None else tuple(k for k in keys if k != "legal_actions")
    fields = list(base)
    extra = [k for k in (*_DISAMBIGUATE, *keys) if k not in fields and k != "legal_actions"]
    while True:
        seen = {(o.get("position"), _render(o, fields)) for o in group_obs}
        if len(seen) == len({(o.get("position"), freeze_obs(o)) for o in group_obs}) or not extra:
            return tuple(f for f in fields if f in keys)
        fields.append(extra.pop(0))


def _render(obs: Mapping[str, Any], fields) -> str:
    parts = [f"{k}: {obs[k]!r}" for k in fields if k in obs]
    parts.append(f"legal_actions: {list(obs['legal_actions'])!r}")
    return "{" + ", ".join(parts) + "}"


_TREES: dict[tuple[type, str], _Tree] = {}


def _tree(adapter: GameAdapter) -> _Tree:
    key = (type(adapter), adapter.openspiel_name)
    if key not in _TREES:
        _TREES[key] = _Tree(adapter)
    return _TREES[key]


def policy_slots(adapter: GameAdapter, program: Program, theta: Mapping[str, float]) -> tuple[np.ndarray, int]:
    """The program's (repaired) probabilities per slot, as evaluate() uses them, and n_repaired.

    Raises ValueError if the policy raises: a leak report needs a complete policy.
    """
    tree = _tree(adapter)
    sigma = np.zeros(tree.n_slots)
    n_repaired = 0
    for i, info in enumerate(tree.table.infostates):
        try:
            out = program.policy(_fresh_obs(info.obs), dict(theta))
        except (Exception, SystemExit) as e:
            raise ValueError(f"policy raised {type(e).__name__}: {e} (obs={info.obs})") from None
        try:
            dist, repaired = _to_distribution(out, info)
        except Exception:
            dist, repaired = [1.0 / len(info.legal_ids)] * len(info.legal_ids), True
        n_repaired += repaired
        sigma[tree.offset[i] : tree.offset[i] + len(dist)] = dist
    return sigma, n_repaired


def slots_to_table(adapter: GameAdapter, sigma: np.ndarray) -> dict[str, list[tuple[int, float]]]:
    """Slot probabilities as the {infostate key: [(action id, prob)]} table OpenSpiel takes."""
    tree = _tree(adapter)
    return {
        info.key: list(zip(info.legal_ids, sigma[tree.offset[i] : tree.offset[i] + len(info.legal_ids)].tolist()))
        for i, info in enumerate(tree.table.infostates)
    }


def slots_exploitability(adapter: GameAdapter, sigma: np.ndarray) -> float:
    """Exact exploitability of a slot-probability policy (same quantity as evaluate())."""
    return _tree(adapter).table.exploitability(slots_to_table(adapter, sigma))


def situation_slots(adapter: GameAdapter, leak: Leak) -> np.ndarray:
    """Slot indices belonging to a leak's situation (every member infostate's actions)."""
    tree = _tree(adapter)
    out = []
    for key in leak.infostates:
        i = tree.key_index[key]
        out.extend(range(int(tree.offset[i]), int(tree.offset[i]) + len(tree.table.infostates[i].legal_ids)))
    return np.array(out, dtype=np.int64)


def leak_report(
    adapter: GameAdapter,
    program: Program,
    theta: Mapping[str, float],
    k: int | None = 8,
    max_candidates: int = MAX_FIX_CANDIDATES,
) -> LeakReport:
    """Leak report of `program` at `theta`; `leaks` holds the top k (every situation if k is None).

    Raises ValueError if the policy raises somewhere.
    """
    start = time.perf_counter()
    sigma, n_repaired = policy_slots(adapter, program, theta)
    rep = leak_report_from_slots(adapter, sigma, k, max_candidates)
    rep.n_repaired = n_repaired
    rep.elapsed_ms = 1000 * (time.perf_counter() - start)
    return rep


def leak_report_from_slots(
    adapter: GameAdapter, sigma: np.ndarray, k: int | None = 8, max_candidates: int = MAX_FIX_CANDIDATES
) -> LeakReport:
    """Leak report of a policy given as slot probabilities (see policy_slots)."""
    tree = _tree(adapter)
    table = tree.table
    infos = table.infostates

    # OpenSpiel's best-response values: the cross-check for our tree pass.
    probs = slots_to_table(adapter, sigma)
    with table._lock:
        br_values = []
        for q in (1, 0):  # the exploiter of seat 0 is player 1, and vice versa
            table._brs[q].set_policy(probs)
            br_values.append(table._brs[q].value(table._root))

    gvalue = np.zeros(tree.n_gslots)  # V(S, a): reach-weighted counterfactual action values
    g_reach = np.zeros(len(tree.group_obs))
    cf_regret_info = np.zeros(len(infos))
    seat_br = [0.0, 0.0]  # exploiter's value per seat, from our own pass
    for p in (0, 1):
        v, r_ours, r_rest, _ = tree.seat_pass(sigma, p)
        seat_br[p] = -v[0]
        # Edges out of our decision nodes: counterfactual action values per slot.
        e = np.flatnonzero(tree.edge_player == p)
        par = tree.parent[e]
        cf = np.bincount(tree.edge_slot[e], weights=r_rest[par] * v[e], minlength=tree.n_slots)
        weighted = np.bincount(tree.edge_slot[e], weights=r_ours[par] * r_rest[par] * v[e], minlength=tree.n_slots)
        gvalue += np.bincount(tree.slot_gslot, weights=weighted, minlength=tree.n_gslots)
        # Counterfactual regret per infostate (not weighted by our reach).
        exp_cf = np.bincount(tree.slot_info, weights=sigma * cf, minlength=len(infos))
        max_cf = np.full(len(infos), -np.inf)
        np.maximum.at(max_cf, tree.slot_info, cf)
        owned = tree.info_player == p
        cf_regret_info[owned] = (max_cf - exp_cf)[owned]
        # How often each situation occurs against the exploiter (our nodes only).
        dn = tree.decision_nodes[tree.info_player[tree.info_of[tree.decision_nodes]] == p]
        g_reach += np.bincount(tree.info_group[tree.info_of[dn]], weights=r_ours[dn] * r_rest[dn], minlength=len(g_reach))
    check_error = max(abs(seat_br[p] - br_values[p]) for p in (0, 1))

    leaks: list[Leak] = []
    gvals: list[np.ndarray] = []
    for g, obs in enumerate(tree.group_obs):
        members = tree.group_members[g]
        names = tree.group_actions[g]
        lo = int(tree.g_offset[g])
        vals = gvalue[lo : lo + len(names)]
        pol = _group_policy(tree, sigma, g)
        expected = float(sum(pol[n] * vals[j] for j, n in enumerate(names)))
        best = int(np.argmax(vals))
        reach = float(g_reach[g])
        leaks.append(
            Leak(
                seat=int(tree.group_player[g]),
                situation=_render(obs, tree.situation_fields),
                obs=dict(obs),
                policy=pol,
                best_action=names[best],
                action_values={n: float(vals[j] / reach) if reach > _EPS else 0.0 for j, n in enumerate(names)},
                value_lost=max(0.0, float(vals[best]) - expected),
                reach=reach,
                cf_regret=float(max(cf_regret_info[m] for m in members)),
                infostates=tuple(infos[m].key for m in members),
            )
        )
        gvals.append(vals)

    n_evals = _search_fixes(tree, sigma, seat_br, leaks, gvals, k or 8, max_candidates)
    # Rounded so float noise does not decide ties between equal gains.
    leaks.sort(key=lambda lk: (-round(lk.score, 9), -round(lk.value_lost, 9), -lk.reach, lk.situation))
    expl = sum(br_values) / 2
    return LeakReport(
        game=adapter.name,
        exploitability=expl,
        normalized=expl / table.uniform_exploitability,
        uniform_exploitability=table.uniform_exploitability,
        br_values=(br_values[0], br_values[1]),
        leaks=leaks if k is None else leaks[:k],
        n_situations=len(leaks),
        n_repaired=0,
        check_error=check_error,
        n_fix_evals=n_evals,
    )


def _group_policy(tree: _Tree, sigma: np.ndarray, g: int) -> dict[str, float]:
    """Our distribution in situation g, in the situation's action-name order."""
    i = tree.group_members[g][0]  # members share one obs, hence one program output
    info = tree.table.infostates[i]
    lo = int(tree.offset[i])
    id_to_name = {a: n for n, a in info.name_to_id.items()}
    pol = {id_to_name[a]: float(sigma[lo + j]) for j, a in enumerate(info.legal_ids)}
    return {n: pol[n] for n in tree.group_actions[g]}


def _search_fixes(
    tree: _Tree,
    sigma: np.ndarray,
    seat_br: list[float],
    leaks: list[Leak],
    gvals: list[np.ndarray],
    k: int,
    max_candidates: int,
) -> int:
    """Fill fix_gain / fix_policy for the situations that can reach the top k; return BR solves used.

    fix_gain <= value_lost (convexity of the best-response value in our
    policy at S), so candidates are visited in value_lost order and the search
    stops once the next value_lost cannot beat the k-th best gain found.
    """
    order = sorted(range(len(leaks)), key=lambda g: -leaks[g].value_lost)
    found: list[float] = []
    n_evals = 0
    for n_seen, g in enumerate(order):
        lk = leaks[g]
        kth = sorted(found, reverse=True)[k - 1] if len(found) >= k else 0.0
        if lk.value_lost <= _EPS or n_seen >= max_candidates or (len(found) >= k and lk.value_lost <= kth):
            break
        names = tree.group_actions[g]
        slots = np.concatenate([tree.pad[m][tree.pad[m] >= 0] for m in tree.group_members[g]])
        current = np.array([lk.policy[n] for n in names])
        targets = np.argsort(-gvals[g])[:_FIX_TARGETS]
        best_gain, best_dist = 0.0, None
        for a in targets:
            for t in _FIX_STEPS:
                dist = (1 - t) * current
                dist[a] += t
                trial = sigma.copy()
                trial[slots] = _spread(tree, g, dist)
                n_evals += 1
                gain = seat_br[lk.seat] + tree.seat_pass(trial, lk.seat)[0][0]
                if gain > best_gain + _EPS:
                    best_gain, best_dist = gain, dist
        lk.fix_gain = best_gain
        lk.fix_policy = None if best_dist is None else {n: float(best_dist[j]) for j, n in enumerate(names)}
        found.append(best_gain)
    return n_evals


def _spread(tree: _Tree, g: int, dist: np.ndarray) -> np.ndarray:
    """A situation-level distribution (name order) as slot values for every member infostate."""
    names = tree.group_actions[g]
    out = []
    for m in tree.group_members[g]:
        info = tree.table.infostates[m]
        id_to_name = {a: n for n, a in info.name_to_id.items()}
        out.extend(dist[names.index(id_to_name[a])] for a in info.legal_ids)
    return np.array(out)
