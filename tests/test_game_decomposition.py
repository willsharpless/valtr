from functools import cache
from math import inf

import pytest

from valtr.reachability import DAGConst, DAGMaxN, DAGMinN, DAGReach, DAGReachAvoid, DAGVar, LoweringError
from valtr.valtr import to_dag


PAIRS = "F (F a && F b) || F (F c && F d)"
CHOICES = "F (F a || F b) && F (F c || F d)"


def game_value(dag, root, paths, initial=None, *, controller_selects_path=False):
    """Tiny finite game: choose idle/play, disturbance selects a path, then forced moves."""
    states = [initial or {}]
    moves = [[]]
    idle = 1
    states.append({})
    moves.append([])
    starts = []
    for path in paths:
        starts.append(len(states))
        for position, rewards in enumerate(path):
            states.append(rewards)
            moves.append([[len(states)]] if position + 1 < len(path) else [])
    moves[0] = [[idle]] + ([[s] for s in starts] if controller_selects_path else [starts])

    @cache
    def evaluate(i, state):
        match dag.nodes[i]:
            case DAGConst(value=v):
                return inf if v else -inf
            case DAGVar(name=name):
                return states[state].get(name, -1)
            case DAGMinN(args=args):
                return min(evaluate(a, state) for a in args)
            case DAGMaxN(args=args):
                return max(evaluate(a, state) for a in args)
            case DAGReach(reach=reach) | DAGReachAvoid(reach=reach):
                node = dag.nodes[i]
                q = evaluate(node.avoid, state) if isinstance(node, DAGReachAvoid) else inf
                future = max((min(evaluate(i, s) for s in replies) for replies in moves[state]), default=-inf)
                return min(q, max(evaluate(reach, state), future))
            case _:
                raise AssertionError(dag.nodes[i])

    return evaluate(root, 0)


@pytest.mark.parametrize("spec,paths", [
    (PAIRS, [[{"a": 3}, {"b": 2}], [{"c": 4}, {"d": 3}]]),
    (CHOICES, [[{"a": 3}, {"c": 2}], [{"b": 4}, {"d": 3}]]),
    (PAIRS, [[{"a": 3}, {"b": 2}], [{"c": 4}, {"a": 3}]]),
    (CHOICES, [[{"a": 3}, {"b": 2}], [{"c": 4}, {"d": 3}]]),
])
def test_against_direct_path_payoffs(spec, paths):
    def path_payoff(path):
        a, b, c, d = (max(state.get(name, -1) for state in path) for name in "abcd")
        if spec == PAIRS:
            return max(min(a, b), min(c, d))
        return min(max(a, b), max(c, d))

    expected = max(-1, min(map(path_payoff, paths)))
    for process in (False, True):
        dag, root = to_dag(spec, mode="game", transform_dag=process)
        assert game_value(dag, root, paths) == expected


def test_single_player_disjunction_commits_to_a_pair():
    paths = [[{"a": 3}, {"b": 2}], [{"c": 4}, {"d": 3}]]
    dag, root = to_dag(PAIRS)
    assert isinstance(dag.nodes[root], DAGMaxN)
    assert game_value(dag, root, paths) == -1
    assert game_value(*to_dag(PAIRS, mode="game"), paths) == 2


def test_pop_keeps_downstream_inside_disjunction():
    # After popping a the continuation is V[(q U b) OR (q U c)].
    dag, root = to_dag("(q U (a && (q U b))) || (q U c)", mode="game")
    q = dag.var("q")
    a, b, c = (dag.var(name) for name in "abc")
    residual = dag.reachavoid(dag.max_n([b, c]), q)
    target = dag.max_n([dag.min_n([a, residual]), c])
    assert dag.nodes[root] == DAGReachAvoid(reach=target, avoid=q)


@pytest.mark.parametrize("process", [False, True])
def test_common_constraint_caps_the_entire_prefix(process):
    dag, root = to_dag("(q U a) && (q U b)", mode="game", transform_dag=process)
    paths = [[{"a": 5, "q": 3}, {"q": 1}, {"b": 4, "q": 3}]]
    assert game_value(dag, root, paths, initial={"q": 3}) == 1


def test_pop_keeps_other_stages_intact():
    # The b in the c-stage is still downstream and cannot be collected before c.
    dag, root = to_dag("F b && F (c && F b)", mode="game")
    paths = [[{"b": 4}, {"c": 2}]]
    assert game_value(dag, root, paths) == -1


@pytest.mark.parametrize("spec,reason", [
    ("(q U a) || (s U b)", "same state constraint"),
    ("F_[0,2] a", "common horizon"),
    ("G a", "lattice of F or U"),
    ("F (a || F b)", "lattice of F or U"),
    ("(F a) U b", "leaf boolean"),
])
def test_rejects_out_of_fragment_inputs(spec, reason):
    with pytest.raises(LoweringError, match=reason):
        to_dag(spec, mode="game")

@pytest.mark.parametrize("width", [2, 3])
@pytest.mark.parametrize("either_group", [False, True])
def test_game_first_against_direct_control_optimum(width, either_group):
    from itertools import combinations

    names = "abcdef"[:2 * width]
    groups = [names[:width], names[width:]]
    if either_group:
        terms = ["(" + " && ".join("F " + n for n in group) + ")" for group in groups]
        spec = "F(" + " || ".join(terms) + ")"
    else:
        terms = ["F(" + " || ".join(group) + ")" for group in groups]
        spec = "F(" + " && ".join(terms) + ")"
    game = to_dag(spec, mode="game")
    control = to_dag(spec, mode="game_first")
    staged = to_dag(spec, mode="game_first_staged")
    compiled_modes = [game, control, staged]
    if either_group:
        compiled_modes.append(to_dag(spec, mode="game_subgraph"))
    # The controller chooses a trajectory. Goals can occur in distinct states.
    for k in range(len(names) + 1):
        for subset in combinations(names, k):
            paths = [[{n: i + 1} for i, n in enumerate(subset)] or [{}],
                     [{names[0]: 4}, {names[-1]: 2}]]
            payoffs = []
            for path in paths:
                reward = {n: max(s.get(n, -1) for s in path) for n in names}
                if either_group:
                    payoffs.append(max(min(reward[n] for n in g) for g in groups))
                else:
                    payoffs.append(min(max(reward[n] for n in g) for g in groups))
            for compiled in compiled_modes:
                assert game_value(*compiled, paths, controller_selects_path=True) == max(payoffs)


def test_game_first_keeps_compact_game_graph_for_simple_disjunction():
    spec = "F a || F b"
    dag, root = to_dag(spec, mode="game_first")
    assert isinstance(dag.nodes[root], DAGReach)
    assert isinstance(dag.nodes[dag.nodes[root].reach], DAGMaxN)


def test_game_first_split_is_specific_to_control():
    compiled = to_dag(PAIRS, mode="game_first")
    paths = [[{"a": 3}, {"b": 2}], [{"c": 4}, {"d": 3}]]
    assert isinstance(compiled[0].nodes[compiled[1]], DAGMaxN)
    assert game_value(*compiled, paths, controller_selects_path=True) == 3
    assert game_value(*compiled, paths) == -1
    assert game_value(*to_dag(PAIRS, mode="game"), paths) == 2

def test_staged_split_beats_both_uniform_choices():
    from itertools import combinations
    from valtr.dag_graphviz import _reachable

    spec = "((F a || F b) && F c) || ((F d || F e) && F f)"
    for mode, expected in [("game", (9, 42)), ("game_first", (8, 25)), ("game_first_staged", (6, 23))]:
        dag, root = to_dag(spec, mode=mode)
        reachable = _reachable(dag, root)
        assert (sum(dag.nodes[i].is_temporal() for i in reachable), len(reachable)) == expected
        for k in range(7):
            for subset in combinations("abcdef", k):
                rewards = dict(zip(subset, range(1, k + 1)))
                a, b, c, d, e, f = (rewards.get(n, -1) for n in "abcdef")
                path = [{n: v} for n, v in rewards.items()] or [{}]
                payoff = max(min(max(a, b), c), min(max(d, e), f))
                assert game_value(dag, root, [path], controller_selects_path=True) == payoff

@pytest.mark.parametrize("sizes", [(1,), (2, 2), (3, 3), (1, 2, 3), (2, 2, 2)])
def test_commitment_subgraph_embedding(sizes):
    from string import ascii_lowercase

    names = iter(ascii_lowercase)
    groups = ["(" + " && ".join("F " + next(names) for _ in range(k)) + ")" for k in sizes]
    spec = "F(" + " || ".join(groups) + ")"
    game, root = to_dag(spec, mode="game")
    sub, subroot = to_dag(spec, mode="game_subgraph")
    ids = sub.game_node_ids
    assert len(set(ids)) == len(ids) == len(sub.nodes)
    assert ids[subroot] == root
    for i, node in enumerate(sub.nodes):
        original = game.nodes[ids[i]]
        assert type(original) is type(node)
        children = {ids[j] for j in node.children()}
        if isinstance(node, DAGMaxN):
            assert children and children <= set(original.children())
        else:
            assert children == set(original.children())
        if isinstance(node, DAGVar):
            assert node.name == original.name
    bellman = 1 + sum(2**k - 2 for k in sizes)
    assert sum(n.is_temporal() for n in sub.nodes) == bellman
    if len(sizes) > 1:
        assert len(sub.nodes) == 2 * bellman + sum(k * 2**(k - 1) for k in sizes)


@pytest.mark.parametrize("spec", [
    "(F a && F b) || (F a && F c)", "F(a || b)", "q U a", "F(a && F b)", "F_[1,2] a",
])
def test_commitment_subgraph_rejects_unproved_cases(spec):
    with pytest.raises(LoweringError, match="game_subgraph"):
        to_dag(spec, mode="game_subgraph")
