from functools import cache
from math import inf

import pytest

from valtr.reachability import DAGConst, DAGMaxN, DAGMinN, DAGReach, DAGReachAvoid, DAGVar, LoweringError
from valtr.valtr import to_dag


PAIRS = "F (F a && F b) || F (F c && F d)"
CHOICES = "F (F a || F b) && F (F c || F d)"


def game_value(dag, root, paths, initial=None):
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
    moves[0] = [[idle], starts]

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
