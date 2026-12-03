"""One-player commitment masks for overlapping reach groups and nested game payoffs."""

from collections import defaultdict
from functools import cache
from itertools import groupby

from valtr.ir import BinaryIROpKind, ConstBool, IRId, Nary, NaryKind, TemporalBinary, Var
from valtr.ir_builder import IRBuilder
from valtr.reachability import (
    DAGConst, DAGId, DAGMaxN, DAGMinN, DAGNegate, DAGReach, DAGReachAvoid, DAGVar, DagBuilder,
)


def reach_groups(ir: IRBuilder, root: IRId) -> list[frozenset[str]] | None:
    """Recognize an OR of ANDs of F atoms, including redundant outer F wrappers."""
    def is_reach(node):
        return (isinstance(node, TemporalBinary) and node.kind == BinaryIROpKind.UNTIL
                and node.interval is None and isinstance(ir.nodes[node.left], ConstBool)
                and ir.nodes[node.left].value)

    def operands(rid, kind):
        node = ir.nodes[rid]
        while is_reach(node) and not isinstance(ir.nodes[node.right], Var):
            rid = node.right
            node = ir.nodes[rid]
        if isinstance(node, Nary) and node.kind == kind:
            for arg in node.args:
                yield from operands(arg, kind)
        else:
            yield rid

    groups = set()
    for branch in operands(root, NaryKind.OR):
        names = set()
        for term_id in operands(branch, NaryKind.AND):
            term = ir.nodes[term_id]
            if not is_reach(term) or not isinstance(ir.nodes[term.right], Var):
                return None
            names.add(ir.nodes[term.right].name)
        groups.add(frozenset(names))
    return [g for g in groups if not any(h < g for h in groups)]


class CommitmentDag(DagBuilder):
    """Compact subgraph with an embedding back into the processed game DAG."""

    def __init__(self):
        super().__init__()
        self.game_node_ids: list[DAGId] = []

    def retained_max(self, source, args):
        # Distinct game vertices can become structurally identical after pruning.
        # Preserve their separate IDs, including singleton maxima.
        return self._get(("GameMax", source), DAGMaxN(tuple(sorted(args))))


def group_mask(game, root, groups):
    kept = defaultdict(set)

    def target_name(target):
        term = game.nodes[target]
        if isinstance(term, DAGMinN):
            # Here each nonterminal term is min(atomic reward, Reach(continuation)).
            term, = (game.nodes[i] for i in term.args if isinstance(game.nodes[i], DAGVar))
        assert isinstance(term, DAGVar)
        return term.name

    @cache
    def mark(i, group):
        node = game.nodes[i]
        if isinstance(node, DAGMaxN):
            for child in node.args:
                if target_name(child) in group:
                    kept[i].add(child)
                    mark(child, group)
        else:
            for child in node.children():
                mark(child, group)

    for group in groups:
        mark(root, group)
    return kept


def _subsequence(shorter, longer):
    remaining = iter(longer)
    return all(any(required <= offered for offered in remaining) for required in shorter)


def sequence_mask(game, root):
    """Retain witnesses for undominated ordered reward sequences with common q.

    Each letter is a conjunction of state reward IDs. Dropping letters or
    conjuncts can only improve the payoff on a trajectory (same q throughout).
    """
    nodes = game.nodes
    temporal = (DAGReach, DAGReachAvoid)
    # A max shared with a state reward or constraint must keep its full meaning.
    protected = set()
    for node in nodes:
        if isinstance(node, DAGReachAvoid):
            protected.add(node.avoid)
        elif not isinstance(node, temporal):
            protected.update(node.children())

    @cache
    def witnesses(i):
        target = nodes[i].reach
        maximum = isinstance(nodes[target], DAGMaxN)
        paths = {}
        alternatives = nodes[target].args if maximum else (target,)
        for j in alternatives:
            terms = nodes[j].args if isinstance(nodes[j], DAGMinN) else (j,)
            tails = [t for t in terms if isinstance(nodes[t], temporal)]
            assert len(tails) <= 1
            reward = frozenset(t for t in terms if not isinstance(nodes[t], temporal))
            edge = ((target, j),) if maximum else ()
            suffixes = witnesses(tails[0]) if tails else {(): ()}
            for suffix, edges in suffixes.items():
                word = (reward, *suffix)
                paths.setdefault(word, edge + edges)

        # Sort weaker, shorter sequences first. With equal lengths, strict
        # componentwise containment implies a smaller total conjunct count.
        minimal = {}
        def rank(word):
            return len(word), sum(map(len, word))

        for _, batch in groupby(sorted(paths, key=rank), key=rank):
            # Distinct sequences of the same rank cannot dominate one another.
            additions = {word: paths[word] for word in batch
                         if not any(_subsequence(other, word) for other in minimal)}
            minimal.update(additions)
        return minimal

    kept = defaultdict(set)
    for edges in witnesses(root).values():
        for parent, child in edges:
            if parent not in protected:
                kept[parent].add(child)
    return kept


def commit_subgraph(game: DagBuilder, root: DAGId, groups):
    kept = group_mask(game, root, groups) if groups is not None else sequence_mask(game, root)
    result = CommitmentDag()

    @cache
    def visit(i):
        node = game.nodes[i]
        if isinstance(node, DAGMaxN):
            children = [visit(j) for j in node.args if i not in kept or j in kept[i]]
            new = result.retained_max(i, children)
        elif isinstance(node, DAGMinN):
            new = result.min_n([visit(j) for j in node.args])
        elif isinstance(node, DAGReach):
            new = result.reach(visit(node.reach))
        elif isinstance(node, DAGReachAvoid):
            new = result.reachavoid(visit(node.reach), visit(node.avoid))
        elif isinstance(node, DAGVar):
            new = result.var(node.name)
        elif isinstance(node, DAGNegate):
            new = result.negate(visit(node.arg))
        elif isinstance(node, DAGConst):
            new = result.const(node.value)
        else:
            raise AssertionError(f"Unexpected game node: {node}")
        assert new == len(result.game_node_ids)
        result.game_node_ids.append(i)
        return new

    return result, visit(root)
