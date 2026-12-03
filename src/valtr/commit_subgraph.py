"""One-player commitment masks for disjoint groups of elementary reach tasks."""

from functools import cache

from valtr.ir import BinaryIROpKind, ConstBool, IRId, Nary, NaryKind, TemporalBinary, Var
from valtr.ir_builder import IRBuilder
from valtr.reachability import (
    DAGId, DAGMaxN, DAGMinN, DAGReach, DAGVar, DagBuilder, LoweringError,
)


def reach_groups(ir: IRBuilder, root: IRId) -> dict[str, int]:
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

    groups = {}
    for group, branch in enumerate(operands(root, NaryKind.OR)):
        for term_id in operands(branch, NaryKind.AND):
            term = ir.nodes[term_id]
            if not is_reach(term) or not isinstance(ir.nodes[term.right], Var):
                raise LoweringError("game_subgraph requires an OR of disjoint AND groups of atomic F targets")
            name = ir.nodes[term.right].name
            if groups.setdefault(name, group) != group:
                raise LoweringError(f"game_subgraph requires disjoint groups: shared target {name!r}")
    return groups


class CommitmentDag(DagBuilder):
    """Compact subgraph with an embedding back into the processed game DAG."""

    def __init__(self):
        super().__init__()
        self.game_node_ids: list[DAGId] = []

    def retained_max(self, args):
        # Keep the original MAX vertex even when pruning leaves only one edge.
        key = tuple(sorted(args))
        return self._get(("MaxN", key), DAGMaxN(key))


def commit_subgraph(game: DagBuilder, root: DAGId, groups: dict[str, int]):
    result = CommitmentDag()

    def target_group(target):
        term = game.nodes[target]
        if isinstance(term, DAGMinN):
            # Here each nonterminal term is min(atomic reward, Reach(continuation)).
            term, = (game.nodes[i] for i in term.args if isinstance(game.nodes[i], DAGVar))
        assert isinstance(term, DAGVar)
        return groups[term.name]

    @cache
    def visit(i, committed):
        node = game.nodes[i]
        if isinstance(node, DAGMaxN):
            children = []
            for target in node.args:
                group = target_group(target)
                if committed is None or group == committed:
                    children.append(visit(target, group))
            assert children
            new = result.retained_max(children)
        elif isinstance(node, DAGMinN):
            new = result.min_n([visit(j, committed) for j in node.args])
        elif isinstance(node, DAGReach):
            new = result.reach(visit(node.reach, committed))
        elif isinstance(node, DAGVar):
            new = result.var(node.name)
        else:
            raise AssertionError(f"Unexpected node in disjoint reach groups: {node}")
        if new == len(result.game_node_ids):
            result.game_node_ids.append(i)
        else:
            assert result.game_node_ids[new] == i
        return new

    return result, visit(root, None)
