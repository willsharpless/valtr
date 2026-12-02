"""Lower a lattice of common-constraint reach-avoid payoffs using Theorem 2."""

from functools import cache

from valtr.ir import BinaryIROpKind, ConstBool, IRId, Nary, NaryKind, TemporalBinary, Unary, UnaryIROpKind, Var
from valtr.ir_builder import IRBuilder
from valtr.reachability import DAGId, DagBuilder, LoweringError, lower_bool_leaf_expr_to_dag


def game_candidates(ir: IRBuilder, root: IRId, *, simplify: bool, specialize: bool):
    """Yield the game DAG first, then its optional one-player specialization.

    Both roots use the same arena. Residual IR IDs identify payoff disjunctions
    even when theorem expansion has lowered their values to reach-avoid nodes.
    """
    dag = DagBuilder()
    top = ir.const_bool(True, ir.nodes[root].span)
    infinity = dag.const(True)
    shared_q = None
    # A stage is an opaque coordinate of p until its reward is popped.
    stages: dict[IRId, tuple[DAGId, IRId]] = {}

    def lattice(kind: NaryKind, args: list[IRId]) -> IRId:
        # Residual payoffs use +infinity for a completed stage.
        if kind == NaryKind.OR and top in args:
            return top
        remaining = [arg for arg in args if arg != top]
        return ir.nary(kind, remaining) if remaining else top

    @cache
    def is_state(rid: IRId) -> bool:
        node = ir.nodes[rid]
        if isinstance(node, (ConstBool, Var)):
            return True
        if isinstance(node, Unary) and node.kind == UnaryIROpKind.NOT:
            return is_state(node.arg)
        return isinstance(node, Nary) and all(is_state(arg) for arg in node.args)

    @cache
    def payoff(rid: IRId) -> IRId:
        nonlocal shared_q
        node = ir.nodes[rid]
        if isinstance(node, Nary):
            return lattice(node.kind, [payoff(arg) for arg in node.args])
        if not isinstance(node, TemporalBinary) or node.kind != BinaryIROpKind.UNTIL:
            raise LoweringError("Game payoffs must be an AND/OR lattice of F or U stages")
        if node.interval is not None:
            raise LoweringError("Game stages must use the common horizon (unbounded F or U syntax)")
        guard = lower_bool_leaf_expr_to_dag(ir, dag, node.left)
        if shared_q is not None and guard != shared_q:
            raise LoweringError("Game decomposition requires the same state constraint q at every stage")
        shared_q = guard

        # q U (r && downstream) has instantaneous reward r and cost-to-go downstream.
        # A purely temporal target has unit reward. A state target has unit cost-to-go.
        target = ir.nodes[node.right]
        conjuncts = target.args if isinstance(target, Nary) and target.kind == NaryKind.AND else [node.right]
        rewards = [lower_bool_leaf_expr_to_dag(ir, dag, arg) for arg in conjuncts if is_state(arg)]
        downstream = lattice(NaryKind.AND, [payoff(arg) for arg in conjuncts if not is_state(arg)])
        if simplify and not rewards:
            # q U downstream = downstream for a lattice of stages with this same q:
            # an earlier start can replay a later witness while respecting the q prefix.
            return downstream
        stages[rid] = (dag.min_n(rewards) if rewards else infinity, downstream)
        return rid

    @cache
    def coordinates(rid: IRId) -> tuple[IRId, ...]:
        if rid in stages:
            return (rid,)
        return tuple(dict.fromkeys(i for arg in ir.nodes[rid].args for i in coordinates(arg)))

    @cache
    def pop(rid: IRId, selected: IRId) -> IRId:
        if rid in stages:
            return stages[rid][1] if rid == selected else rid
        node = ir.nodes[rid]
        return lattice(node.kind, [pop(arg, selected) for arg in node.args])

    @cache
    def value(rid: IRId, split: bool) -> DAGId:
        if rid == top:
            return infinity
        node = ir.nodes[rid]
        if split and isinstance(node, Nary) and node.kind == NaryKind.OR:
            # sup_u max_i J_i(u) = max_i sup_u J_i(u)
            return dag.max_n([value(arg, split=True) for arg in node.args])
        targets = []
        for selected in coordinates(rid):
            reward, _ = stages[selected]
            continuation = value(pop(rid, selected), split)
            targets.append(dag.min_n([reward, continuation]))
        return dag.reachavoid(dag.max_n(targets), shared_q)

    root_payoff = payoff(root)
    yield dag, value(root_payoff, split=False)
    if specialize:
        yield dag, value(root_payoff, split=True)


def lower_game_to_dag(ir: IRBuilder, root: IRId, *, simplify: bool) -> tuple[DagBuilder, DAGId]:
    return next(game_candidates(ir, root, simplify=simplify, specialize=False))
