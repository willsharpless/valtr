from typing import Literal

from valtr.commit_subgraph import commit_subgraph, reach_groups
from valtr.game_decomposition import game_candidates
from valtr.dag_graphviz import _reachable, visualize_dag
from valtr.dag_passes import PassFoldConstBool, PassRAToR, PassToMinGuard, PassAbsorbGU, PassMergePropMin
from valtr.ir_builder import IRBuilder
from valtr.ir_graphviz import visualize_ir
from valtr.ir_pass import PassCombineGloballySegments, PassFinallyToUntil
from valtr.lowering import Lowerer
from valtr.reachability import lower_ir_to_dag
from valtr.tl_lexer import TLLexer
from valtr.tl_parser import TLParser


def _process_dag(dag, root):
    for pass_cls in [PassFoldConstBool, PassRAToR, PassMergePropMin]:
        changed = True
        while changed:
            root, dag, changed = pass_cls(dag).run(root)
    return dag, root


def _dag_cost(candidate):
    dag, root = candidate
    reachable = _reachable(dag, root)
    return sum(dag.nodes[i].is_temporal() for i in reachable), len(reachable)


def to_dag(
    spec: str, ir_filename: str | None = None, dag_filename: str | None = None,
    transform_dag: bool = True, *, mode: Literal["single_player", "game", "game_first", "game_first_staged", "game_subgraph"] = "single_player",
):
    """Build a VDPPO value DAG. In game mode transform_dag=False keeps the raw theorem expansion."""
    if mode not in ("single_player", "game", "game_first", "game_first_staged", "game_subgraph"):
        raise ValueError(f"Unknown decomposition mode: {mode!r}")
    lexer = TLLexer()
    tokens = list(lexer.tokenize(spec))
    ast = TLParser(tokens).parse()

    # AST -> IR
    ir = IRBuilder()
    lowerer = Lowerer(builder=ir)
    ir_root_id = lowerer.lower(ast)

    passes = [PassFinallyToUntil]
    if mode == "single_player":
        passes.append(PassCombineGloballySegments)
    for p_cls in passes:
        p = p_cls(ir)
        ir_root_id, ir = p.run(ir_root_id)

    if ir_filename is not None:
        dot_ir = visualize_ir(ir, ir_root_id, filename=ir_filename, view=False)

    if mode == "game_subgraph":
        if not transform_dag:
            raise ValueError("game_subgraph masks the processed game DAG and requires transform_dag=True")
        groups = reach_groups(ir, ir_root_id)

    # IR -> DAG
    if mode == "single_player":
        candidates = [lower_ir_to_dag(ir, ir_root_id, transform=transform_dag)]
    else:
        candidates = game_candidates(
            ir, ir_root_id, simplify=transform_dag, specialize=mode == "game_first" and transform_dag,
            condensation_cost=(lambda d, r: _dag_cost(_process_dag(d, r)))
            if mode == "game_first_staged" and transform_dag else None,
        )

    outputs = (_process_dag(d, r) for d, r in candidates) if mode == "single_player" or transform_dag else iter(candidates)
    value_tree_dag, dag_root = min(outputs, key=_dag_cost) if mode == "game_first" else next(outputs)

    if mode == "game_subgraph":
        value_tree_dag, dag_root = commit_subgraph(value_tree_dag, dag_root, groups)

    if dag_filename is not None:
        dag_dot = visualize_dag(value_tree_dag, dag_root, filename=dag_filename, view=False)

    return value_tree_dag, dag_root

def to_dag_notransform(spec: str, ir_filename: str | None = None, dag_filename: str | None = None):
    lexer = TLLexer()
    tokens = list(lexer.tokenize(spec))
    ast = TLParser(tokens).parse()

    # AST -> IR
    ir = IRBuilder()
    lowerer = Lowerer(builder=ir)
    ir_root_id = lowerer.lower(ast)

    passes = [PassFinallyToUntil]
    for p_cls in passes:
        p = p_cls(ir)
        ir_root_id, ir = p.run(ir_root_id)

    if ir_filename is not None:
        dot_ir = visualize_ir(ir, ir_root_id, filename=ir_filename, view=False)

    # IR -> DAG
    value_tree_dag, dag_root = lower_ir_to_dag(ir, ir_root_id, transform=False)

    n_changes = 0
    # visualize_dag(value_tree_dag, dag_root, filename="rooms_discrete_dag0", view=view_pdf)

    # Perform constant folding.
    passes = [PassFoldConstBool, PassRAToR, PassToMinGuard]
    for p_cls in passes:
        changed = True
        while changed:
            p = p_cls(value_tree_dag)
            dag_root, value_tree_dag, changed = p.run(dag_root)
            n_changes += int(changed)
            # if changed:
            #     visualize_dag(value_tree_dag, dag_root, filename=f"rooms_discrete_dag{n_changes}", view=view_pdf)

    if dag_filename is not None:
        dag_dot = visualize_dag(value_tree_dag, dag_root, filename=dag_filename, view=False)

    return value_tree_dag, dag_root
