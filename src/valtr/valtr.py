from typing import Literal

from valtr.game_decomposition import lower_game_to_dag
from valtr.dag_graphviz import visualize_dag
from valtr.dag_passes import PassFoldConstBool, PassRAToR, PassToMinGuard, PassAbsorbGU, PassMergePropMin
from valtr.ir_builder import IRBuilder
from valtr.ir_graphviz import visualize_ir
from valtr.ir_pass import PassCombineGloballySegments, PassFinallyToUntil
from valtr.lowering import Lowerer
from valtr.reachability import lower_ir_to_dag
from valtr.tl_lexer import TLLexer
from valtr.tl_parser import TLParser


def to_dag(
    spec: str, ir_filename: str | None = None, dag_filename: str | None = None,
    transform_dag: bool = True, *, mode: Literal["single_player", "game"] = "single_player",
):
    """Build a VDPPO value DAG. In game mode transform_dag=False keeps the raw theorem expansion."""
    if mode not in ("single_player", "game"):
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

    # IR -> DAG
    if mode == "game":
        value_tree_dag, dag_root = lower_game_to_dag(ir, ir_root_id, simplify=transform_dag)
    else:
        value_tree_dag, dag_root = lower_ir_to_dag(ir, ir_root_id, transform=transform_dag)

    if mode == "single_player" or transform_dag:
        for p_cls in [PassFoldConstBool, PassRAToR, PassMergePropMin]:
            changed = True
            while changed:
                dag_root, value_tree_dag, changed = p_cls(value_tree_dag).run(dag_root)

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
