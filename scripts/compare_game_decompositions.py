"""Render the Theorem 2 examples and report reachable DAG sizes."""

from pathlib import Path

from valtr.dag_graphviz import _reachable, visualize_dag
from valtr.valtr import to_dag


SPECS = {
    "pairs": "F (F a && F b) || F (F c && F d)",
    "choices": "F (F a || F b) && F (F c || F d)",
    "reach-pairs": "F((F a && F b) || (F c && F d))",
    "reach-triples": "F((F a && F b && F c) || (F d && F e && F f))",
    "reach-two-choices": "F(F(a || b) && F(c || d))",
    "reach-three-choices": "F(F(a || b || c) && F(d || e || f))",
}
VARIANTS = [
    ("single-player", "single_player", True),
    ("game-first", "game_first", True),
    ("game-raw", "game", False),
    ("game-processed", "game", True),
]


def main():
    directory = Path(__file__).resolve().parents[1] / "examples" / "game-decomposition"
    directory.mkdir(parents=True, exist_ok=True)
    print("Specification  Variant        Nodes  Edges  Bellman nodes")
    for name, spec in SPECS.items():
        variants = VARIANTS
        if name in ("pairs", "reach-pairs", "reach-triples"):
            variants = [*variants, ("subgraph", "game_subgraph", True)]
        for variant, mode, process in variants:
            dag, root = to_dag(spec, mode=mode, transform_dag=process)
            nodes = [dag.nodes[i] for i in _reachable(dag, root)]
            edges = sum(len(n.children()) for n in nodes)
            temporal = sum(n.is_temporal() for n in nodes)
            print(f"{name:<14} {variant:<15} {len(nodes):>4} {edges:>6} {temporal:>14}")
            dot = visualize_dag(dag, root)
            dot.attr(label=f"{spec}\n{variant}", labelloc="t", fontname="Helvetica")
            (directory / f"{name}-{variant}.svg").write_bytes(dot.pipe(format="svg"))


if __name__ == "__main__":
    main()
