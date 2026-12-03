"""Render fixed-layout snapshots of the reduced pairs example using valtr's SVG."""
from copy import deepcopy
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

from valtr.dag_graphviz import visualize_dag
from valtr.reachability import DAGMinN, DAGReach, DAGVar
from valtr.valtr import to_dag


SPEC = "(F a && F b) || (F c && F d)"
TITLE = "(F a ∧ F b) ∨ (F c ∧ F d)"
OUT = Path(__file__).resolve().parents[1] / "examples/game-decomposition"
NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", NS)


def snapshots():
    dag, root = to_dag(SPEC, mode="game")
    svg = ET.fromstring(visualize_dag(dag, root).pipe(format="svg"))
    _, _, width, height = map(float, svg.get("viewBox").split())
    base = svg.find(f"{{{NS}}}g")
    # A root target term is MIN(first reward, continuation Reach).
    switches = {}
    for term in dag.nodes[dag.nodes[root].reach].args:
        reward, child = sorted(dag.nodes[term].args, key=lambda i: isinstance(dag.nodes[i], DAGReach))
        group = "ab" if dag.nodes[reward].name in "ab" else "cd"
        target = dag.nodes[child].reach
        for j in dag.nodes[target].args:
            if isinstance(dag.nodes[j], DAGMinN):
                switches[target, j] = group
            else:
                assert isinstance(dag.nodes[j], DAGVar) and dag.nodes[j].name in group
    assert list(switches.values()).count("ab") == list(switches.values()).count("cd") == 4

    def panel(open_groups, prefix):
        nodes, edges = set(), set()
        stack = [root]
        while stack:
            i = stack.pop()
            if i in nodes:
                continue
            nodes.add(i)
            for j in dag.nodes[i].children():
                if (i, j) in switches and switches[i, j] not in open_groups:
                    continue
                edges.add((i, j))
                stack.append(j)
        graph = deepcopy(base)
        for element in list(graph):
            kind = element.get("class")
            if kind not in ("node", "edge"):
                continue
            label = element.findtext(f"{{{NS}}}title")
            if kind == "node":
                keep = int(label[1:]) in nodes
            else:
                edge = tuple(int(part[1:]) for part in label.split("->"))
                keep = edge in edges
                if edge in switches:
                    for shape in element:
                        if shape.tag.endswith(("path", "polygon")):
                            shape.set("stroke", "#c04812")
                            shape.set("stroke-width", "2.2")
                            if shape.tag.endswith("polygon"):
                                shape.set("fill", "#c04812")
            if not keep:
                graph.remove(element)
        for el in graph.iter():
            if "id" in el.attrib:
                el.set("id", f"{prefix}-{el.get('id')}")
        return graph, len(nodes), sum(dag.nodes[i].is_temporal() for i in nodes), len(edges)

    return width, height, panel


def draw(stem, heading, intro, panels, width, height, panel):
    gutter = 30
    stride = width + gutter
    w, h = round(stride * len(panels) + gutter), round(height + 170)
    sheet = ET.Element(f"{{{NS}}}svg", width=str(w), height=str(h), viewBox=f"0 0 {w} {h}")
    def add(tag, **attrs):
        return ET.SubElement(sheet, f"{{{NS}}}{tag}", {k: str(v) for k, v in attrs.items()})
    def label(x, y, value, size, bold=False):
        add("text", x=x, y=y, fill="#182e3a", **{"font-family":"DejaVu Sans, sans-serif",
            "font-size":size, "font-weight":"bold" if bold else "normal"}).text = value
    add("rect", width=w, height=h, fill="white")
    label(gutter, 30, TITLE, 25, True)
    label(gutter, 60, heading, 21, True)
    label(gutter, 84, intro, 16)
    for n, (caption, groups) in enumerate(panels):
        x = gutter + n * stride
        graph, count, bellman, edges = panel(groups, n)
        label(x, 124, caption, 19, True)
        label(x, 148, f"{count} nodes   ·   {bellman} Bellman nodes   ·   {edges} edges", 15)
        add("g", transform=f"translate({x} 158)").append(graph)
    path = OUT / (stem + ".svg")
    ET.ElementTree(sheet).write(path, encoding="utf-8", xml_declaration=True)
    subprocess.run(["rsvg-convert", "--zoom", "1.35", "-o", path.with_suffix(".png"), path], check=True)


if __name__ == "__main__":
    layout = snapshots()
    closed = ("Committed one-player subgraph", ())
    full = ("Full two-player DAG", ("ab", "cd"))
    draw("pairs-prune-subgraph", "Prune the cross-pair choices",
         "Remove the eight orange MAX → MIN edges. Keep each direct finishing reward and every node still reachable from the root.",
         [full, closed], *layout)
    draw("pairs-grow-game", "Restore the cross-pair choices",
         "Orange edges feed switch terms into a MAX. Open one direction at a time by raising its gate offset δ from fully suppressed to 0.",
         [closed, ("Enable switches after a or b", ("ab",)), full], *layout)
