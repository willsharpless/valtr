"""Produce fixed-layout figures from valtr's native Graphviz and Mermaid SVGs.

Render pairs-native.mmd using Mermaid 11 first (with SVG text labels for portable
static images), then pass the resulting full SVG as the positional argument.
"""
import base64
from copy import deepcopy
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET

from draw_pairs_mermaid import SPEC, WIDTH, HEIGHT, OUT, add, draw_pair
from valtr.dag_mermaid import render_dag_mermaid
from valtr.dag_graphviz import visualize_dag
from valtr.reachability import DAGMinN, DAGReach
from valtr.valtr import to_dag


def aligned_graphviz(dag, root):
    dot = visualize_dag(dag, root)
    dot.attr(splines="ortho", overlap="true", outputorder="edgesfirst")
    rows = [[33], [32], [12,21,26,31], [11,20,25,30], [10,19,24,29],
            [6,9,15,18,22,23,27,28], [5,8,14,17], [4,7,13,16], [0,1,2,3]]
    for rank,row in enumerate(rows):
        for index,i in enumerate(row):
            x = 960 * ((index + 0.5) / len(row))
            dot.node(f"n{i}", pos=f"{x},{-84*rank}!")
    return ET.fromstring(dot.pipe(engine="neato", neato_no_op=2, format="svg"))


def render_panel(parent,dag,root,model,groups):
    original, switches, native = model
    seen, edges, todo = set(),set(),[root]
    while todo:
        i=todo.pop()
        if i in seen:
            continue
        seen.add(i)
        for j in dag.nodes[i].children():
            if (i,j) not in switches or switches[i,j] in groups:
                edges.add((i,j))
                todo.append(j)
    svg=deepcopy(original)
    svg.attrib.pop("style",None)
    box=list(map(float,svg.get("viewBox").split()))
    svg.set("width",str(box[2]))
    svg.set("height",str(box[3]))
    kept_nodes, kept_edges=set(),set()
    for container in list(svg.iter()):
        for el in list(container):
            classes=el.get("class","").split()
            if "node" in classes:
                ref = el.get("id","") if native else el.findtext("{*}title")
                i=int(re.search(r"n(\d+)",ref).group(1))
                if i not in seen:
                    container.remove(el)
                else:
                    kept_nodes.add(i)
                    if native:
                        for label in el.findall(".//{*}text"):
                            label.set("style",label.get("style","")+";stroke:none !important;fill:#162634 !important")
                        if "var" in classes:
                            rect=el.find("{*}rect")
                            rect.set("style",rect.get("style","")+";stroke:#8493a0 !important;stroke-width:2px !important")
            elif (native and el.get("data-edge")=="true") or (not native and "edge" in classes):
                ref=el.get("data-id") if native else el.findtext("{*}title")
                edge=tuple(map(int,re.findall(r"n(\d+)",ref)))
                if edge not in edges:
                    container.remove(el)
                else:
                    kept_edges.add(edge)
                    if edge in switches:
                        for shape in el.iter():
                            if shape.tag.endswith(("path","polygon")):
                                shape.set("style","stroke:#bf481e !important;stroke-width:3px !important;fill:"+
                                          ("#bf481e" if shape.tag.endswith("polygon") else "none")+" !important")
    assert kept_nodes==seen and kept_edges==edges
    data=base64.b64encode(ET.tostring(svg)).decode()
    add(parent,"image",width=WIDTH,height=HEIGHT,**{"{http://www.w3.org/1999/xlink}href":"data:image/svg+xml;base64,"+data})
    return len(seen),sum(dag.nodes[i].is_temporal() for i in seen),len(edges)


if __name__=="__main__":
    dag,root=to_dag(SPEC,mode="game")
    (OUT/"pairs-native.mmd").write_text(render_dag_mermaid(dag,root))
    switches={}
    for term in dag.nodes[dag.nodes[root].reach].args:
        reward, child=sorted(dag.nodes[term].args,key=lambda i:isinstance(dag.nodes[i],DAGReach))
        group="ab" if dag.nodes[reward].name in "ab" else "cd"
        target=dag.nodes[child].reach
        switches.update({(target,j):group for j in dag.nodes[target].args if isinstance(dag.nodes[j],DAGMinN)})
    draw_pair(dag,root,(aligned_graphviz(dag,root),switches,False),"pairs-ordered-graphviz",render_panel)
    draw_pair(dag,root,(ET.parse(sys.argv[1]).getroot(),switches,True),"pairs-native-mermaid",render_panel)
