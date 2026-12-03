"""Render the pairs example. Requires beautiful-mermaid 1.1.3 (npm), matplotlib and rsvg-convert."""
import argparse
import io
import subprocess
from pathlib import Path
import xml.etree.ElementTree as ET

from matplotlib import mathtext, rc_context
from valtr.reachability import DAGMaxN, DAGMinN, DAGReach, DAGVar
from valtr.valtr import to_dag

OUT = Path(__file__).resolve().parents[1] / "examples/game-decomposition"
SPEC = "(F a && F b) || (F c && F d)"
TITLE = "(F a ∧ F b) ∨ (F c ∧ F d)"
NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", NS)
INK, EDGE, SWITCH = "#182e3a", "#546572", "#be491c"
WIDTH, HEIGHT = 1160, 700


def add(parent, tag, **attrs):
    return ET.SubElement(parent, f"{{{NS}}}{tag}", {k: str(v) for k, v in attrs.items()})


def text(parent, x, y, value, size, bold=False):
    el = add(parent, "text", x=x, y=y, fill=INK, **{"font-family": "DejaVu Sans",
             "font-size": size, "font-weight": "bold" if bold else "normal"})
    el.text = value


def formula(parent, x, y, tex, height=32):
    buffer = io.BytesIO()
    with rc_context({"svg.fonttype": "none", "mathtext.fontset": "dejavusans"}):
        mathtext.math_to_image("$" + tex + "$", buffer, format="svg")
    svg = ET.fromstring(buffer.getvalue())
    _, _, w, h = map(float, svg.get("viewBox").split())
    svg.attrib.update(x=str(x), y=str(y), width=str(height*w/h), height=str(height))
    # The MathText SVG includes its own canvas and metadata. Only use the glyphs.
    group = svg.find(".//{*}g[@id='text_1']")
    for child in list(svg):
        svg.remove(child)
    for el in group.iter():
        el.attrib.pop("id", None)
    svg.append(group)
    add(svg, "desc").text = tex
    parent.append(svg)


def layout(dag, root, renderer):
    # The four aligned columns follow the reward credited by the first MIN.
    lanes = [250, 470, 690, 910]
    coords = {root:(580, 30), dag.nodes[root].reach:(580, 88)}
    switches = {}
    var_x = dict(zip("abcd", [52, 144, 1016, 1108]))
    for i, n in enumerate(dag.nodes):
        if isinstance(n, DAGVar):
            coords[i] = (var_x[n.name], 665)

    def term(i):
        v, r = sorted(dag.nodes[i].args, key=lambda j: isinstance(dag.nodes[j], DAGReach))
        return dag.nodes[v].name, r

    for i in dag.nodes[dag.nodes[root].reach].args:
        first, reach = term(i)
        col = lanes["abcd".index(first)]
        target = dag.nodes[reach].reach
        coords.update({i:(col, 162), reach:(col, 245), target:(col, 303)})
        moves = sorted((term(j), j) for j in dag.nodes[target].args if isinstance(dag.nodes[j], DAGMinN))
        for offset, ((second, residual), j) in zip([-52, 52], moves):
            switches[target,j] = "ab" if first in "ab" else "cd"
            coords[j] = (col+offset, 402)
            mixed_col = lanes[["ac","ad","bc","bd"].index("".join(sorted(first+second)))]
            coords[residual] = (mixed_col, 516)
            coords[dag.nodes[residual].reach] = (mixed_col, 581)

    labels = {DAGVar:"", DAGReach:"Reach", DAGMaxN:"MAX", DAGMinN:"MIN"}
    source = ["%% " + TITLE, "flowchart TD"]
    for i in coords:
        n = dag.nodes[i]
        label = n.name if isinstance(n, DAGVar) else labels[type(n)]
        source.append(f'    n{i}["{i} · {label}"]')
    edges = [(i,j) for i in coords for j in dag.nodes[i].children()]
    source.extend(f"    n{i} --> n{j}" for i,j in edges)
    mmd = "\n".join(source) + "\n"
    (OUT/"pairs-curriculum.mmd").write_text(mmd)
    js = """import {renderMermaidSVG} from 'beautiful-mermaid';
import fs from 'node:fs';
process.stdout.write(renderMermaidSVG(fs.readFileSync(0,'utf8'), {font:'DejaVu Sans'}));"""
    svg = ET.fromstring(subprocess.check_output(["node","--input-type=module","-e",js],
                                                input=mmd.encode(), cwd=renderer))
    nodes = {int(el.get("data-id")[1:]):el for el in svg.findall(".//{*}g[@class='node']")}
    links = {(int(e.get("data-from")[1:]),int(e.get("data-to")[1:])):e
             for e in svg.findall(".//{*}polyline[@class='edge']")}
    assert set(links)==set(edges) and set(nodes)==set(coords)
    return coords, switches, nodes, links


def panel(parent, dag, root, model, groups):
    coords, switches, nodes, links = model
    seen, active = set(), set()
    queue = [root]
    while queue:
        i = queue.pop()
        if i in seen:
            continue
        seen.add(i)
        for j in dag.nodes[i].children():
            if (i,j) in switches and switches[i,j] not in groups:
                continue
            active.add((i,j))
            queue.append(j)
    # Orthogonal connectors to shared predicates use four fixed outer rails.
    for (i,j), template in links.items():
        if (i,j) not in active:
            continue
        x,y = coords[i]
        X,Y = coords[j]
        rail = isinstance(dag.nodes[j], DAGVar)
        if rail:
            port = x + (-20 if X < x else 20)
            row = y + 27 + "abcd".index(dag.nodes[j].name)*7
        else:
            port = x
            row = (y+Y)/2
            if y==402:
                row += (sorted(k for k in coords if coords[k][1]==y).index(i)-3.5)*7
        color = SWITCH if (i,j) in switches else EDGE
        points = [(port,y+15),(port,row),(X,row),(X,Y-16)]
        shape = add(parent,"polyline", **dict(template.attrib))
        shape.attrib.update(points=" ".join(f"{a},{b}" for a,b in points), stroke=color,
                            **{"stroke-width":"1.5","marker-end":f"url(#arr-{color[1:]})"})
    for i, template in nodes.items():
        if i not in seen:
            continue
        x,y=coords[i]
        typ=type(dag.nodes[i])
        fill={DAGVar:"#ffffff",DAGMinN:"#dae3e8",DAGMaxN:"#f4e5c1",DAGReach:"#d4eee5"}[typ]
        group=add(parent,"g",**dict(template.attrib))
        rect=add(group,"rect",**dict(template.find("{*}rect").attrib))
        rect.attrib.update(x=str(x-42),y=str(y-15),width="84",height="30",rx="4",ry="4",
                           fill=fill,stroke=INK,**{"stroke-width":"1.2"})
        label=template.find("{*}text")
        t=add(group,"text",**dict(label.attrib))
        t.attrib.update({"x":str(x),"y":str(y),"dy":"5","font-size":"15","fill":INK,
                         "font-family":"DejaVu Sans"})
        t.text=label.text
    return len(seen),sum(isinstance(dag.nodes[i],DAGReach) for i in seen),len(active)


def draw(dag,root,model,stem,heading,stages,steps,render_panel=panel):
    # Horizontal snapshots, with the equations for each transition immediately below.
    stride = WIDTH+28
    w,h = stride*len(stages)+30, HEIGHT+365
    sheet = ET.Element(f"{{{NS}}}svg",width=str(w),height=str(h),viewBox=f"0 0 {w} {h}")
    add(sheet,"rect",width=w,height=h,fill="white")
    defs=add(sheet,"defs")
    for color in [EDGE,SWITCH]:
        marker=add(defs,"marker",id="arr-"+color[1:],viewBox="0 0 8 8",refX=7,refY=4,
                   markerWidth=5,markerHeight=5,orient="auto")
        add(marker,"path",d="M0 0 L8 4 L0 8 z",fill=color)
    text(sheet,28,37,TITLE,31,True)
    text(sheet,28,70,heading,23)
    for col,(title,groups) in enumerate(stages):
        x=28+col*stride
        g=add(sheet,"g",transform=f"translate({x} 150)")
        n,b,e=render_panel(g,dag,root,model,groups)
        text(sheet,x,111,f"{col+1}.  {title}",23,True)
        text(sheet,x,139,f"{n} reachable nodes   /   {b} Bellman nodes   /   {e} edges",17)
    for i,(caption,eq,example) in enumerate(steps):
        x=28+i*(w-56)/len(steps)
        text(sheet,x,HEIGHT+176,caption,20,True)
        formula(sheet,x,HEIGHT+188,eq,29)
        formula(sheet,x,HEIGHT+232,example,24)
    text(sheet,28,HEIGHT+290,"At each first-credit MAX, K is the direct finishing reward and H is the maximum over its two orange switch terms.  zᵢ is the output of valtr node i.",17)
    formula(sheet,28,HEIGHT+302,r"K_a=b,\quad K_b=a,\quad K_c=d,\quad K_d=c,\qquad G_x(\delta)=\max(K_x,H_x+\delta)\quad(\delta\leq 0).",25)
    path=OUT/(stem+".svg")
    ET.ElementTree(sheet).write(path,encoding="utf-8",xml_declaration=True)
    subprocess.run(["rsvg-convert","--zoom","1.05","-o",path.with_suffix(".png"),path],check=True)


def draw_pair(dag, root, model, prefix, render_panel=panel):
    closed=("One-player subgraph",())
    opened=("Full two-player DAG",("ab","cd"))
    draw(dag,root,model,prefix+"-pruning","Commit to the first credited pair",
         [opened,closed],[("1 → 2     Close switches at all four first-credit MAX nodes",
         r"G_x(0)=\max(K_x,H_x)\quad\longrightarrow\quad G_x(-\infty)=K_x,\qquad x\in\{a,b,c,d\}.",
         r"z_{10}:\quad\max(b,z_6,z_9)\;\longrightarrow\;b.")], render_panel)
    draw(dag,root,model,prefix+"-growth","Restore the cross-pair options",
         [closed,("Open switches after a or b",("ab",)),opened],
         [("1 → 2     Open switches after a or b",
           r"x\in\{a,b\}:\quad K_x\;\longrightarrow\;G_x(\delta)\;\longrightarrow\;\max(K_x,H_x).",
           r"z_{10}:\quad b\;\longrightarrow\;\max(b,z_6,z_9)."),
          ("2 → 3     Open switches after c or d",
           r"x\in\{c,d\}:\quad K_x\;\longrightarrow\;G_x(\delta)\;\longrightarrow\;\max(K_x,H_x).",
           r"z_{24}:\quad d\;\longrightarrow\;\max(d,z_{22},z_{23}).")], render_panel)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--renderer-dir",type=Path,default=Path.cwd())
    args=parser.parse_args()
    dag,root=to_dag(SPEC,mode="game")
    model=layout(dag,root,args.renderer_dir)
    draw_pair(dag,root,model,"pairs-mermaid")
