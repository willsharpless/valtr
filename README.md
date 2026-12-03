# valtr

A Python package for generating value trees from Signal Temporal Logic (STL) formulas. 

`valtr` parses STL formulas, creates temporal logic tree representations, and transforms them into value trees based on theoretical rules. These value trees can be used with Hamilton-Jacobi (HJ) reachability analysis tools.

## Features

- **STL Formula Parsing**: Parse Signal Temporal Logic formulas into temporal logic trees
- **Temporal Logic Trees**: Rich tree representation with support for:
  - Boolean operators: AND (`&`), OR (`|`), NOT (`!`), IMPLIES (`=>`)
  - Temporal operators: ALWAYS (`[]`), EVENTUALLY (`<>`), UNTIL (`U`)
  - Time-bounded temporal operators: `[]_[a,b]`, `<>_[a,b]`
- **Value Tree Transformation**: Automatic transformation from temporal logic to value trees using theoretical rules:
  - AND → min operation
  - OR → max operation
  - NOT → negation
  - ALWAYS → temporal min
  - EVENTUALLY → temporal max
- **Multiple Output Formats**:
  - Dictionary representation
  - String/text representation
  - JSON and text file export
  - Visualization plots (with matplotlib)
- **HJ Reachability Integration**: Utilities for solving value trees with HJ reachability analysis

## Installation

```bash
# Clone the repository
git clone https://github.com/willsharpless/valtr.git
cd valtr

# Install the package
pip install -e .

# Install with development dependencies
pip install -e ".[dev]"
```

## Quick Start

```python
from valtr import STLParser, ValueTree

# Parse an STL formula
parser = STLParser()
temporal_tree = parser.parse("[]<>p & q")

# Display the temporal logic tree
print(temporal_tree)

# Transform to value tree
value_tree = ValueTree.from_temporal_tree(temporal_tree)
print(value_tree)

# Save to file
temporal_tree.to_file("temporal_tree.json", format="json")
value_tree.to_file("value_tree.json", format="json")

# Plot the trees
temporal_tree.plot(filepath="temporal_tree.png", show=False)
value_tree.plot(filepath="value_tree.png", show=False)
```

## Two-player game decomposition for VDPPO

`valtr.valtr.to_dag` accepts `mode="game"` to build the reach-avoid DAG for the
inf–sup value in Theorem 2 of *Exact Decomposition of Value Functions for
Two-Player Games in Hamilton-Jacobi Reachability*. The default mode is
`"single_player"`. Both return the usual `(DagBuilder, root_id)` pair.

```python
from valtr.valtr import to_dag

spec = "F (F a && F b) || F (F c && F d)"
single, single_root = to_dag(spec)
raw, raw_root = to_dag(spec, mode="game", transform_dag=False)
game, game_root = to_dag(spec, mode="game")
```

Write `F a` or `F(a)` for eventually reaching predicate `a`. The lexer treats
`Fa` as one identifier. The game compiler supports AND/OR lattices of stages
with a common horizon and a shared state constraint `q`. Write a stage as
`q U (r && downstream)`, or `F (r && downstream)` for unconstrained reach.
State rewards and constraints can be Boolean expressions of predicates.
The downstream task can itself be a lattice of stages in this fragment. A
missing downstream task has payoff +∞. A purely temporal target has reward +∞.
The compiler checks that stage constraints have the same DAG representation.
Using that same constraint throughout the downstream stages ensures the
prefix monotonicity required by (6). Per-stage time windows are unsupported.

For each active stage `i`, the compiler replaces its coordinate in the payoff
lattice with its downstream task, recursively computes the game value of that
entire residual lattice, and takes its minimum with the stage reward. The
maximum of those terms is the reach target of a single game with constraint
`q`. For example, popping `a` in `F (a && F b) || F c` leaves
`V[F b || F c]` inside the term for `a`.

Raw output applies the recurrence, reduces completed coordinates by lattice
identities, and shares repeated residuals. Processed output also elides
unit-reward wrappers around common-constraint payoffs, folds DAG constants,
converts unconstrained reach-avoid nodes to reach nodes, and merges nested
propositional minima. The backend solving each temporal node supplies the
two-player dynamics, actions, and horizon.

### Game-first one-player decomposition

Use `to_dag(spec, mode="game_first")` for deterministic one-player control on
the same formula fragment as game mode. The compiler first constructs the
Theorem 2 DAG. It retains each residual payoff expression and uses it to
construct a second root in the same DAG arena. At a residual payoff OR it can
compute each branch value separately because a supremum over controls commutes
with a finite maximum. Conjunctions still use the reward-popping recurrence.
A maximum inside an instantaneous state reward stays inside that reward.

Both candidates undergo the usual DAG passes. The compiler selects the one
with fewer reachable Bellman nodes, then fewer reachable total nodes, keeping
the game candidate on a tie. This compares two candidates and makes no claim
of global minimality. With `transform_dag=False` the output is the raw game
expansion. Use `mode="game"` for adversarial play.

Use `mode="game_first_staged"` to try one residual OR split at a time, starting
from the processed game DAG and visiting continuations before their parents.
A trial uses the same split at every reference to that residual. After the DAG
passes run, the compiler accepts a trial if neither reachable node count grows
and at least one of total nodes or Bellman nodes falls. It rescans after an
accepted split. This greedy search can miss improvements requiring coordinated
splits and repeats graph processing to account for sharing. With
`transform_dag=False` it returns the raw theorem expansion.

### One-player edge-deletion subgraph

`to_dag(spec, mode="game_subgraph")` builds the processed two-player DAG and
returns an edge-deletion subgraph that computes its deterministic one-player
specialization. It accepts the same common-constraint payoff fragment as game
mode and requires `transform_dag=True`.

For an OR of AND groups of atomic reaches, the groups can overlap. Drop groups
that contain another sufficient group, traverse the original graph once per
remaining group, and take the union of their allowed edges at each shared
maximum. After a reward shared by several groups, every compatible completion
survives. Each group retains a witness for every order of its targets.
Combining masks can restore paths from the original graph. Every retained
path was available before pruning, so the one-player value is exact.

For other supported payoffs, expand each reach target into ordered sequences
of instantaneous rewards. When one sequence is a subsequence of another and
its requirements at the matched positions are subsets of the other's
conjuncts, the former dominates the latter. Its witness can use the same
matched times and stops no later, under the same safety constraint. Keep one
path for each undominated sequence and union their edges. Preserve a maximum
used as a state reward or guard in its entirety. The implementation recognizes
syntactic reward containment and makes no minimality claim. The general search
can enumerate factorially many orders. Both methods build the full game DAG
first, and a formula may yield no reduction.

The output contains only reachable vertices, with a map back to the processed
game graph. For example:

```python
spec = "F((F a && F b) || (F c && F d))"
game, root = to_dag(spec, mode="game")
sub, subroot = to_dag(spec, mode="game_subgraph")
ids = sub.game_node_ids
assert ids[subroot] == root
kept_edges = {(ids[i], ids[j]) for i, node in enumerate(sub.nodes) for j in node.children()}
```

Unary maxima preserve original vertices when just one option survives. For
two or more **disjoint** groups with sizes k_j, there are B = 1 + sum_j (2^k_j - 2)
reachable Bellman nodes and 2B + sum_j k_j 2^(k_j-1) total nodes.
Construction currently pays the cost of materializing the full game graph.
See the [two-pair subgraph](examples/game-decomposition/reach-pairs-subgraph.svg)
and [two-triple subgraph](examples/game-decomposition/reach-triples-subgraph.svg).

Examples with sharing (total nodes / Bellman nodes):

| Payoff | Full game | One-player subgraph |
| --- | --- | --- |
| Either pair, sharing a | [17 / 5](examples/game-decomposition/shared-pairs-game-processed.svg) | [14 / 4](examples/game-decomposition/shared-pairs-subgraph.svg) |
| Either triple, sharing a | [107 / 25](examples/game-decomposition/shared-triples-game-processed.svg) | [46 / 12](examples/game-decomposition/shared-triples-subgraph.svg) |
| Two alternatives followed by a common reach under q | [15 / 4](examples/game-decomposition/shared-sequence-game-processed.svg) | [12 / 3](examples/game-decomposition/shared-sequence-subgraph.svg) |

### Example graphs

Each link opens the full DAG. Counts show reachable nodes, with the number of
Bellman (reach or reach-avoid) nodes in parentheses.

| Specification | Single-player | Raw game | Processed game |
| --- | ---: | ---: | ---: |
| `F (F a && F b) ∨ F (F c && F d)` | [19 (8)](examples/game-decomposition/pairs-single-player.svg) | [64 (16)](examples/game-decomposition/pairs-game-raw.svg) | [34 (9)](examples/game-decomposition/pairs-game-processed.svg) |
| `F (F a ∨ F b) && F (F c ∨ F d)` | [16 (7)](examples/game-decomposition/choices-single-player.svg) | [36 (8)](examples/game-decomposition/choices-game-raw.svg) | [14 (3)](examples/game-decomposition/choices-game-processed.svg) |

In the first specification, collecting `a` leaves `V[F b || (F c && F d)]`.
The other pair remains available to the controller. To generate the single-player
baseline for this formula, this branch allows valtr’s existing branchwise-max
rule for disjunctions at the root. In the second specification, collecting either
`a` or `b` leaves the same continuation, `V[F c || F d]`. The opposite order
shares `V[F a || F b]`, giving two continuations and one root Bellman node.

Regenerate the example graphs and their counts with
`python scripts/compare_game_decompositions.py` from a valtr development
environment with Graphviz installed.

## STL Syntax

### Boolean Operators
- `p & q` - AND (conjunction)
- `p | q` - OR (disjunction)
- `!p` - NOT (negation)
- `p => q` - IMPLIES (implication)

### Temporal Operators
- `[]p` - ALWAYS (globally)
- `<>p` - EVENTUALLY (finally)
- `p U q` - UNTIL

### Time-Bounded Operators
- `[]_[a,b]p` - ALWAYS over time interval [a,b]
- `<>_[a,b]p` - EVENTUALLY over time interval [a,b]

### Complex Formulas
- `(p & q) => []r` - If p and q, then always r
- `[]<>p` - Always eventually p (infinitely often)
- `<>[]p` - Eventually always p (stabilization)
- `[]_[0,5]p & <>_[2,3]q` - Combined temporal constraints

## Usage Examples

### Example 1: Parse and Display

```python
from valtr import STLParser

parser = STLParser()
tree = parser.parse("(p & q) | []r")
print(tree)
```

Output:
```
TemporalLogicTree:
OR
  AND
    p
    q
  ALWAYS
    r
```

### Example 2: Transform to Value Tree

```python
from valtr import STLParser, ValueTree

# Parse STL formula
parser = STLParser()
temporal_tree = parser.parse("p & q")

# Transform to value tree
value_tree = ValueTree.from_temporal_tree(temporal_tree)
print(value_tree)
```

Output:
```
ValueTree:
min
  leaf: p
  leaf: q
```

### Example 3: Evaluate Value Tree

```python
from valtr import STLParser, ValueTree
from valtr.utils import evaluate_value_node

# Create value tree
parser = STLParser()
temporal_tree = parser.parse("p & q | !r")
value_tree = ValueTree.from_temporal_tree(temporal_tree)

# Evaluate with specific values
state_values = {"p": 2.5, "q": 1.0, "r": 3.0}
result = evaluate_value_node(value_tree.root, state_values)
print(f"Result: {result}")  # Output: 1.0
```

### Example 4: Time-Bounded Operators

```python
from valtr import STLParser, ValueTree

parser = STLParser()
tree = parser.parse("[]_[0,5]p & <>_[2,3]q")
print(tree)

value_tree = ValueTree.from_temporal_tree(tree)
print(value_tree)
```

### Example 5: HJ Reachability Integration

```python
from valtr import STLParser, ValueTree
from valtr.utils import HJReachabilitySolver
import numpy as np

# Create value tree
parser = STLParser()
temporal_tree = parser.parse("[]p")
value_tree = ValueTree.from_temporal_tree(temporal_tree)

# Initialize solver (placeholder for actual HJ reachability)
solver = HJReachabilitySolver(value_tree)
result = solver.solve()
print(result)
```

## Transformation Rules

The package transforms temporal logic trees into value trees using the following theoretical rules:

| Temporal Logic | Value Tree Operation |
|---------------|---------------------|
| `p & q` (AND) | `min(V(p), V(q))` |
| `p | q` (OR) | `max(V(p), V(q))` |
| `!p` (NOT) | `-V(p)` |
| `p => q` (IMPLIES) | `max(-V(p), V(q))` |
| `[]p` (ALWAYS) | `min over time` |
| `<>p` (EVENTUALLY) | `max over time` |
| `p U q` (UNTIL) | Special composition |

## API Reference

### STLParser

```python
parser = STLParser()
tree = parser.parse(formula: str) -> TemporalLogicTree
```

### TemporalLogicTree

```python
tree.to_dict() -> Dict[str, Any]
tree.to_string() -> str
tree.to_file(filepath: str, format: str = "json")
tree.plot(filepath: Optional[str] = None, show: bool = True)
```

### ValueTree

```python
value_tree = ValueTree.from_temporal_tree(temporal_tree: TemporalLogicTree)
value_tree.to_dict() -> Dict[str, Any]
value_tree.to_string() -> str
value_tree.to_file(filepath: str, format: str = "json")
value_tree.plot(filepath: Optional[str] = None, show: bool = True)
```

### Utilities

```python
from valtr.utils import evaluate_value_node, HJReachabilitySolver

# Evaluate value node
result = evaluate_value_node(node: ValueNode, state_values: Dict[str, float])

# HJ Reachability solver (placeholder for integration)
solver = HJReachabilitySolver(value_tree: ValueTree)
result = solver.solve()
```

## Development

### Running Tests

```bash
# Install test dependencies
pip install pytest pytest-cov

# Run tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=valtr --cov-report=term-missing
```

### Code Style

The project follows standard Python coding conventions:
- PEP 8 style guide
- Type hints for better code documentation
- Comprehensive docstrings

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

MIT

## References

- Signal Temporal Logic (STL): A formal language for specifying properties of continuous-time signals
- Hamilton-Jacobi Reachability: A method for computing reachable sets and value functions
- Value Functions: Numerical representations used in optimal control and reachability analysis
