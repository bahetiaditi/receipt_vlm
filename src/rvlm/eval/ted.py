"""Normalised tree-edit-distance accuracy, following Donut's formulation for CORD.

Donut (Kim et al., 2022) scores a predicted JSON tree against the ground truth as
    max(0, 1 - TED(pred, gt) / TED(empty, gt))
with the Zhang-Shasha tree edit distance, where keys are internal nodes, list items
are "<subtree>" nodes and values are "<leaf>" nodes. Relabelling a leaf costs the
character edit distance between the two values; inserting or deleting a leaf costs
its length; internal nodes cost 1. Dict keys are sorted, list order is kept.

This is our own implementation of that formulation (no extra dependency), written
from the published description; it is cross-checked against the `zss` package in the
test suite when that package is installed. Values are compared raw, as Donut does, so
this metric is stricter than field F1 and comparable in spirit to published numbers.
"""

from __future__ import annotations

from dataclasses import dataclass, field

LEAF = "<leaf>"


@dataclass
class Node:
    label: str
    children: list[Node] = field(default_factory=list)


def build_tree(data, label: str = "<root>") -> Node:
    node = Node(label)
    if isinstance(data, dict):
        for key in sorted(data):
            node.children.append(build_tree(data[key], key))
    elif isinstance(data, list):
        for item in data:
            node.children.append(
                build_tree(item, "<subtree>") if isinstance(item, dict) else Node(LEAF + str(item))
            )
    else:
        node.children.append(Node(LEAF + str(data)))
    return node


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _is_leaf(label: str) -> bool:
    return label.startswith(LEAF)


def insert_remove_cost(node: Node) -> int:
    return len(node.label) - len(LEAF) if _is_leaf(node.label) else 1


def update_cost(a: Node, b: Node) -> int:
    la, lb = _is_leaf(a.label), _is_leaf(b.label)
    if la and lb:
        return levenshtein(a.label[len(LEAF) :], b.label[len(LEAF) :])
    if la != lb:
        leaf = a if la else b
        return 1 + len(leaf.label) - len(LEAF)
    return int(a.label != b.label)


def _postorder(root: Node) -> tuple[list[Node], list[int]]:
    """Nodes in postorder and, per node, the index of its leftmost leaf descendant."""
    nodes: list[Node] = []
    lld: list[int] = []

    def visit(n: Node) -> int:
        first = None
        for c in n.children:
            leftmost = visit(c)
            if first is None:
                first = leftmost
        nodes.append(n)
        idx = len(nodes) - 1
        lld.append(idx if first is None else first)
        return lld[idx]

    visit(root)
    return nodes, lld


def tree_edit_distance(t1: Node, t2: Node) -> int:
    """Zhang-Shasha (1989) with the Donut cost functions above."""
    n1, l1 = _postorder(t1)
    n2, l2 = _postorder(t2)
    # Keyroots: the highest node for each distinct leftmost-leaf index.
    kr1 = sorted({max(i for i in range(len(n1)) if l1[i] == v) for v in set(l1)})
    kr2 = sorted({max(j for j in range(len(n2)) if l2[j] == v) for v in set(l2)})
    td = [[0] * len(n2) for _ in range(len(n1))]

    for i in kr1:
        for j in kr2:
            li, lj = l1[i], l2[j]
            rows, cols = i - li + 2, j - lj + 2
            fd = [[0] * cols for _ in range(rows)]
            for x in range(1, rows):
                fd[x][0] = fd[x - 1][0] + insert_remove_cost(n1[li + x - 1])
            for y in range(1, cols):
                fd[0][y] = fd[0][y - 1] + insert_remove_cost(n2[lj + y - 1])
            for x in range(1, rows):
                for y in range(1, cols):
                    a, b = li + x - 1, lj + y - 1
                    remove = fd[x - 1][y] + insert_remove_cost(n1[a])
                    insert = fd[x][y - 1] + insert_remove_cost(n2[b])
                    if l1[a] == li and l2[b] == lj:
                        fd[x][y] = min(remove, insert, fd[x - 1][y - 1] + update_cost(n1[a], n2[b]))
                        td[a][b] = fd[x][y]
                    else:
                        p, q = l1[a] - li, l2[b] - lj
                        fd[x][y] = min(remove, insert, fd[p][q] + td[a][b])
    return td[-1][-1]


def ted_accuracy(pred: dict | None, gold: dict) -> float:
    """Donut's normalised TED accuracy in [0, 1]; a missing prediction scores 0."""
    gold_tree = build_tree(gold)
    worst = tree_edit_distance(build_tree({}), gold_tree)
    if pred is None or worst == 0:
        return 0.0 if pred is None else float(pred == gold)
    return max(0.0, 1 - tree_edit_distance(build_tree(pred), gold_tree) / worst)
