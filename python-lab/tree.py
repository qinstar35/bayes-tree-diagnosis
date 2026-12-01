"""Hand-written ID3: information gain, pre-pruning, prediction and rules."""
from collections import Counter, defaultdict
from math import log2


def entropy(rows):
    counts = Counter(row["label"] for row in rows)
    proportions = (count / len(rows) for count in counts.values())
    return -sum(p * log2(p) for p in proportions)


def score_split(rows, feature):
    groups = defaultdict(list)
    for row in rows:
        groups[row["x"][feature]].append(row)
    remaining = sum(len(group) / len(rows) * entropy(group) for group in groups.values())
    return entropy(rows) - remaining, dict(groups)


def build_tree(rows, features, max_depth=4, min_leaf=8):
    if not rows or min_leaf < 1 or (max_depth is not None and max_depth < 0):
        raise ValueError("invalid training set, depth or min_leaf")

    def grow(subset, available, depth):
        counts = Counter(row["label"] for row in subset)
        label = min(counts, key=lambda key: (-counts[key], key))
        node = {"label": label, "counts": dict(counts), "n": len(subset)}
        if len(counts) == 1 or (max_depth is not None and depth >= max_depth):
            return node
        best_gain = 1e-9
        best = None
        for feature in available:
            gain, groups = score_split(subset, feature)
            if len(groups) > 1 and min(map(len, groups.values())) >= min_leaf and gain > best_gain:
                best_gain = gain
                best = feature, groups
        if best is None:
            return node
        feature, groups = best
        remaining = [key for key in available if key != feature]
        node.update(
            feature=feature, gain=best_gain,
            children={value: grow(group, remaining, depth + 1) for value, group in groups.items()},
        )
        return node

    return grow(rows, list(features), 0)


def predict(node, evidence):
    path = []
    while "children" in node:
        feature = node["feature"]
        value = evidence.get(feature)
        child = node["children"].get(value)
        path.append({"feature": feature, "value": value, "fallback": child is None})
        if child is None:
            break
        node = child
    return {
        "label": node["label"], "path": path, "counts": node["counts"],
        "n": node["n"], "confidence": node["counts"][node["label"]] / node["n"],
        "fallback": bool(path and path[-1]["fallback"]),
    }


def rules(node, conditions=()):
    if "children" not in node:
        return [{
            "conditions": conditions, "label": node["label"], "n": node["n"],
            "confidence": node["counts"][node["label"]] / node["n"],
        }]
    return [
        rule for value, child in node["children"].items()
        for rule in rules(child, conditions + ((node["feature"], value),))
    ]


def tree_size(node):
    if "children" not in node:
        return {"nodes": 1, "leaves": 1, "depth": 0}
    children = [tree_size(child) for child in node["children"].values()]
    return {
        "nodes": 1 + sum(child["nodes"] for child in children),
        "leaves": sum(child["leaves"] for child in children),
        "depth": 1 + max(child["depth"] for child in children),
    }
