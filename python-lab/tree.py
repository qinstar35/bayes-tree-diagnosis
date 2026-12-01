"""手写 ID3：信息增益、预剪枝、预测与规则提取。"""
from collections import Counter, defaultdict
from math import log2


def entropy(rows):
    counts = Counter(row["label"] for row in rows)
    # 只遍历出现过的类别，因此不会计算 log₂(0)。
    proportions = (count / len(rows) for count in counts.values())
    return -sum(p * log2(p) for p in proportions)


def score_split(rows, feature):
    groups = defaultdict(list)
    for row in rows:
        groups[row["x"][feature]].append(row)
    # 分裂后先用各组样本占比给熵加权，再用原熵减掉加权熵，得到信息增益。
    remaining = sum(len(group) / len(rows) * entropy(group) for group in groups.values())
    return entropy(rows) - remaining, dict(groups)


# 根节点的深度是 0。max_depth=None 表示不设深度上限。
# min_leaf 是每个候选子集都必须满足的训练样本数门槛。
def build_tree(rows, features, max_depth=4, min_leaf=8):
    if not rows or min_leaf < 1 or (max_depth is not None and max_depth < 0):
        raise ValueError("检查训练集、深度和最小叶样本数")

    def grow(subset, available, depth):
        counts = Counter(row["label"] for row in subset)
        # 内部节点也存多数类，碰到未知值时就用它回退。
        label = min(counts, key=lambda key: (-counts[key], key))
        node = {"label": label, "counts": dict(counts), "n": len(subset)}
        # 标签已纯净，或继续分裂超过深度上限时，将当前节点当作叶子。
        if len(counts) == 1 or (max_depth is not None and depth >= max_depth):
            return node
        # 只接受划出两个及以上子集、所有子集达到 min_leaf 的分裂。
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
        # 缺失特征或未见取值时，停在当前节点并回退到多数类。
        path.append({"feature": feature, "value": value, "fallback": child is None})
        if child is None:
            break
        node = child
    return {
        "label": node["label"], "path": path, "counts": node["counts"],
        "n": node["n"], "confidence": node["counts"][node["label"]] / node["n"],
        "fallback": bool(path and path[-1]["fallback"]),
    }


# 每到一个叶子就输出一条规则；沿边追加条件，用新元组避免分支间污染。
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
