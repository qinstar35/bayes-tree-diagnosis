"""Estimate a discrete Bayesian network and run variable-elimination inference."""
from collections import Counter, defaultdict
from functools import reduce


def estimate_network(rows, features, labels, alpha=1.0):
    if not rows or not alpha > 0:
        raise ValueError("non-empty training set and positive alpha required")
    totals = Counter(row["label"] for row in rows)
    positive = Counter(
        (row["label"], feature) for row in rows
        for feature in features if row["x"][feature] == 1
    )
    prior = {
        (label,): (totals[label] + alpha) / (len(rows) + alpha * len(labels))
        for label in labels
    }
    network = {"Disease": {"parents": (), "domain": tuple(labels), "cpt": prior}}
    for feature in features:
        cpt = {}
        for label in labels:
            p = (positive[label, feature] + alpha) / (totals[label] + 2 * alpha)
            cpt[label, 0] = 1 - p
            cpt[label, 1] = p
        network[feature] = {"parents": ("Disease",), "domain": (0, 1), "cpt": cpt}
    return network


def restrict(scope, table, evidence):
    fixed = [(i, evidence[key]) for i, key in enumerate(scope) if key in evidence]
    remaining = [i for i, key in enumerate(scope) if key not in evidence]
    return tuple(scope[i] for i in remaining), {
        tuple(values[i] for i in remaining): p
        for values, p in table.items()
        if all(values[i] == value for i, value in fixed)
    }


def multiply(left, right):
    scope_a, table_a = left
    scope_b, table_b = right
    common = [(i, scope_b.index(key)) for i, key in enumerate(scope_a) if key in scope_b]
    extra = [i for i, key in enumerate(scope_b) if key not in scope_a]
    scope = scope_a + tuple(scope_b[i] for i in extra)
    table = {}
    for a, pa in table_a.items():
        for b, pb in table_b.items():
            if all(a[i] == b[j] for i, j in common):
                table[a + tuple(b[i] for i in extra)] = pa * pb
    return scope, table


def sum_out(factor, variable):
    scope, table = factor
    index = scope.index(variable)
    result = defaultdict(float)
    for values, p in table.items():
        result[values[:index] + values[index + 1:]] += p
    return scope[:index] + scope[index + 1:], dict(result)


def infer(network, query, evidence, order=None):
    if query not in network or query in evidence:
        raise ValueError("query variable must exist and be unobserved")
    for key, value in evidence.items():
        if key not in network or value not in network[key]["domain"]:
            raise ValueError(f"illegal evidence: {key}={value}")
    hidden = [key for key in network if key != query and key not in evidence]
    order = hidden if order is None else list(order)
    if len(order) != len(hidden) or set(order) != set(hidden):
        raise ValueError("elimination order must cover all hidden variables")

    factors = [
        restrict(node["parents"] + (key,), node["cpt"], evidence)
        for key, node in network.items()
    ]
    trace = []
    for variable in order:
        bucket = [factor for factor in factors if variable in factor[0]]
        product = reduce(multiply, bucket)
        scope, table = sum_out(product, variable)
        trace.append({
            "variable": variable, "input_scopes": [factor[0] for factor in bucket],
            "product_rows": len(product[1]), "result_scope": scope,
            "result": [{"values": values, "weight": p} for values, p in table.items()],
        })
        factors = [factor for factor in factors if variable not in factor[0]]
        factors.append((scope, table))

    _, final = reduce(multiply, factors)
    normalizer = sum(final.values())
    if normalizer <= 0:
        raise ValueError("evidence joint probability is zero")
    posterior = [(value, final.get((value,), 0) / normalizer) for value in network[query]["domain"]]
    return sorted(posterior, key=lambda item: -item[1]), normalizer, trace
