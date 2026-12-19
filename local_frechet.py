"""Qiu, Yu and Zhu (JMLR 2024) local-constant forest-weighted Fréchet adapter.

Each tree retains the distinct indices in a size-n bootstrap sample.
At each node, up to five random coordinates each provide a two-means split,
solved exactly in one dimension. The split minimizing total child squared
response distances to child Fréchet means wins, subject to depth 4 and at
least 12 distinct in-bag cases per child. Each tree gives its query leaf
unit mass, uniform over those in-bag cases. The prediction is the Fréchet
mean under the average of the tree weights. See jmlr.org/papers/v25/23-0811.

The Euclidean input is the isometric (mean, standard deviation) Gaussian
Wasserstein representation or the six Log-Cholesky coordinates. Spherical
input consists of unit vectors.
"""
from dataclasses import dataclass
from time import perf_counter

import numpy as np


def _means(y, weights, geometry):
    centers = weights @ y
    if geometry == 'euclidean':
        return centers
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    for _ in range(80):
        cosine = np.clip(centers @ y.T, -1., 1.)
        angle = np.arccos(cosine)
        factor = np.divide(angle, np.sin(angle), out=np.ones_like(angle), where=angle > 1e-8)
        tangent = (weights * factor) @ y
        tangent -= (centers * tangent).sum(axis=1, keepdims=True) * centers
        step = np.linalg.norm(tangent, axis=1, keepdims=True)
        if step.max() < 1e-9:
            return centers
        centers = np.cos(step) * centers + np.sinc(step / np.pi) * tangent
        centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    raise ArithmeticError('Spherical weighted Fréchet mean failed to converge')


def _risk(y, geometry):
    if geometry == 'euclidean':
        return np.square(y - y.mean(axis=0)).sum()
    center = _means(y, np.full((1, len(y)), 1. / len(y)), geometry)[0]
    return np.square(np.arccos(np.clip(y @ center, -1., 1.))).sum()


def _cut(values):
    ordered = np.sort(values)
    ranks = np.flatnonzero(ordered[:-1] < ordered[1:]) + 1
    if not len(ranks):
        return None
    prefix = np.cumsum(ordered - ordered.mean())
    between = (prefix[ranks - 1] ** 2 / ranks
               + (prefix[-1] - prefix[ranks - 1]) ** 2 / (len(values) - ranks))
    rank = ranks[np.argmax(between)]
    return (ordered[:rank].mean() + ordered[rank:].mean()) / 2


@dataclass
class _Split:
    column: int
    cut: float
    left: object
    right: object


def _fit(x, y, geometry, rng):
    def grow(ids, depth):
        if depth == 4 or len(ids) < 24:
            return ids
        best, partition = np.inf, None
        for j in rng.choice(x.shape[1], min(5, x.shape[1]), replace=False):
            cut = _cut(x[ids, j])
            if cut is None:
                continue
            mask = x[ids, j] <= cut
            left, right = ids[mask], ids[~mask]
            if min(len(left), len(right)) < 12:
                continue
            risk = _risk(y[left], geometry) + _risk(y[right], geometry)
            if risk < best:
                best, partition = risk, (j, cut, left, right)
        if partition is None:
            return ids
        j, cut, left, right = partition
        return _Split(j, cut, grow(left, depth + 1), grow(right, depth + 1))

    return [grow(np.unique(rng.integers(len(x), size=len(x))), 0) for _ in range(12)]


def _weights(trees, query, n):
    weights = np.zeros((len(query), n))

    def route(node, rows):
        if isinstance(node, _Split):
            left = query[rows, node.column] <= node.cut
            route(node.left, rows[left])
            route(node.right, rows[~left])
        else:
            weights[np.ix_(rows, node)] += 1. / len(node)

    for tree in trees:
        route(tree, np.arange(len(query)))
    return weights / len(trees)
