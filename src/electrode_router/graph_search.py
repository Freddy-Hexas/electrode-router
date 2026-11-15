"""Nearest-terminal distances with one successor per reachable graph node.

Unlike NetworkX's all-paths result, this tree uses linear storage even for a
long corridor. Complete coordinate paths are reconstructed only when used."""
from heapq import heappop, heappush
from itertools import count
import math


def nearest_terminal_tree(graph, terminals):
    distance = {}
    successor = {}
    terminal_for = {}
    queue = []
    serial = count()
    for node in terminals:
        if node not in graph or node in distance:
            continue
        distance[node] = 0.0
        terminal_for[node] = node
        heappush(queue, (0.0, next(serial), node))
    while queue:
        length, _, node = heappop(queue)
        if length != distance[node]:
            continue
        for neighbor, data in graph[node].items():
            weight = float(data['weight'])
            if not math.isfinite(weight) or weight < 0:
                raise ValueError('Routing weights must be finite and nonnegative')
            candidate = length + weight
            if candidate < distance.get(neighbor, math.inf):
                distance[neighbor] = candidate
                successor[neighbor] = node
                terminal_for[neighbor] = terminal_for[node]
                heappush(queue, (candidate, next(serial), neighbor))
    return distance, successor, terminal_for


def terminal_path(source, successor):
    path = [source]
    while path[-1] in successor:
        path.append(successor[path[-1]])
    return path
