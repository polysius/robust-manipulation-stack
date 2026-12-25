"""A lazy PRM in joint space (D1, D3).

Roadmap nodes are checked when the roadmap is built. Edges are checked only when
they lie on a candidate path, and the answers are cached per collision setup, so
one roadmap serves every map revision and every phase of a pick.
"""

from __future__ import annotations

import heapq
import time
from typing import Protocol

import numpy as np
from scipy.spatial import cKDTree

from robust_manipulation.config import PlannerConfig
from robust_manipulation.data import ConfigurationChecker, PlanResult
from robust_manipulation.planning.samplers import EndBiasSampler, Sampler

# A build that needs more draws than this per wanted node is facing a blocked space.
MAX_DRAWS_PER_NODE = 100


class CountingChecker(ConfigurationChecker, Protocol):
    """A checker that also counts its checks, because planning budgets are counted in them."""

    num_checks: int


class _Budget:
    """What one query has spent since it started."""

    def __init__(self, checker: CountingChecker, config: PlannerConfig) -> None:
        self.checker = checker
        self.max_checks = config.max_collision_checks
        self.max_seconds = config.time_budget
        self.checks_before = checker.num_checks
        self.start_time = time.perf_counter()

    @property
    def checks(self) -> int:
        return self.checker.num_checks - self.checks_before

    @property
    def seconds(self) -> float:
        return time.perf_counter() - self.start_time

    @property
    def exhausted(self) -> bool:
        return self.checks >= self.max_checks or self.seconds >= self.max_seconds


class _QueryGraph:
    """The persistent roadmap plus the nodes that exist for one query.

    Query nodes are numbered after the roadmap nodes, start and goal first.
    Results about them go into throwaway caches, because the next query reuses
    their numbers. Nodes can be added between searches without renumbering, so
    what one search has checked holds for the next.
    """

    def __init__(self, roadmap: LazyPRM, checker: CountingChecker) -> None:
        self.first_query_node = len(roadmap.nodes)
        self.nodes = roadmap.nodes
        self.points = roadmap.scale(self.nodes)
        self.scale = roadmap.scale
        self.roadmap_edges = roadmap.edges
        self.query_edges: dict[int, dict[int, float]] = {}
        self.checker = checker
        self.roadmap_node_valid = roadmap.node_cache.setdefault(checker.cache_key, {})
        self.roadmap_edge_valid = roadmap.edge_cache.setdefault(checker.cache_key, {})
        self.query_node_valid: dict[int, bool] = {}
        self.query_edge_valid: dict[tuple[int, int], bool] = {}
        self.edges_checked = 0
        self.search_iterations = 0

    def add_nodes(self, nodes: np.ndarray) -> None:
        """Append query nodes that are already known to be valid."""
        first_new = len(self.nodes)
        self.nodes = np.concatenate([self.nodes, nodes])
        self.points = np.concatenate([self.points, self.scale(nodes)])
        self.query_node_valid.update(dict.fromkeys(range(first_new, len(self.nodes)), True))

    def add_edge(self, i: int, j: int) -> None:
        length = float(np.linalg.norm(self.points[i] - self.points[j]))
        self.query_edges.setdefault(i, {})[j] = length
        self.query_edges.setdefault(j, {})[i] = length

    def node_cache(self, node: int) -> dict[int, bool]:
        return self.query_node_valid if node >= self.first_query_node else self.roadmap_node_valid

    def edge_cache(self, edge: tuple[int, int]) -> dict[tuple[int, int], bool]:
        """The cache for an edge given as (lower node, higher node)."""
        is_query_edge = edge[1] >= self.first_query_node
        return self.query_edge_valid if is_query_edge else self.roadmap_edge_valid

    def find_valid_path(self, budget: _Budget) -> tuple[list[int] | None, str | None]:
        """Search and check candidate paths from start to goal until one holds.

        Returns the path and None, or None and "no_path" or "budget".
        """
        start = self.first_query_node
        goal = start + 1
        while True:
            self.search_iterations += 1
            path = self.shortest_path(start, goal)
            if path is None:
                return None, "no_path"
            if self.check_path(path, budget):
                return path, None
            if budget.exhausted:
                return None, "budget"

    def shortest_path(self, start: int, goal: int) -> list[int] | None:
        """A* over everything not yet known to be in collision."""
        to_goal = np.linalg.norm(self.points - self.points[goal], axis=1).tolist()
        cost = {start: 0.0}
        parent: dict[int, int] = {}
        frontier = [(to_goal[start], start)]
        expanded = set()
        while frontier:
            _, node = heapq.heappop(frontier)
            if node == goal:
                path = [goal]
                while path[-1] != start:
                    path.append(parent[path[-1]])
                return path[::-1]
            if node in expanded:
                continue
            expanded.add(node)
            for neighbor, length in self._neighbors(node):
                new_cost = cost[node] + length
                if new_cost >= cost.get(neighbor, np.inf):
                    continue
                edge = (min(node, neighbor), max(node, neighbor))
                if self.edge_cache(edge).get(edge) is False:
                    continue
                if self.node_cache(neighbor).get(neighbor) is False:
                    continue
                cost[neighbor] = new_cost
                parent[neighbor] = node
                heapq.heappush(frontier, (new_cost + to_goal[neighbor], neighbor))
        return None

    def check_path(self, path: list[int], budget: _Budget) -> bool:
        """True if every node and edge on the path is valid.

        Stops at the first invalid one, or when the budget runs out. Nodes come
        first: one check can rule out every edge of a node.
        """
        for node in path:
            cache = self.node_cache(node)
            if node not in cache:
                if budget.exhausted:
                    return False
                cache[node] = self.checker.is_valid(self.nodes[node])
            if not cache[node]:
                return False

        for i, j in zip(path, path[1:]):
            edge = (min(i, j), max(i, j))
            cache = self.edge_cache(edge)
            if edge not in cache:
                if budget.exhausted:
                    return False
                self.edges_checked += 1
                cache[edge] = self.checker.is_edge_valid(self.nodes[edge[0]], self.nodes[edge[1]])
            if not cache[edge]:
                return False
        return True

    def _neighbors(self, node: int):
        if node < self.first_query_node:
            yield from self.roadmap_edges[node].items()
        yield from self.query_edges.get(node, {}).items()


class LazyPRM:
    """A probabilistic roadmap whose edges are checked only when a path needs them."""

    def __init__(self, limits: np.ndarray, sampler: Sampler, config: PlannerConfig) -> None:
        self.limits = np.asarray(limits, dtype=float)
        self.sampler = sampler
        self.config = config
        self.rng = np.random.default_rng(config.seed)
        self.nodes = np.empty((0, len(self.limits)))
        self.edges: list[dict[int, float]] = []  # per node: neighbor -> scaled length
        # Lazy results per ConfigurationChecker.cache_key.
        self.node_cache: dict[tuple, dict[int, bool]] = {}
        self.edge_cache: dict[tuple, dict[tuple[int, int], bool]] = {}
        self._tree: cKDTree | None = None

    def scale(self, configurations: np.ndarray) -> np.ndarray:
        """Joint space scaled to [0, 1] by the limits, where distances are measured."""
        lower, upper = self.limits.T
        return (configurations - lower) / (upper - lower)

    def build(self, checker: CountingChecker) -> dict:
        """Sample valid nodes and connect neighbors, without checking any edge."""
        start_time = time.perf_counter()
        checks_before = checker.num_checks
        nodes: list[np.ndarray] = []
        draws = 0
        while len(nodes) < self.config.num_samples:
            if draws >= MAX_DRAWS_PER_NODE * self.config.num_samples:
                raise RuntimeError(f"only {len(nodes)} of {draws} samples were collision free")
            q = self.sampler.propose()
            valid = checker.is_valid(q)
            self.sampler.report(valid)
            draws += 1
            if valid:
                nodes.append(q)

        self.nodes = np.array(nodes)
        points = self.scale(self.nodes)
        self._tree = cKDTree(points)
        self.edges = [{} for _ in nodes]
        for i, j in self._nearest_pairs(self._tree, points):
            length = float(np.linalg.norm(points[i] - points[j]))
            self.edges[i][j] = length
            self.edges[j][i] = length

        self.node_cache = {checker.cache_key: dict.fromkeys(range(len(nodes)), True)}
        self.edge_cache = {}
        return {
            "valid_nodes": len(nodes),
            "draws": draws,
            "collision_checks": checker.num_checks - checks_before,
            "time": time.perf_counter() - start_time,
        }

    def query(self, start: np.ndarray, goal: np.ndarray, checker: CountingChecker) -> PlanResult:
        """Plan from start to goal under the checker's collision setup.

        The roadmap is searched first with only start and goal added. If it has no
        valid route, samples are drawn near both ends, for a narrow passage the
        roadmap missed, and it is searched again (D3). `stats["fallback"]` says
        whether that happened.

        `stats["reason"]` is None on success, and otherwise "start_invalid",
        "goal_invalid", "no_path" (the roadmap is exhausted) or "budget".
        """
        if self._tree is None:
            raise RuntimeError("call build() before query()")
        start = np.asarray(start, dtype=float)
        goal = np.asarray(goal, dtype=float)
        budget = _Budget(checker, self.config)
        stats = {
            "valid_nodes": len(self.nodes),
            "end_bias_nodes": 0,
            "fallback": False,
            "edges_checked": 0,
            "search_iterations": 0,
        }

        def finish(path: np.ndarray | None, reason: str | None) -> PlanResult:
            stats.update(reason=reason, collision_checks=budget.checks, time=budget.seconds)
            return PlanResult(path, stats)

        for name, q in (("start", start), ("goal", goal)):
            if not checker.is_valid(q):
                return finish(None, f"{name}_invalid")

        graph = _QueryGraph(self, checker)
        graph.add_nodes(np.array([start, goal]))
        self._connect_query_nodes(graph)
        path, reason = graph.find_valid_path(budget)

        if reason == "no_path" and self.config.end_bias_share > 0 and not budget.exhausted:
            stats["fallback"] = True
            end_nodes = self._sample_near_ends((start, goal), checker, budget)
            stats["end_bias_nodes"] = len(end_nodes)
            if end_nodes:
                graph.add_nodes(np.array(end_nodes))
                self._connect_query_nodes(graph)
                path, reason = graph.find_valid_path(budget)

        stats["edges_checked"] = graph.edges_checked
        stats["search_iterations"] = graph.search_iterations
        if path is None:
            # The end samples can spend the rest of the budget without finding one
            # valid node; the search then never ran again, and the budget ended it.
            return finish(None, "budget" if budget.exhausted else reason)
        return finish(self._shortcut(graph.nodes[path], checker, budget), None)

    def _sample_near_ends(
        self,
        ends: tuple[np.ndarray, ...],
        checker: CountingChecker,
        budget: _Budget,
    ) -> list[np.ndarray]:
        """The valid ones among the end-bias samples, split evenly between the ends (D3)."""
        draws_per_end = round(self.config.end_bias_share * self.config.num_samples / len(ends))
        nodes = []
        for end in ends:
            sampler = EndBiasSampler(end, self.config.end_bias_sigma, self.limits, self.rng)
            for _ in range(draws_per_end):
                if budget.exhausted:
                    return nodes
                q = sampler.propose()
                valid = checker.is_valid(q)
                sampler.report(valid)
                if valid:
                    nodes.append(q)
        return nodes

    def _connect_query_nodes(self, graph: _QueryGraph) -> None:
        """Join the query's nodes (start and goal first) to the roadmap and to each other.

        Each node gets neighbors from both sets. The samples near an end are so
        dense that the nearest neighbors overall would all be among them, leaving
        start and goal cut off from the roadmap. Connecting again after more nodes
        were added keeps the earlier edges.
        """
        offset = graph.first_query_node
        points = graph.points[offset:]

        _, nearest = self._tree.query(points, k=min(self.config.k_neighbors, offset))
        for index, neighbors in enumerate(nearest.reshape(len(points), -1)):
            for neighbor in neighbors:
                graph.add_edge(offset + index, int(neighbor))
        for i, j in self._nearest_pairs(cKDTree(points), points):
            graph.add_edge(offset + i, offset + j)
        graph.add_edge(offset, offset + 1)  # the straight line is often enough

    def _nearest_pairs(self, tree: cKDTree, points: np.ndarray) -> set[tuple[int, int]]:
        """Each point paired with its k nearest neighbors, every pair once."""
        count = min(self.config.k_neighbors + 1, len(points))  # +1: a point finds itself
        _, nearest = tree.query(points, k=count)
        return {
            (min(i, int(j)), max(i, int(j)))
            for i, neighbors in enumerate(nearest.reshape(len(points), -1))
            for j in neighbors
            if i != j
        }

    def _shortcut(self, path: np.ndarray, checker: CountingChecker, budget: _Budget) -> np.ndarray:
        """Skip waypoints wherever a straight segment is collision free."""
        shortcut = [path[0]]
        current = 0
        while current < len(path) - 1:
            furthest = len(path) - 1
            # The segment to the next waypoint is already known to be valid.
            while furthest > current + 1:
                if not budget.exhausted and checker.is_edge_valid(path[current], path[furthest]):
                    break
                furthest -= 1
            shortcut.append(path[furthest])
            current = furthest
        return np.array(shortcut)
