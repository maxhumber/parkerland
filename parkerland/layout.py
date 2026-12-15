"""Solve coordinates from bearings, distances and geographic constraints."""

from collections import defaultdict, deque
import math
import random

DIR_VECTORS: dict[str, tuple[float, float]] = {
    "N": (0.0, -1.0), "NE": (0.70710678, -0.70710678), "E": (1.0, 0.0),
    "SE": (0.70710678, 0.70710678), "S": (0.0, 1.0), "SW": (-0.70710678, 0.70710678),
    "W": (-1.0, 0.0), "NW": (-0.70710678, -0.70710678),
}

SEED = 1
RUNS = 8
STEPS = 520
WARMUP = 120


def apply_pair(gx, gy, i, j, dx, dy):
    gx[i] += dx
    gy[i] += dy
    gx[j] -= dx
    gy[j] -= dy


class Layout:
    def __init__(self, nodes, edges):
        self.ids = [n["id"] for n in nodes]
        self.idx = {nid: i for i, nid in enumerate(self.ids)}
        self.count = len(nodes)
        self.kinds = [n["kind"] for n in nodes]
        self.is_water = [n["terrain"] == "water" for n in nodes]
        self.is_open_sea = [n["kind"] == "open_sea" for n in nodes]
        self.is_island = [n["terrain"] == "island" for n in nodes]
        self.is_port = [n["kind"] == "port" for n in nodes]
        self.is_realm = [n["kind"] == "realm" for n in nodes]
        self.origin = self.choose_origin(nodes)
        self.locate_islands(nodes, edges)
        self.link_neighbors(edges)
        self.collect_constraints(edges)
        self.connect_seas(edges)
        self.constraints = self.distances + [(u, v, kind, None) for u, v, kind in self.relations]
        self.seed_routes()

    def choose_origin(self, nodes):
        candidates = [i for i in range(self.count) if not self.is_water[i]] or list(range(self.count))
        return max(candidates, key=lambda i: (nodes[i]["degree"], nodes[i]["mention_count"], nodes[i]["id"]))

    def locate_islands(self, nodes, edges):
        self.island_host: dict[int, int] = {}
        for edge in edges:
            if edge["relation_type"] != "in_region":
                continue
            u, v = self.idx[edge["source"]], self.idx[edge["target"]]
            for place, island in ((u, v), (v, u)):
                if not self.is_island[island] or place == self.origin:
                    continue
                if self.is_water[place] or self.is_realm[place] or self.is_island[place]:
                    continue
                if nodes[place]["degree"] <= 5:
                    self.island_host[place] = island
        self.on_island = [self.is_island[i] or (i in self.island_host) for i in range(self.count)]
        self.island_root = [i if self.is_island[i] else self.island_host.get(i, -1) for i in range(self.count)]

    def link_neighbors(self, edges):
        graph_neighbors: dict[int, list[int]] = defaultdict(list)
        for e in edges:
            u, v = self.idx[e["source"]], self.idx[e["target"]]
            graph_neighbors[u].append(v)
            graph_neighbors[v].append(u)

        bfs_depth = [math.inf] * self.count
        bfs_depth[self.origin] = 0
        bq = deque([self.origin])
        while bq:
            u = bq.popleft()
            for v in graph_neighbors[u]:
                if bfs_depth[v] == math.inf and not self.is_open_sea[u]:
                    bfs_depth[v] = bfs_depth[u] + 1
                    bq.append(v)
        self.toward_origin = {
            i: [j for j in nbrs if bfs_depth[j] < bfs_depth[i]] or nbrs
            for i, nbrs in graph_neighbors.items()
        }

    def collect_constraints(self, edges):
        pair_vecs: dict[tuple[int, int], list[float]] = defaultdict(lambda: [0.0, 0.0])
        self.in_region_pairs: set[tuple[int, int]] = set()
        self.distances, self.relations, self.water_lanes = [], [], []
        self.linked_sea: dict[int, list[int]] = defaultdict(list)
        ocean_nodes, local_land_nodes = set(), set()
        for e in edges:
            ui, vi = self.idx[e["source"]], self.idx[e["target"]]
            rt = e["relation_type"]
            via = self.idx.get(e.get("via_water"))
            if rt == "across_water" and via is not None and self.is_open_sea[via]:
                ocean_nodes.update((ui, vi))
            if rt in ("in_region", "borders", "near", "on_river") or e.get("travel_mode") in {"foot", "horse", "army", "wagon"}:
                local_land_nodes.update((ui, vi))
            island_realm = (self.is_island[ui] and self.is_realm[vi]) or (
                self.is_island[vi] and self.is_realm[ui]
            )
            if rt == "in_region" and not island_realm:
                self.in_region_pairs.add((min(ui, vi), max(ui, vi)))
            if rt in ("on_coast_of", "island_in") and (self.is_water[ui] ^ self.is_water[vi]):
                wi, li = (ui, vi) if self.is_water[ui] else (vi, ui)
                if self.kinds[wi] != "lake":
                    self.linked_sea[li].append(wi)
            if dvec := DIR_VECTORS.get(e.get("direction") or ""):
                a, b, sgn = (ui, vi, 1.0) if ui < vi else (vi, ui, -1.0)
                pair_vecs[a, b][0] += sgn * dvec[0]
                pair_vecs[a, b][1] += sgn * dvec[1]
            self.add_distance(e, ui, vi, rt, via)
            if via is not None and self.is_water[via]:
                lane = (min(ui, vi), max(ui, vi), via)
                if lane not in self.water_lanes:
                    self.water_lanes.append(lane)

        self.remote_ocean_nodes = {i for i in ocean_nodes - local_land_nodes if not self.is_water[i] and not self.is_island[i]}
        self.bearings = [
            (u, v, x / length, y / length, min(2.5, 0.8 + 0.4 * length))
            for (u, v), (x, y) in pair_vecs.items() if (length := math.hypot(x, y)) > 0.35
        ]

    def connect_seas(self, edges):
        self.sea_indices = [i for i in range(self.count) if self.is_water[i] and self.kinds[i] != "lake"]
        sea_set = set(self.sea_indices)
        pairs = set()
        for e in edges:
            u, v = self.idx[e["source"]], self.idx[e["target"]]
            if u in sea_set and v in sea_set and u != v:
                pairs.add((min(u, v), max(u, v)))
        self.sea_chain_pairs = sorted(pairs)

    def add_distance(self, edge, u, v, relation, via):
        if edge.get("to_border"):
            # A border distance constrains proximity, not the location of a realm's center.
            self.relations.append((u, v, "in_region"))
        elif edge.get("km"):
            length = min(460.0, 56.0 + 0.165 * min(edge["km"], 2600.0))
            rough = (edge.get("distance_raw") or "").lower().startswith(("about", "roughly", "maybe"))
            self.distances.append((u, v, length, 0.08 if rough else 0.15))
        elif relation == "across_water" and via is not None and self.is_open_sea[via]:
            self.relations.append((u, v, "across_ocean"))
        elif relation == "across_water" and edge.get("direction"):
            self.relations.append((u, v, "across_water_dir"))
        else:
            self.relations.append((u, v, relation))

    def seed_routes(self):
        self.adj: dict[int, list[tuple[int, float, float, float]]] = defaultdict(list)
        for ui, vi, tvx, tvy, _ in self.bearings:
            self.adj[ui].append((vi, tvx, tvy, 160.0))
            self.adj[vi].append((ui, -tvx, -tvy, 160.0))
        for u, v, target, strength in self.constraints:
            if strength is None:
                target = 20.0 if target == "in_region" else 145.0
            self.adj[u].append((v, 0.0, 0.0, target))
            self.adj[v].append((u, 0.0, 0.0, target))

    def initial_positions(self, seed):
        rng = random.Random(seed)
        xs, ys, placed = [0.0] * self.count, [0.0] * self.count, [False] * self.count
        placed[self.origin] = True
        q = deque([self.origin])
        while q:
            u = q.popleft()
            for v, tvx, tvy, step_d in self.adj[u]:
                if placed[v]:
                    continue
                if tvx or tvy:
                    xs[v] = xs[u] + tvx * step_d + rng.uniform(-25, 25)
                    ys[v] = ys[u] + tvy * step_d + rng.uniform(-25, 25)
                else:
                    ang = rng.uniform(0, math.tau)
                    xs[v], ys[v] = xs[u] + math.cos(ang) * step_d, ys[u] + math.sin(ang) * step_d
                placed[v] = True
                q.append(v)
        return xs, ys

    def align_bearings(self, xs, ys, gx, gy, ramp):
        loss = 0.0
        for ui, vi, tvx, tvy, w_b in self.bearings:
            dx, dy = xs[vi] - xs[ui], ys[vi] - ys[ui]
            r = math.sqrt(dx * dx + dy * dy + 1e-4)
            ux, uy = dx / r, dy / r
            dot = ux * tvx + uy * tvy
            err = 1.0 - dot
            hub = math.sqrt(err * err + 0.0016)
            w = (36.0 + 100.0 * ramp) * w_b
            loss += w * r * (hub - 0.04)
            d_err = err / hub + (6.0 * (0.961 - dot) * ramp if dot < 0.961 else 0.0)
            px, py = tvx - dot * ux, tvy - dot * uy
            apply_pair(gx, gy, ui, vi, w * d_err * px, w * d_err * py)
            if r < 68.0:
                pen = 68.0 - r
                loss += 0.3 * pen * pen
                apply_pair(gx, gy, ui, vi, 0.6 * pen * ux, 0.6 * pen * uy)
        return loss

    def relation_target(self, ui, vi, rt, r):
        water = self.is_water[ui] or self.is_water[vi]
        island = self.is_island[ui] or self.is_island[vi]
        if rt == "direction":
            return max(r, 105.0), 0.22
        if rt == "across_ocean":
            return max(r, 380.0), 0.22
        if rt == "across_water_dir":
            return max(r, 205.0 if (self.is_open_sea[ui] or self.is_open_sea[vi]) else 180.0), 0.22
        if rt == "across_water":
            if r < 175.0:
                return 175.0, 0.20
            return (r if water else min(r, 250.0)), 0.05
        if rt in ("in_region", "island_in"):
            if water:
                return 52.0, 0.28
            if island and (self.is_realm[ui] or self.is_realm[vi]):
                return 96.0, 0.22
            if ui in self.island_host or vi in self.island_host:
                return 14.0, 0.65
            return 40.0, 0.85
        if rt == "on_coast_of":
            if island:
                return 60.0, 0.30
            return (88.0 if "lake" in (self.kinds[ui], self.kinds[vi]) else 124.0), 0.28
        if rt == "on_river":
            return 72.0, 0.15
        if rt == "borders":
            return 135.0, 0.35
        return 138.0, 0.08

    def match_relations(self, xs, ys, gx, gy):
        loss = 0.0

        for u, v, target, strength in self.constraints:
            dx, dy = xs[v] - xs[u], ys[v] - ys[u]
            distance = math.sqrt(dx * dx + dy * dy + 1e-4)
            if strength is None:
                target, strength = self.relation_target(u, v, target, distance)
            error = distance - target
            force = strength * error / distance
            apply_pair(gx, gy, v, u, force * dx, force * dy)
            loss += 0.5 * strength * error * error
        return loss

    def center_crossings(self, xs, ys, gx, gy, ramp):
        loss = 0.0
        for ui, vi, wi in self.water_lanes:
            dx, dy = xs[wi] - 0.5 * (xs[ui] + xs[vi]), ys[wi] - 0.5 * (ys[ui] + ys[vi])
            loss += 0.10 * ramp * (dx * dx + dy * dy)
            gx[wi] += 0.20 * ramp * dx
            gy[wi] += 0.20 * ramp * dy
        return loss

    @staticmethod
    def limit_distance(xs, ys, gx, gy, i, j, limit, strength, ramp):
        dx, dy = xs[i] - xs[j], ys[i] - ys[j]
        distance = math.hypot(dx, dy) + 1e-4
        if distance <= limit:
            return 0.0
        penalty = (distance - limit) * strength * ramp
        apply_pair(gx, gy, i, j, penalty * dx / distance, penalty * dy / distance)
        return 0.5 * penalty * (distance - limit)

    def tether_neighbors(self, xs, ys, gx, gy, ramp):
        loss = 0.0
        for i, p_nbrs in self.toward_origin.items():
            if i == self.origin or not p_nbrs:
                continue
            nb = min(p_nbrs, key=lambda j: (xs[j] - xs[i]) ** 2 + (ys[j] - ys[i]) ** 2)
            if self.is_open_sea[i] or self.is_open_sea[nb]:
                max_nb = 250.0
            elif i in self.remote_ocean_nodes or nb in self.remote_ocean_nodes:
                max_nb = 380.0
            else:
                max_nb = 195.0
            loss += self.limit_distance(xs, ys, gx, gy, i, nb, max_nb, 0.30, ramp)
        return loss

    def keep_straits_open(self, xs, ys, gx, gy, ramp):
        loss = 0.0
        for sa, sb in self.sea_chain_pairs:
            loss += self.limit_distance(xs, ys, gx, gy, sb, sa, 205.0, 0.22, ramp)
            mx_s, my_s = 0.5 * (xs[sa] + xs[sb]), 0.5 * (ys[sa] + ys[sb])
            for k_i in range(self.count):
                if self.is_water[k_i] or self.on_island[k_i]:
                    continue
                ddx, ddy = xs[k_i] - mx_s, ys[k_i] - my_s
                sep_s = 112.0 if self.is_port[k_i] else 142.0
                if (d2 := ddx * ddx + ddy * ddy) < sep_s * sep_s:
                    dk = math.sqrt(d2 + 1e-4)
                    pen = sep_s - dk
                    loss += 0.18 * pen * pen
                    f = 0.36 * pen / dk
                    gx[k_i] -= f * ddx
                    gy[k_i] -= f * ddy
        return loss

    def place_coasts(self, xs, ys, gx, gy, ramp):
        loss = 0.0
        if not self.sea_indices:
            return loss
        for i in range(self.count):
            if self.is_island[i]:
                limit, strength = 88.0, 1.25
            elif self.is_port[i] and not self.on_island[i]:
                limit, strength = 126.0, 0.52
            else:
                continue
            seas = self.linked_sea[i] or self.sea_indices
            sea = min(seas, key=lambda j: math.hypot(xs[j] - xs[i], ys[j] - ys[i]))
            dx, dy = xs[i] - xs[sea], ys[i] - ys[sea]
            distance = math.hypot(dx, dy) + 1e-4
            if distance > limit:
                penalty = (distance - limit) * strength * ramp
                loss += 0.5 * penalty * (distance - limit)
                gx[i] += penalty * dx / distance
                gy[i] += penalty * dy / distance
        return loss

    def separation(self, i, j):
        w_rep = 0.25
        if self.island_root[i] >= 0 and self.island_root[i] == self.island_root[j]:
            sep = 10.0
        elif self.island_root[i] >= 0 and self.island_root[j] >= 0:
            sep, w_rep = 82.0, 1.45
        elif (i, j) in self.in_region_pairs:
            sep = 32.0
        elif self.is_water[i] and self.is_water[j]:
            sep, w_rep = 172.0, 0.85
        elif (self.is_water[i] and not self.on_island[j]) or (self.is_water[j] and not self.on_island[i]):
            wi = i if self.is_water[i] else j
            li = j if self.is_water[i] else i
            wk, lk = self.kinds[wi], self.kinds[li]
            if self.is_open_sea[wi] and lk == "realm":
                sep, w_rep = 205.0, 1.15
            elif wk == "lake":
                sep, w_rep = 94.0, 0.60
            elif lk == "port":
                sep, w_rep = 122.0, 1.35
            else:
                sep, w_rep = 164.0, 1.05
        elif (i in self.remote_ocean_nodes) ^ (j in self.remote_ocean_nodes):
            sep, w_rep = 320.0, 0.90
        elif self.on_island[i] ^ self.on_island[j]:
            sep, w_rep = 100.0, 1.10
        elif self.is_realm[i] and self.is_realm[j]:
            sep, w_rep = 120.0, 1.35
        else:
            sep = 58.0
        if i == self.origin or j == self.origin:
            w_rep *= 2.0
        return sep, w_rep

    def separate_places(self, xs, ys, gx, gy):
        loss = 0.0
        for i in range(self.count):
            xi, yi = xs[i], ys[i]
            for j in range(i + 1, self.count):
                dx, dy = xs[j] - xi, ys[j] - yi
                if (d2 := dx * dx + dy * dy) > 330.0 ** 2:
                    continue
                sep, w_rep = self.separation(i, j)
                if d2 < sep * sep:
                    d = math.sqrt(d2 + 1e-4)
                    pen = sep - d
                    loss += w_rep * pen * pen
                    f = 2.0 * w_rep * pen / d
                    apply_pair(gx, gy, i, j, f * dx, f * dy)
        return loss

    def gradients(self, xs, ys, ramp):
        gx, gy = [0.0] * self.count, [0.0] * self.count
        loss = self.align_bearings(xs, ys, gx, gy, ramp)
        loss += self.match_relations(xs, ys, gx, gy)
        loss += self.center_crossings(xs, ys, gx, gy, ramp)
        loss += self.tether_neighbors(xs, ys, gx, gy, ramp)
        loss += self.keep_straits_open(xs, ys, gx, gy, ramp)
        loss += self.place_coasts(xs, ys, gx, gy, ramp)
        loss += self.separate_places(xs, ys, gx, gy)
        for i in range(self.count):
            if i != self.origin:
                gx[i] += 0.0010 * xs[i]
                gy[i] += 0.0010 * ys[i]
        gx[self.origin] = gy[self.origin] = 0.0
        return loss, gx, gy

    def run_once(self, seed):
        xs, ys = self.initial_positions(seed)
        mx, my, vx_s, vy_s = [0.0] * self.count, [0.0] * self.count, [0.0] * self.count, [0.0] * self.count
        for step in range(1, STEPS + 1):
            loss, gx, gy = self.gradients(xs, ys, min(1.0, step / WARMUP))
            lr = 14.0 * (0.5 * (1.0 + math.cos(math.pi * step / STEPS))) + 0.3
            b1c, b2c = 1.0 - 0.88 ** step, 1.0 - 0.99 ** step
            for i in range(self.count):
                if i == self.origin:
                    continue
                mx[i] = 0.88 * mx[i] + 0.12 * gx[i]
                my[i] = 0.88 * my[i] + 0.12 * gy[i]
                vx_s[i] = 0.99 * vx_s[i] + 0.01 * gx[i] * gx[i]
                vy_s[i] = 0.99 * vy_s[i] + 0.01 * gy[i] * gy[i]
                xs[i] -= lr * (mx[i] / b1c) / (math.sqrt(vx_s[i] / b2c) + 1e-8)
                ys[i] -= lr * (my[i] / b1c) / (math.sqrt(vy_s[i] / b2c) + 1e-8)
        return loss, xs, ys

    def solve(self, seed: int = SEED):
        runs = sorted([self.run_once(s) for s in range(seed, seed + RUNS)], key=lambda r: r[0])
        best_loss, best_xs, best_ys = runs[0]
        good = [r for r in runs if r[0] <= best_loss * 1.3 + 25.0] or runs[:3]
        sigmas = {
            self.ids[i]: 0.0 if i == self.origin else round(math.sqrt(
                sum((r[1][i] - best_xs[i]) ** 2 + (r[2][i] - best_ys[i]) ** 2 for r in good) / len(good)
            ), 1) for i in range(self.count)
        }
        return {self.ids[i]: (round(best_xs[i], 1), round(best_ys[i], 1)) for i in range(self.count)}, sigmas
