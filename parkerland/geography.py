"""Generate coastlines, rivers and estimated realm boundaries."""

from collections import Counter, defaultdict, deque
import math

PALETTE = ["#c97a63", "#7d9a78", "#c9a45c", "#7d93a8", "#a87c93", "#b58d67",
           "#6e998c", "#b87676", "#949968", "#8982a6", "#c49272", "#728f9e", "#729f8a"]


def hash_noise(x: float, y: float, seed: int = 7) -> float:
    ix, iy = math.floor(x), math.floor(y)
    fx, fy = x - ix, y - iy
    ux, uy = fx * fx * (3.0 - 2.0 * fx), fy * fy * (3.0 - 2.0 * fy)
    h = lambda a, b: (v := math.sin(a * 127.1 + b * 311.7 + seed * 74.7) * 43758.5453) - math.floor(v)
    a, b, c, d = h(ix, iy), h(ix + 1, iy), h(ix, iy + 1), h(ix + 1, iy + 1)
    return a + (b - a) * ux + (c - a) * uy + (a - b - c + d) * ux * uy


def fbm(x: float, y: float) -> float:
    return 0.55 * hash_noise(x, y, 7) + 0.30 * hash_noise(x * 2.1, y * 2.1, 19) + 0.15 * hash_noise(x * 4.3, y * 4.3, 37)


def chaikin_smooth(poly: list[tuple[float, float]], iterations: int = 2) -> list[tuple[float, float]]:
    pts = poly
    for _ in range(iterations):
        if len(pts) < 4:
            return pts
        nxt = []
        for (x, y), (u, v) in zip(pts, pts[1:] + pts[:1]):
            for t in (0.25, 0.75):
                nxt.append((round((1 - t) * x + t * u, 1), round((1 - t) * y + t * v, 1)))
        pts = nxt
    return pts


def polygon_paths(segments, smooth: int = 0) -> list[str]:
    adj = defaultdict(list)
    for a, b in segments:
        adj[a].append(b)
        adj[b].append(a)
    visited, paths = set(), []
    ek = lambda a, b: (a, b) if a <= b else (b, a)
    for a, b in segments:
        if ek(a, b) in visited:
            continue
        poly, cur = [a, b], b
        visited.add(ek(a, b))
        while (nxt := next((c for c in adj[cur] if ek(cur, c) not in visited), None)) is not None:
            visited.add(ek(cur, nxt))
            poly.append(nxt)
            cur = nxt
            if cur == poly[0]:
                break
        if len(poly) >= (8 if smooth else 4):
            poly = poly[:-1] if poly[0] == poly[-1] else poly
            if smooth > 0:
                area = abs(sum(poly[i][0] * poly[(i + 1) % len(poly)][1] - poly[(i + 1) % len(poly)][0] * poly[i][1]
                               for i in range(len(poly)))) * 0.5
                if area < 500.0:
                    continue
                poly = chaikin_smooth(poly[::2], iterations=smooth)
            paths.append("M " + " ".join(f"{p[0]},{p[1]}" for p in poly) + " Z")
    return paths


def marching_squares_paths(grid: list[list[float]], x0: float, y0: float, step: float, level: float) -> list[str]:
    rows, cols, segments = len(grid), len(grid[0]), []
    TABLE = {1: [(3, 2)], 2: [(2, 1)], 3: [(3, 1)], 4: [(0, 1)], 5: [(3, 0), (2, 1)], 6: [(0, 2)], 7: [(3, 0)],
             8: [(0, 3)], 9: [(0, 2)], 10: [(0, 1), (3, 2)], 11: [(0, 1)], 12: [(1, 3)], 13: [(2, 1)], 14: [(3, 2)]}
    interp = lambda p1, p2, v1, v2: (
        round(p1[0] + (t := max(0.0, min(1.0, (level - v1) / (v2 - v1 + 1e-9)))) * (p2[0] - p1[0]), 1),
        round(p1[1] + t * (p2[1] - p1[1]), 1),
    )
    for r in range(rows - 1):
        for c in range(cols - 1):
            vt, vr, vb, vl = grid[r][c], grid[r][c + 1], grid[r + 1][c + 1], grid[r + 1][c]
            idx = (8 if vt >= level else 0) | (4 if vr >= level else 0) | (2 if vb >= level else 0) | (1 if vl >= level else 0)
            if idx not in (0, 15):
                cx, cy = x0 + c * step, y0 + r * step
                pts = {0: interp((cx, cy), (cx + step, cy), vt, vr), 1: interp((cx + step, cy), (cx + step, cy + step), vr, vb),
                       2: interp((cx, cy + step), (cx + step, cy + step), vl, vb), 3: interp((cx, cy), (cx, cy + step), vt, vl)}
                segments.extend((pts[e1], pts[e2]) for e1, e2 in TABLE[idx])
    return polygon_paths(segments, smooth=2)


def territory_paths(owner, x0, y0, x1, y1):
    rows, cols = len(owner), len(owner[0])
    edges, neighbors = defaultdict(list), defaultdict(set)

    def divide(a, b, left, right):
        if left != right:
            neighbors[a].add(b)
            neighbors[b].add(a)
            for realm in (left, right):
                if realm is not None:
                    edges[realm].append((a, b))

    for r in range(rows + 1):
        for c in range(cols + 1):
            if r < rows:
                divide((c, r), (c, r + 1), owner[r][c - 1] if c else None, owner[r][c] if c < cols else None)
            if c < cols:
                divide((c, r), (c + 1, r), owner[r - 1][c] if r else None, owner[r][c] if r < rows else None)

    points = {(c, r): (x0 + c * (x1 - x0) / cols, y0 + r * (y1 - y0) / rows) for c, r in neighbors}
    for _ in range(14):
        points = {
            (c, r): p if (len(adj := sorted(neighbors[c, r])) != 2 or c in (0, cols) or r in (0, rows))
            else tuple((u + 2 * v + w) / 4 for u, v, w in zip(points[adj[0]], p, points[adj[1]]))
            for (c, r), p in points.items()
        }
    points = {k: (round(x, 1), round(y, 1)) for k, (x, y) in points.items()}
    return {realm: polygon_paths([(points[a], points[b]) for a, b in segs]) for realm, segs in edges.items()}


def contains(point, polygon):
    x, y = point
    inside = False
    for i, (ax, ay) in enumerate(polygon):
        bx, by = polygon[i - 1]
        if (ay > y) != (by > y) and x < (bx - ax) * (y - ay) / (by - ay) + ax:
            inside = not inside
    return inside


def warp(x, y):
    return (
        x + (fbm(x * 0.0065, y * 0.0065) - 0.5) * 75 + (fbm(x * 0.016 + 3.1, y * 0.016 + 1.7) - 0.5) * 28,
        y + (fbm(x * 0.0065 + 11.3, y * 0.0065 + 7.1) - 0.5) * 75 + (fbm(x * 0.016 + 19.4, y * 0.016 + 5.2) - 0.5) * 28,
    )


def warped_grid(bounds, rows, cols):
    x0, y0, x1, y1 = bounds
    dx, dy = (x1 - x0) / cols, (y1 - y0) / rows
    return [[warp(x0 + (c + 0.5) * dx, y0 + (r + 0.5) * dy) for c in range(cols)] for r in range(rows)]


def border_seeds(local, edges, coords, polygon, land_points):
    pairs = {tuple(sorted((e["source"], e["target"]))) for e in edges
             if e["relation_type"] == "borders" and not e.get("contextual")}
    for a, b in sorted(pairs):
        if a not in local or b not in local:
            continue
        ax, ay = coords[a]
        bx, by = coords[b]
        mid = (ax + bx) * 0.5, (ay + by) * 0.5
        if not contains(mid, polygon):
            continue
        half = math.dist((ax, ay), mid)
        if any(other not in (a, b) and math.dist(coords[other], mid) < half * 0.72 for other in local):
            continue
        dx, dy = bx - ax, by - ay
        dist = math.hypot(dx, dy) + 1e-6
        ux, uy = dx / dist, dy / dist
        for name, sgn in ((a, -1.0), (b, 1.0)):
            pt = mid[0] + sgn * ux * 6.0, mid[1] + sgn * uy * 6.0
            yield name, warp(*pt), 0.92


def remove_exclave_specks(owners, bounds, protected_cells):
    rows, cols = len(owners), len(owners[0])
    for _ in range(3):
        visited = [[False] * cols for _ in range(rows)]
        comps_by_realm = defaultdict(list)
        for r in range(rows):
            for c in range(cols):
                if visited[r][c]:
                    continue
                realm = owners[r][c]
                q = deque([(r, c)])
                visited[r][c] = True
                cells = []
                while q:
                    cr, cc = q.popleft()
                    cells.append((cr, cc))
                    for nr, nc in ((cr - 1, cc), (cr + 1, cc), (cr, cc - 1), (cr, cc + 1)):
                        if 0 <= nr < rows and 0 <= nc < cols and not visited[nr][nc] and owners[nr][nc] == realm:
                            visited[nr][nc] = True
                            q.append((nr, nc))
                comps_by_realm[realm].append(cells)
        changed = False
        for realm, comps in comps_by_realm.items():
            if len(comps) <= 1:
                continue
            largest = max(comps, key=len)
            for comp in comps:
                if comp is largest:
                    continue
                if any(cell in protected_cells.get(realm, ()) for cell in comp):
                    continue
                border_neighbors = Counter()
                comp_set = set(comp)
                for cr, cc in comp:
                    for nr, nc in ((cr - 1, cc), (cr + 1, cc), (cr, cc - 1), (cr, cc + 1)):
                        if 0 <= nr < rows and 0 <= nc < cols and (nr, nc) not in comp_set:
                            border_neighbors[owners[nr][nc]] += 1
                if border_neighbors:
                    replacement = border_neighbors.most_common(1)[0][0]
                    for cr, cc in comp:
                        owners[cr][cc] = replacement
                    changed = True
        if not changed:
            break
    return owners


def realm_seeds(local, edges, coords, polygon, land_points):
    yield from border_seeds(local, edges, coords, polygon, land_points)
    members = {name: {name} for name in local}
    for edge in edges:
        if edge["relation_type"] != "in_region" or edge.get("contextual"):
            continue
        place, realm = edge["source"], edge["target"]
        if realm in members and place not in members and contains(coords[place], polygon):
            members[realm].add(place)
    for realm, places in members.items():
        for place in sorted(places):
            yield realm, warp(*coords[place]), 1.0


def island_owner(polygon, coords, edges, realms):
    owners = {
        e["target"] for e in edges
        if e["relation_type"] == "in_region" and not e.get("contextual")
        and e["target"] in realms and contains(coords[e["source"]], polygon)
    }
    return list(owners) if len(owners) == 1 else []


def territories(nodes, land, coords, bounds, rows, cols, edges):
    grid = warped_grid(bounds, rows, cols)
    realms = sorted(n["id"] for n in nodes if n["kind"] == "realm" and n["id"] in coords)
    colors = {name: PALETTE[i % len(PALETTE)] for i, name in enumerate(realms)}
    result = []
    for index, polygon in enumerate(land):
        local = [name for name in realms if contains(coords[name], polygon)]
        if not local:
            local = island_owner(polygon, coords, edges, realms)
        if not local:
            continue
        if len(local) == 1:
            name = local[0]
            x, y, u, v = bounds
            rectangle = f"M {x},{y} {u},{y} {u},{v} {x},{v} Z"
            result.append({"id": name, "land": index, "color": colors[name], "paths": [rectangle]})
            continue
        # Only realms on this landmass compete for its territory.
        x0, y0, x1, y1 = bounds
        dx_g, dy_g = (x1 - x0) / cols, (y1 - y0) / rows
        land_points = [
            (x0 + (c + 0.5) * dx_g, y0 + (r + 0.5) * dy_g)
            for r in range(0, rows, 3)
            for c in range(0, cols, 3)
            if contains((x0 + (c + 0.5) * dx_g, y0 + (r + 0.5) * dy_g), polygon)
        ]
        seeds = list(realm_seeds(local, edges, coords, polygon, land_points))

        def nearest(point):
            return min(seeds, key=lambda seed: math.dist(point, seed[1]) * seed[2])[0]

        owners = [[nearest(point) for point in row] for row in grid]
        protected = defaultdict(set)
        for realm in local:
            px, py = coords[realm]
            pc = max(0, min(cols - 1, int((px - x0) / dx_g)))
            pr = max(0, min(rows - 1, int((py - y0) / dy_g)))
            protected[realm].add((pr, pc))
        for edge in edges:
            if edge["relation_type"] == "in_region" and not edge.get("contextual"):
                place, realm = edge["source"], edge["target"]
                if realm in protected and contains(coords[place], polygon):
                    px, py = coords[place]
                    pc = max(0, min(cols - 1, int((px - x0) / dx_g)))
                    pr = max(0, min(rows - 1, int((py - y0) / dy_g)))
                    protected[realm].add((pr, pc))
        owners = remove_exclave_specks(owners, bounds, protected)
        paths = territory_paths(owners, *bounds)
        for name in local:
            if name in paths:
                result.append({"id": name, "land": index, "color": colors[name], "paths": paths[name]})
    return result


def peninsulas(mainland_nodes, coords):
    inland_xy = [coords[n["id"]] for n in mainland_nodes if n["kind"] != "port"]
    peninsula_segs: list[tuple[float, float, float, float]] = []
    for n in mainland_nodes:
        px, py = coords[n["id"]]
        cands = [q for q in inland_xy if 1.0 < math.hypot(q[0] - px, q[1] - py) < 125.0]
        if cands:
            qx, qy = min(cands, key=lambda q: (q[0] - px) ** 2 + (q[1] - py) ** 2)
            peninsula_segs.append((px, py, qx, qy))
        else:
            peninsula_segs.append((px, py, px, py))
    return peninsula_segs


def mainland_sources(mainland_nodes, coords, non_lake_water):
    land_sources: list[tuple[float, float, float, float]] = []
    mainland_xy = [coords[n["id"]] for n in mainland_nodes]
    for n in mainland_nodes:
        x, y = coords[n["id"]]
        k = n["kind"]
        if k == "port":
            if non_lake_water:
                _, wx_n, wy_n, _ = min(non_lake_water, key=lambda w: math.hypot(w[1] - x, w[2] - y))
                dx, dy = x - wx_n, y - wy_n
                m = math.hypot(dx, dy) + 1e-6
                land_sources.append((x + 34.0 * dx / m, y + 34.0 * dy / m, 92.0, 0.88))
            land_sources.append((x, y, 36.0, 0.62))
        elif k == "realm":
            land_sources.append((x, y, 144.0, 1.20))
            # Give isolated outer landmasses organic continental shoulders away from nearest sea
            if sum(1 for ox, oy in mainland_xy if 1.0 < math.hypot(ox - x, oy - y) < 230.0) < 2:
                if non_lake_water:
                    _, wx_n, wy_n, _ = min(non_lake_water, key=lambda w: math.hypot(w[1] - x, w[2] - y))
                    dx, dy = x - wx_n, y - wy_n
                    m = math.hypot(dx, dy) + 1e-6
                    ux, uy = dx / m, dy / m
                else:
                    ux, uy = -1.0, 0.0
                land_sources.append((x + 35.0 * ux - 95.0 * uy, y + 35.0 * uy + 95.0 * ux, 115.0, 0.74))
                land_sources.append((x + 35.0 * ux + 95.0 * uy, y + 35.0 * uy - 95.0 * ux, 118.0, 0.74))
        elif k == "mountain":
            land_sources.append((x, y, 108.0, 1.08))
        else:
            land_sources.append((x, y, 100.0, 0.94))
    return land_sources


def sea_sources(water_pts, non_lake_water, land_sources, mainland_xy, edges):
    water_sources: list[tuple[float, float, float, float]] = []
    water_edges = {
        tuple(sorted((e["source"], e["target"])))
        for e in edges
    }
    for nid, wx, wy, kind in water_pts:
        if kind == "lake":
            water_sources.append((wx, wy, 48.0, 1.88))
            for a_i in range(12):
                ang = a_i * math.tau / 12.0
                rx_l, ry_l = wx + math.cos(ang) * 96.0, wy + math.sin(ang) * 90.0
                if all(math.hypot(rx_l - ox, ry_l - oy) > 70.0 for _, ox, oy, _ in water_pts):
                    land_sources.append((rx_l, ry_l, 78.0, 0.96))
        elif kind == "open_sea":
            water_sources.append((wx, wy, 112.0, 1.88))
            # Extend open seas along the axis with clearest water on both sides
            best_ang = max(
                (i * math.pi / 18.0 for i in range(18)),
                key=lambda a: min(
                    (math.hypot(wx + sgn * math.cos(a) * d - lx, wy + sgn * math.sin(a) * d - ly)
                     for sgn in (-1.0, 1.0) for d in (120.0, 220.0) for lx, ly in mainland_xy),
                    default=999.0,
                ),
            )
            for sgn in (-1.0, 1.0):
                for d, rad, wt in ((130.0, 104.0, 1.68), (245.0, 108.0, 1.54)):
                    px, py = wx + sgn * math.cos(best_ang) * d, wy + sgn * math.sin(best_ang) * d
                    if all(math.hypot(px - lx, py - ly) > 105.0 for lx, ly in mainland_xy):
                        water_sources.append((px, py, rad, wt))
        else:
            water_sources.append((wx, wy, 105.0, 1.86))

    # Connect adjacent seas smoothly across straits so sea corridors stay navigable
    for i, (id_a, ax, ay, ka) in enumerate(non_lake_water):
        for id_b, bx_w, by_w, kb in non_lake_water[i + 1:]:
            if math.hypot(ax - bx_w, ay - by_w) < 265.0 or tuple(sorted((id_a, id_b))) in water_edges:
                water_sources.append(((ax + bx_w) * 0.5, (ay + by_w) * 0.5, 82.0, 1.68))
    return water_sources


def peninsula_distance_squared(gx, gy, peninsula_segs):
    d2_pen = 1e9
    for ax, ay, bx_p, by_p in peninsula_segs:
        vx_p, vy_p = bx_p - ax, by_p - ay
        l2 = vx_p * vx_p + vy_p * vy_p
        t_p = 0.0 if l2 < 1e-6 else max(0.0, min(1.0, ((gx - ax) * vx_p + (gy - ay) * vy_p) / l2))
        d2_cur = (gx - (ax + t_p * vx_p)) ** 2 + (gy - (ay + t_p * vy_p)) ** 2
        if d2_cur < d2_pen:
            d2_pen = d2_cur
    return d2_pen


def island_elevation(gx, gy, island_coords, d2_pen, elev, noise):
    if island_coords:
        d_isl = math.sqrt(min((gx - ix) ** 2 + (gy - iy) ** 2 for ix, iy in island_coords))
        if d_isl < 18.0:
            elev = max(elev, 0.25 + 0.64 * math.exp(-(d_isl ** 2) / (2.0 * 11.2 ** 2)) + noise * 0.15)
        elif d_isl < 36.0 and d2_pen > 20.0 ** 2:
            t_strait = math.sin(math.pi * (d_isl - 18.0) / 18.0)
            elev = min(elev, 0.36 - 0.18 * t_strait)
    return elev


def elevation(gx, gy, land_sources, water_sources, peninsula_segs, island_coords):
    wx = gx + (fbm(gx * 0.0055, gy * 0.0055) - 0.5) * 46.0
    wy = gy + (fbm(gx * 0.0055 + 9.4, gy * 0.0055 + 3.7) - 0.5) * 46.0
    noise = (fbm(gx * 0.011, gy * 0.011) - 0.5) * 0.18

    raw_land = 0.0
    for lx, ly, rad, w in land_sources:
        if (d2 := (wx - lx) ** 2 + (wy - ly) ** 2) < (rad * 2.5) ** 2:
            raw_land += w * math.exp(-d2 / (2.0 * rad * rad))
    land_val = 1.40 * (1.0 - math.exp(-raw_land / 1.02))

    raw_water = 0.0
    for sx, sy, srad, sw in water_sources:
        if (d2 := (wx - sx) ** 2 + (wy - sy) ** 2) < (srad * 2.2) ** 2:
            raw_water += sw * math.exp(-d2 / (2.0 * srad * srad))
    water_val = 1.32 * (1.0 - math.exp(-raw_water / 1.08))

    elev = land_val - water_val + noise
    d2_pen = peninsula_distance_squared(gx, gy, peninsula_segs)
    if d2_pen < 40.0 ** 2:
        elev = max(elev, 0.36 + 0.36 * math.exp(-d2_pen / (2.0 * 15.5 ** 2)) + noise * 0.12)
    return island_elevation(gx, gy, island_coords, d2_pen, elev, noise)


def elevation_grid(bounds, rows, cols, step, mainland, islands, water, coords, edges):
    x0, y0, _, _ = bounds
    seas = [point for point in water if point[3] != "lake"]
    mainland_xy = [coords[n["id"]] for n in mainland]
    land_sources = mainland_sources(mainland, coords, seas)
    water_sources = sea_sources(water, seas, land_sources, mainland_xy, edges)
    segments = peninsulas(mainland, coords)
    grid = [[-1.0] * cols for _ in range(rows)]
    for r in range(3, rows - 3):
        for c in range(3, cols - 3):
            grid[r][c] = elevation(x0 + c * step, y0 + r * step, land_sources, water_sources,
                                   segments, islands)
    for x, y in mainland_xy + islands:
        col, row = int((x - x0) / step), int((y - y0) / step)
        for r in range(max(3, row), min(rows - 3, row + 2)):
            for c in range(max(3, col), min(cols - 3, col + 2)):
                grid[r][c] = max(grid[r][c], 0.56)
    for _, x, y, kind in water:
        col, row = int((x - x0) / step), int((y - y0) / step)
        radius = math.ceil(52 / step) if kind == "lake" else 1
        for r in range(max(3, row - radius), min(rows - 3, row + radius + 2)):
            for c in range(max(3, col - radius), min(cols - 3, col + radius + 2)):
                point = x0 + c * step, y0 + r * step
                d = math.dist(point, (x, y))
                if kind != "lake" or d < 22:
                    grid[r][c] = min(grid[r][c], 0.15)
                elif 26 <= d <= 52 and all(math.dist(point, (sx, sy)) > 40 for _, sx, sy, _ in seas):
                    grid[r][c] = max(grid[r][c], 0.56)
    return grid


def rivers(nodes, coords, land, edges):
    shore = [point for polygon in land for point in polygon]
    ports = {n["id"] for n in nodes if n["kind"] == "port"}
    rivers = []
    for n in nodes:
        if n["terrain"] != "river" or not shore:
            continue
        sx, sy = coords[n["id"]]
        outlets = [coords[e["source"]] for e in edges if e["target"] == n["id"]
                   and e["relation_type"] == "on_river" and e["source"] in ports and not e.get("contextual")]
        destination = min(outlets, key=lambda p: math.dist((sx, sy), p), default=(sx, sy))
        mouth = min(shore, key=lambda p: math.dist(destination, p))
        dx, dy = mouth[0] - sx, mouth[1] - sy
        if (length := math.hypot(dx, dy)) < 8.0:
            continue
        steps_r = max(2, math.ceil(length / 10))
        pts = [(sx, sy)]
        for i in range(1, steps_r):
            t = i / steps_r
            wave = math.sin(i * 0.85 + sx) + 0.4 * math.sin(i * 1.6 + sy)
            offset = min(8.0, length * 0.08) * math.sin(math.pi * t) * wave / length
            pts.append((round(sx + dx * t - dy * offset, 1), round(sy + dy * t + dx * offset, 1)))
        pts.append(mouth)
        rivers.append({"id": n["id"], "name": n["name"], "points": pts})
    return rivers


def faces_sea(point, sea, coast):
    distance = math.dist(point, sea)
    if not distance:
        return False
    x, y = point
    dx, dy = (sea[0] - x) / distance, (sea[1] - y) / distance
    return all(not contains((x + dx * d, y + dy * d), coast) for d in (8, 20))


def port_position(port, coast, references, seas):

    def cost(point):
        # Avoid shortening measured journeys just to reach the nearest shore.
        changes = [abs(math.dist(ref, point) - math.dist(ref, port)) for ref in references]
        return math.dist(port, point) + max(changes, default=0)

    best = None
    for x, y in sorted(coast, key=cost):
        distance = math.dist(port, (x, y))
        dx, dy = port[0] - x, port[1] - y
        ratio = 2.0 / max(2.0, distance)
        point = round(x + ratio * dx, 1), round(y + ratio * dy, 1)
        if not contains(point, coast):
            continue
        if best is None:
            best = point
        if distance > 100:
            break
        nearest = min(coast, key=lambda c: math.dist(c, point))
        if all(faces_sea(nearest, sea, coast) for sea in seas):
            return point
    return best or port


def place_ports(nodes, solved, land, edges):
    coords = solved.copy()
    for node in nodes:
        if node["kind"] != "port":
            continue
        name = node["id"]
        port = coords[name]
        coast = next(poly for poly in land if contains(port, poly))
        references = []
        seas = []
        for edge in edges:
            if edge["source"] == name and edge["relation_type"] == "on_coast_of":
                seas.append(solved[edge["target"]])
            if edge.get("km") and name in (edge["source"], edge["target"]):
                other = edge["source"] if edge["target"] == name else edge["target"]
                references.append(solved[other])
        coords[name] = port_position(port, coast, references, seas)
    return coords


def highlands(mainland, coords):
    ports = [coords[n["id"]] for n in mainland if n["kind"] == "port"]
    peaks = []
    for node in mainland:
        if node["kind"] != "mountain":
            continue
        peak = coords[node["id"]]
        radius = min([78.0] + [math.dist(peak, port) - 42 for port in ports])
        if radius > 0:
            peaks.append((*peak, round(radius, 1)))
    return peaks


LAND_MODES = {"foot", "horse", "army", "wagon"}


def coastlines(grid, x0, y0, step):
    paths = marching_squares_paths(grid, x0, y0, step, level=0.44)
    polygons = [[tuple(map(float, p.split(","))) for p in path.split()[1:-1]] for path in paths]
    return paths, polygons


def land_link(first, last, a, b, protected):
    # Find the shortest detour that leaves space for named waters and island channels.
    best = math.inf
    link = None
    for left in first[::4]:
        for right in last[::4]:
            length = math.dist(a, left) + math.dist(left, right) + math.dist(right, b)
            if length >= best or math.dist(left, right) > 200:
                continue
            segment = [(*left, *right)]
            if all(peninsula_distance_squared(x, y, segment) > 55 ** 2 for x, y in protected):
                link, best = segment, length
    return link


def connect_routes(grid, x0, y0, step, coords, edges, islands, water, coast):
    paths, land = coast
    protected = islands + [(x, y) for _, x, y, _ in water]
    for edge in edges:
        if edge.get("travel_mode") not in LAND_MODES or edge.get("contextual"):
            continue
        a, b = coords[edge["source"]], coords[edge["target"]]
        first = next((p for p in land if contains(a, p)), None)
        last = next((p for p in land if contains(b, p)), None)
        if not first or not last or first is last or a in islands or b in islands:
            continue
        segment = land_link(first, last, a, b, protected)
        if not segment:
            continue
        for row, values in enumerate(grid):
            for col, value in enumerate(values):
                distance = peninsula_distance_squared(x0 + col * step, y0 + row * step, segment)
                if distance < 21 ** 2:
                    values[col] = max(value, 0.78)
        paths, land = coastlines(grid, x0, y0, step)
    return paths, land


def open_seas_to_ocean(grid, bounds, step, water, mainland_xy, islands):
    x0, y0, x1, y1 = bounds
    rows, cols = len(grid), len(grid[0])
    paths, land = coastlines(grid, x0, y0, step)
    protected = mainland_xy + islands + [(wx, wy) for _, wx, wy, wk in water if wk == "lake"]
    for _, wx, wy, kind in water:
        if kind == "lake":
            continue
        if not any(contains((wx, wy), poly) for poly in land):
            continue
        # Carve a narrow sea channel along the clearest ray to the outer ocean.
        max_len = math.hypot(x1 - x0, y1 - y0)
        best_seg = None
        best_score = -1.0
        for i in range(36):
            ang = i * math.tau / 36.0
            dx, dy = math.cos(ang), math.sin(ang)
            end = (wx + dx * max_len, wy + dy * max_len)
            # Clip ray to the outer ocean boundary (first point outside all land polygons)
            for dist in range(40, int(max_len), 20):
                px, py = wx + dx * dist, wy + dy * dist
                if px <= x0 + step * 4 or px >= x1 - step * 4 or py <= y0 + step * 4 or py >= y1 - step * 4 or not any(contains((px, py), p) for p in land):
                    end = (px, py)
                    break
            seg = [(wx, wy, end[0], end[1])]
            clearance = min((math.sqrt(peninsula_distance_squared(lx, ly, seg)) for lx, ly in protected), default=999.0)
            score = clearance - 0.04 * math.dist((wx, wy), end)
            if score > best_score:
                best_score, best_seg = score, seg
        if best_seg:
            for r in range(3, rows - 3):
                gy = y0 + r * step
                for c in range(3, cols - 3):
                    gx = x0 + c * step
                    if peninsula_distance_squared(gx, gy, best_seg) < 28.0 ** 2:
                        if all(math.hypot(gx - lx, gy - ly) > 18.0 for lx, ly in protected):
                            grid[r][c] = min(grid[r][c], 0.15)
            paths, land = coastlines(grid, x0, y0, step)
    return paths, land


def fill_inland_depressions(grid, x0, y0, step, water, level=0.44):
    rows, cols = len(grid), len(grid[0])
    ocean = [[False] * cols for _ in range(rows)]
    q = deque()
    for r in range(rows):
        for c in (0, cols - 1):
            if grid[r][c] < level and not ocean[r][c]:
                ocean[r][c] = True
                q.append((r, c))
    for c in range(cols):
        for r in (0, rows - 1):
            if grid[r][c] < level and not ocean[r][c]:
                ocean[r][c] = True
                q.append((r, c))
    while q:
        r, c = q.popleft()
        for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if 0 <= nr < rows and 0 <= nc < cols and not ocean[nr][nc] and grid[nr][nc] < level:
                ocean[nr][nc] = True
                q.append((nr, nc))

    lakes = [(wx, wy) for _, wx, wy, kind in water if kind == "lake"]
    visited = [[False] * cols for _ in range(rows)]
    for r in range(rows):
        for c in range(cols):
            if ocean[r][c] or visited[r][c] or grid[r][c] >= level:
                continue
            comp = []
            cq = deque([(r, c)])
            visited[r][c] = True
            while cq:
                cr, cc = cq.popleft()
                comp.append((cr, cc))
                for nr, nc in ((cr - 1, cc), (cr + 1, cc), (cr, cc - 1), (cr, cc + 1)):
                    if 0 <= nr < rows and 0 <= nc < cols and not ocean[nr][nc] and not visited[nr][nc] and grid[nr][nc] < level:
                        visited[nr][nc] = True
                        cq.append((nr, nc))
            has_lake = any(
                math.hypot(x0 + cc * step - lx, y0 + cr * step - ly) <= step * 2.5
                for cr, cc in comp for lx, ly in lakes
            )
            if not has_lake:
                for cr, cc in comp:
                    for nr in range(max(0, cr - 1), min(rows, cr + 2)):
                        for nc in range(max(0, cc - 1), min(cols, cc + 2)):
                            if not ocean[nr][nc]:
                                grid[nr][nc] = max(grid[nr][nc], 0.56)


def generate_geography(nodes, coords, island_ids, edges):
    xs, ys = zip(*coords.values())
    x0, x1 = float(math.floor(min(xs) - 340.0)), float(math.ceil(max(xs) + 340.0))
    y0, y1 = float(math.floor(min(ys) - 320.0)), float(math.ceil(max(ys) + 320.0))
    step = max(7.5, (x1 - x0) / 245.0)
    cols, rows = int((x1 - x0) / step) + 2, int((y1 - y0) / step) + 2
    bounds = x0, y0, x1, y1
    islands = [coords[name] for name in island_ids]
    water = [(n["id"], *coords[n["id"]], n["kind"]) for n in nodes if n["terrain"] == "water"]
    mainland = [n for n in nodes if n["terrain"] != "water" and n["id"] not in island_ids]
    grid = elevation_grid(bounds, rows, cols, step, mainland, islands, water, coords, edges)
    coast = open_seas_to_ocean(grid, bounds, step, water, [coords[n["id"]] for n in mainland], islands)
    land_paths, land = connect_routes(grid, x0, y0, step, coords, edges, islands, water, coast)
    fill_inland_depressions(grid, x0, y0, step, water)
    land_paths, land = coastlines(grid, x0, y0, step)
    coords = place_ports(nodes, coords, land, edges)
    return coords, {
        "land_paths": land_paths,
        "shelf_paths": marching_squares_paths(grid, x0, y0, step, level=0.26),
        "highlands": highlands(mainland, coords),
        "territories": territories(nodes, land, coords, bounds, rows, cols, edges),
        "rivers": rivers(nodes, coords, land, edges),
        "bounds": [x0, y0, x1 - x0, y1 - y0],
    }
