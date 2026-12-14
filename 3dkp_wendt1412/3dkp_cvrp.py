# Multi-truck Profitable VRP with 3D Packing (Gurobi)
# - Depot + first 10 customer locations provided by user
# - Ignore quantity (not used)
# - Trickpack container C = (29,18,12)
# - N = 10 pieces with given dimensions & revenues

from rotation_policy import rotation_policy
import os
from itertools import permutations

from instance_io import DEFAULT_INSTANCE_PATH, load_instance

try:
    import gurobipy as gp
    from gurobipy import GRB
except ImportError:  # Instance generation and metaheuristics do not need Gurobi.
    gp = None
    GRB = None

try:
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
except ImportError:  # Plotting is optional for headless/solver-only use.
    plt = None
    mcolors = None
    Poly3DCollection = None


def _require_matplotlib():
    if plt is None:
        raise RuntimeError("Matplotlib is required only for plotting; install matplotlib to plot solutions.")


# -------------------------
# Orientation helper
# -------------------------
def unique_orientations(l, w, h):
    """Unique permutations of (l,w,h)."""
    return list(dict.fromkeys(permutations([l, w, h], 3)))


# -------------------------
# FIXED instance: first 10 customers + Trickpack container/pieces
# -------------------------
def generate_trickpack_first10_instance(
    m=3,
    gamma=1.0
):
    """Load the bundled Trickpack instance (kept for API compatibility)."""
    return load_instance(DEFAULT_INSTANCE_PATH, m=m, gamma=gamma)


# -------------------------
# Multi-truck model builder
# -------------------------
def build_multi_truck_model(instance, verbose=True, symmetry_breaking=True, allow_rotations=None):
    instance = rotation_policy(instance, allow_rotations)
    if gp is None:
        raise RuntimeError(
            "Gurobi is not installed. Install gurobipy to use the exact model, "
            "or use genetic_algorithm/simulated_annealing/tabu_search from "
            "metaheuristics.py."
        )
    n = instance["n"]
    m = instance["m"]
    coords = instance["coords"]
    vehicles = instance["vehicles"]
    items = instance["items"]
    r = instance["revenues"]
    c = instance["costs"]
    weights = instance.get("weights", {})
    weight_capacity = instance.get("weight_capacity")
    routing_enabled = float(instance.get("gamma", 1.0)) != 0.0

    N = list(range(1, n + 1))
    N0 = [0] + N
    K = list(range(1, m + 1))

    # orientations per item
    R_i = {i: unique_orientations(*items[i]) if instance.get("allow_rotations", True) else [tuple(items[i])] for i in N}

    # big-M per axis
    Mx = max(vehicles[k][0] for k in K)
    My = max(vehicles[k][1] for k in K)
    Mz = max(vehicles[k][2] for k in K)

    model = gp.Model("PVRP_3D_multi_truck")
    if not verbose:
        model.Params.OutputFlag = 0

    # -------------------------
    # Variables
    # -------------------------
    x = model.addVars(
        [(i, j, k) for i in N0 for j in N0 if i != j for k in K],
        vtype=GRB.BINARY, name="x"
    ) if routing_enabled else gp.tupledict()

    y = model.addVars([(i, k) for i in N for k in K], vtype=GRB.BINARY, name="y")
    z = model.addVars(N, vtype=GRB.BINARY, name="z")

    v = model.addVars(K, vtype=GRB.BINARY, name="v") if routing_enabled else gp.tupledict()

    u = (model.addVars([(i, k) for i in N for k in K], lb=0.0, name="u")
         if routing_enabled else gp.tupledict())

    p_x = model.addVars([(i, k) for i in N for k in K], lb=0.0, name="p_x")
    p_y = model.addVars([(i, k) for i in N for k in K], lb=0.0, name="p_y")
    p_z = model.addVars([(i, k) for i in N for k in K], lb=0.0, name="p_z")

    # orientation binaries
    o = {}
    for i in N:
        for k in K:
            for ridx in range(len(R_i[i])):
                o[(i, k, ridx)] = model.addVar(vtype=GRB.BINARY, name=f"o[{i},{k},{ridx}]")
    o = gp.tupledict(o)

    # non-overlap precedence
    a_x = model.addVars([(i, j, k) for i in N for j in N if i != j for k in K],
                        vtype=GRB.BINARY, name="a_x")
    a_y = model.addVars([(i, j, k) for i in N for j in N if i != j for k in K],
                        vtype=GRB.BINARY, name="a_y")
    a_z = model.addVars([(i, j, k) for i in N for j in N if i != j for k in K],
                        vtype=GRB.BINARY, name="a_z")

    # -------------------------
    # Helper expressions
    # -------------------------
    def size_expr(i, k, axis):
        idx = {"x": 0, "y": 1, "z": 2}[axis]
        return gp.quicksum(R_i[i][ridx][idx] * o[(i, k, ridx)] for ridx in range(len(R_i[i])))

    # -------------------------
    # Objective
    # -------------------------
    objective = gp.quicksum(r[i] * z[i] for i in N)
    if routing_enabled:
        objective -= gp.quicksum(c[(i, j)] * x[(i, j, k)]
                                 for i in N0 for j in N0 if i != j for k in K)
    model.setObjective(objective, GRB.MAXIMIZE)

    # -------------------------
    # 1) Customer selection
    # -------------------------
    for i in N:
        model.addConstr(gp.quicksum(y[(i, k)] for k in K) == z[i], name=f"select[{i}]")

    # Optional fourth (weight) dimension, independent of geometric packing.
    if weights and weight_capacity is not None:
        for k in K:
            model.addConstr(
                gp.quicksum(weights[i] * y[(i, k)] for i in N) <= weight_capacity,
                name=f"weight_capacity[{k}]"
            )

    # -------------------------
    # 2) Vehicle routing
    # -------------------------
    for i in N if routing_enabled else []:
        for k in K:
            model.addConstr(
                gp.quicksum(x[(i, j, k)] for j in N0 if j != i) == y[(i, k)],
                name=f"outflow[{i},{k}]"
            )
            model.addConstr(
                gp.quicksum(x[(j, i, k)] for j in N0 if j != i) == y[(i, k)],
                name=f"inflow[{i},{k}]"
            )

            # only assign if vehicle active
            model.addConstr(y[(i, k)] <= v[k], name=f"assign_active[{i},{k}]")

    for k in K if routing_enabled else []:
        model.addConstr(gp.quicksum(x[(0, j, k)] for j in N) == v[k], name=f"depart[{k}]")
        model.addConstr(gp.quicksum(x[(i, 0, k)] for i in N) == v[k], name=f"return[{k}]")

    # Arc–customer linking
    for k in K if routing_enabled else []:
        for i in N0:
            for j in N0:
                if i == j:
                    continue
                if i != 0:
                    model.addConstr(x[(i, j, k)] <= y[(i, k)], name=f"link_i[{i},{j},{k}]")
                if j != 0:
                    model.addConstr(x[(i, j, k)] <= y[(j, k)], name=f"link_j[{i},{j},{k}]")

    # -------------------------
    # 3) MTZ subtour elimination
    # -------------------------
    for i in N if routing_enabled else []:
        for k in K:
            model.addConstr(u[(i, k)] <= n * y[(i, k)], name=f"mtz_ub[{i},{k}]")

    for k in K if routing_enabled else []:
        for i in N:
            for j in N:
                if i == j:
                    continue
                model.addConstr(
                    u[(i, k)] - u[(j, k)] + n * x[(i, j, k)] <= n - 1,
                    name=f"mtz[{i},{j},{k}]"
                )

    # -------------------------
    # 4) 3D Orientation
    # -------------------------
    for i in N:
        for k in K:
            model.addConstr(
                gp.quicksum(o[(i, k, ridx)] for ridx in range(len(R_i[i]))) == y[(i, k)],
                name=f"orient[{i},{k}]"
            )

    # -------------------------
    # 5) Container bounds
    # -------------------------
    for i in N:
        for k in K:
            Lk, Wk, Hk = vehicles[k]
            model.addConstr(p_x[(i, k)] + size_expr(i, k, "x") <= Lk, name=f"bound_x[{i},{k}]")
            model.addConstr(p_y[(i, k)] + size_expr(i, k, "y") <= Wk, name=f"bound_y[{i},{k}]")
            model.addConstr(p_z[(i, k)] + size_expr(i, k, "z") <= Hk, name=f"bound_z[{i},{k}]")

    # -------------------------
    # 6) Tight position upper bounds
    # -------------------------
    for i in N:
        for k in K:
            Lk, Wk, Hk = vehicles[k]
            model.addConstr(p_x[(i, k)] <= Lk - size_expr(i, k, "x"), name=f"pos_ub_x[{i},{k}]")
            model.addConstr(p_y[(i, k)] <= Wk - size_expr(i, k, "y"), name=f"pos_ub_y[{i},{k}]")
            model.addConstr(p_z[(i, k)] <= Hk - size_expr(i, k, "z"), name=f"pos_ub_z[{i},{k}]")

    # -------------------------
    # 7) Non-overlap constraints
    # -------------------------
    # Activation
    for k in K:
        for i in N:
            for j in N:
                if i == j:
                    continue
                model.addConstr(a_x[(i, j, k)] <= y[(i, k)], name=f"act_ax_i[{i},{j},{k}]")
                model.addConstr(a_x[(i, j, k)] <= y[(j, k)], name=f"act_ax_j[{i},{j},{k}]")
                model.addConstr(a_y[(i, j, k)] <= y[(i, k)], name=f"act_ay_i[{i},{j},{k}]")
                model.addConstr(a_y[(i, j, k)] <= y[(j, k)], name=f"act_ay_j[{i},{j},{k}]")
                model.addConstr(a_z[(i, j, k)] <= y[(i, k)], name=f"act_az_i[{i},{j},{k}]")
                model.addConstr(a_z[(i, j, k)] <= y[(j, k)], name=f"act_az_j[{i},{j},{k}]")

    pairs = [(i, j) for i in N for j in N if i < j]

    # Direction exclusivity and separating axis
    for k in K:
        for i, j in pairs:
            model.addConstr(a_x[(i, j, k)] + a_x[(j, i, k)] <= 1, name=f"excl_x[{i},{j},{k}]")
            model.addConstr(a_y[(i, j, k)] + a_y[(j, i, k)] <= 1, name=f"excl_y[{i},{j},{k}]")
            model.addConstr(a_z[(i, j, k)] + a_z[(j, i, k)] <= 1, name=f"excl_z[{i},{j},{k}]")

            model.addConstr(
                a_x[(i, j, k)] + a_x[(j, i, k)]
                + a_y[(i, j, k)] + a_y[(j, i, k)]
                + a_z[(i, j, k)] + a_z[(j, i, k)]
                >= y[(i, k)] + y[(j, k)] - 1,
                name=f"sep_axis[{i},{j},{k}]"
            )

    # Axis-wise non-overlap (ordered)
    for k in K:
        for i in N:
            for j in N:
                if i == j:
                    continue
                model.addConstr(
                    p_x[(i, k)] + size_expr(i, k, "x")
                    <= p_x[(j, k)] + Mx * (1 - a_x[(i, j, k)]),
                    name=f"nox[{i},{j},{k}]"
                )
                model.addConstr(
                    p_y[(i, k)] + size_expr(i, k, "y")
                    <= p_y[(j, k)] + My * (1 - a_y[(i, j, k)]),
                    name=f"noy[{i},{j},{k}]"
                )
                model.addConstr(
                    p_z[(i, k)] + size_expr(i, k, "z")
                    <= p_z[(j, k)] + Mz * (1 - a_z[(i, j, k)]),
                    name=f"noz[{i},{j},{k}]"
                )

    # -------------------------
    # 8) Optional symmetry breaking on vehicles
    # -------------------------
    if routing_enabled and symmetry_breaking and m > 1:
        for k in range(1, m):
            model.addConstr(v[k] >= v[k + 1], name=f"sym[{k}]")

    model.update()

    vars_dict = {
        "x": x, "y": y, "z": z, "v": v, "u": u,
        "p_x": p_x, "p_y": p_y, "p_z": p_z,
        "o": o, "R_i": R_i, "routing_enabled": routing_enabled
    }
    return model, vars_dict


# -------------------------
# Solution extraction
# -------------------------
def extract_packing_solution_by_vehicle(instance, vars_dict):
    n = instance["n"]
    m = instance["m"]
    vehicles = instance["vehicles"]
    items = instance["items"]

    N = list(range(1, n + 1))
    K = list(range(1, m + 1))

    y = vars_dict["y"]
    p_x = vars_dict["p_x"]
    p_y = vars_dict["p_y"]
    p_z = vars_dict["p_z"]
    o = vars_dict["o"]
    R_i = vars_dict["R_i"]

    packed_by_k = {k: [] for k in K}

    for i in N:
        for k in K:
            if y[(i, k)].X > 0.5:
                chosen = None
                for ridx in range(len(R_i[i])):
                    if o[(i, k, ridx)].X > 0.5:
                        chosen = R_i[i][ridx]
                        break
                if chosen is None:
                    chosen = items[i]

                packed_by_k[k].append({
                    "i": i,
                    "pos": (p_x[(i, k)].X, p_y[(i, k)].X, p_z[(i, k)].X),
                    "dims": chosen,
                    "container": vehicles[k]
                })

    return packed_by_k


def extract_routes_by_vehicle(instance, vars_dict):
    n = instance["n"]
    m = instance["m"]
    N0 = list(range(0, n + 1))
    K = list(range(1, m + 1))

    x = vars_dict["x"]
    v = vars_dict["v"]

    routes = {k: [] for k in K}

    if not vars_dict.get("routing_enabled", True):
        y = vars_dict["y"]
        for k in K:
            customers = [i for i in range(1, n + 1) if y[(i, k)].X > 0.5]
            if customers:
                # This is only an assignment display; no routing was optimized.
                routes[k] = [0] + customers + [0]
        return routes

    for k in K:
        if v[k].X < 0.5:
            continue

        arcs = [(i, j) for i in N0 for j in N0 if i != j and x[(i, j, k)].X > 0.5]
        if not arcs:
            continue

        succ = {}
        for i, j in arcs:
            succ[i] = j

        # reconstruct from depot
        route = [0]
        cur = 0
        seen = set([0])
        while cur in succ:
            nxt = succ[cur]
            route.append(nxt)
            cur = nxt
            if cur in seen:
                break
            seen.add(cur)
            if cur == 0:
                break

        routes[k] = route

    return routes


# -------------------------
# Plotting utilities
# -------------------------
def _box_faces(x, y, z, dx, dy, dz):
    p000 = (x,     y,     z)
    p100 = (x+dx,  y,     z)
    p010 = (x,     y+dy,  z)
    p110 = (x+dx,  y+dy,  z)
    p001 = (x,     y,     z+dz)
    p101 = (x+dx,  y,     z+dz)
    p011 = (x,     y+dy,  z+dz)
    p111 = (x+dx,  y+dy,  z+dz)

    return [
        [p000, p100, p110, p010],
        [p001, p101, p111, p011],
        [p000, p100, p101, p001],
        [p010, p110, p111, p011],
        [p000, p010, p011, p001],
        [p100, p110, p111, p101],
    ]


def plot_all_tours(instance, routes_by_k, out_path=None):
    _require_matplotlib()
    coords = instance["coords"]

    plt.figure()
    xs = [coords[i][0] for i in coords]
    ys = [coords[i][1] for i in coords]
    plt.scatter(xs, ys)

    for i, (x, y) in coords.items():
        plt.text(x, y, str(i), fontsize=9)

    # plot each vehicle route
    for k, route in routes_by_k.items():
        if route and len(route) >= 2:
            rx = [coords[i][0] for i in route]
            ry = [coords[i][1] for i in route]
            plt.plot(rx, ry, label=f"truck {k}")

    if any(routes_by_k[k] for k in routes_by_k):
        plt.legend()

    plt.title("Selected tours (multi-truck)")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.axis("equal")
    if out_path:
        dir_name = os.path.dirname(out_path)
        if dir_name:
            os.makedirs(dir_name, exist_ok=True)
        plt.savefig(out_path, bbox_inches="tight", dpi=200)
        plt.close()
    else:
        plt.show()


# -------------------------
# UPDATED: Color helper for Matplotlib
# -------------------------
def _item_color(i, cmap_name="tab20"):
    """
    Stable color per item id using a matplotlib categorical colormap.
    """
    _require_matplotlib()
    cmap = plt.get_cmap(cmap_name)
    return cmap((i - 1) % cmap.N)


# -------------------------
# UPDATED: Matplotlib 3D packing with different colors per box
# -------------------------
def plot_packing_for_vehicle(k, packed_items, container_dims, out_path=None):
    _require_matplotlib()
    L, W, H = container_dims

    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")

    # Container edges
    edges = [
        ((0,0,0),(L,0,0)), ((L,0,0),(L,W,0)), ((L,W,0),(0,W,0)), ((0,W,0),(0,0,0)),
        ((0,0,H),(L,0,H)), ((L,0,H),(L,W,H)), ((L,W,H),(0,W,H)), ((0,W,H),(0,0,H)),
        ((0,0,0),(0,0,H)), ((L,0,0),(L,0,H)), ((L,W,0),(L,W,H)), ((0,W,0),(0,W,H))
    ]
    for (x1,y1,z1),(x2,y2,z2) in edges:
        ax.plot([x1,x2],[y1,y2],[z1,z2])

    # Items with distinct colors
    for item in packed_items:
        i = item["i"]
        (x, y, z) = item["pos"]
        (dx, dy, dz) = item["dims"]

        faces = _box_faces(x, y, z, dx, dy, dz)

        color = _item_color(i)
        poly = Poly3DCollection(
            faces,
            facecolors=[color],
            edgecolors=[mcolors.to_rgba("black", 0.25)],
            linewidths=0.5,
            alpha=0.35
        )
        ax.add_collection3d(poly)

        cx, cy, cz = x + dx/2, y + dy/2, z + dz/2
        ax.text(cx, cy, cz, str(i), size=9)

    ax.set_xlim(0, L)
    ax.set_ylim(0, W)
    ax.set_zlim(0, H)
    ax.set_box_aspect((L, W, H))  # preserve real container proportions
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.set_title(f"3D packing - truck {k}")

    if out_path:
        dir_name = os.path.dirname(out_path)
        if dir_name:
            os.makedirs(dir_name, exist_ok=True)
        plt.savefig(out_path, bbox_inches="tight", dpi=200)
        plt.close()
    else:
        plt.show()


def volume_utilization_for_vehicle(instance, packed_items):
    if not packed_items:
        return 0.0
    L, W, H = packed_items[0]["container"]
    cap = L * W * H
    vol = sum(it["dims"][0] * it["dims"][1] * it["dims"][2] for it in packed_items)
    return vol / cap


def main():
    """Run the fixed demo instance."""
    instance = generate_trickpack_first10_instance(
        m=1,        # change to 2,3,... for multiple identical Trickpack containers
        gamma=1.0
    )

    model, vars_dict = build_multi_truck_model(instance, verbose=True, symmetry_breaking=True)

    model.Params.TimeLimit = 60
    model.Params.MIPGap = 0.02

    model.optimize()

    status = model.Status
    if status in (GRB.OPTIMAL, GRB.TIME_LIMIT, GRB.SUBOPTIMAL):
        print("\nObjective:", model.ObjVal)

        if vars_dict["routing_enabled"]:
            used_trucks = [k for k in range(1, instance["m"] + 1)
                           if vars_dict["v"][k].X > 0.5]
        else:
            used_trucks = [k for k in range(1, instance["m"] + 1)
                           if any(vars_dict["y"][(i, k)].X > 0.5
                                  for i in range(1, instance["n"] + 1))]
        print("Used trucks:", used_trucks)

        served = [i for i in range(1, instance["n"] + 1) if vars_dict["z"][i].X > 0.5]
        print("Served customers:", served)

        # Routes
        routes_by_k = extract_routes_by_vehicle(instance, vars_dict)
        for k in range(1, instance["m"] + 1):
            if routes_by_k.get(k):
                print(f"Route truck {k}:", routes_by_k[k])

        plot_all_tours(instance, routes_by_k)

        # Packing per truck
        packed_by_k = extract_packing_solution_by_vehicle(instance, vars_dict)

        for k in used_trucks:
            packed = packed_by_k.get(k, [])
            print(f"\nPacked items for truck {k} (i, pos, dims):")
            for it in packed:
                print(it["i"], it["pos"], it["dims"])

            if packed:
                Lk, Wk, Hk = instance["vehicles"][k]
                cap = Lk * Wk * Hk
                vol = sum(it["dims"][0] * it["dims"][1] * it["dims"][2] for it in packed)
                print("Oriented-volume utilization:", round(vol / cap, 3))

            # Matplotlib colored plot
            plot_packing_for_vehicle(k, packed, instance["vehicles"][k])

    else:
        print("No feasible/usable solution. Status code:", status)


if __name__ == "__main__":
    main()
