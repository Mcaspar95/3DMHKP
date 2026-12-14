# Automatic routing bounds in Exact Benders

The GUI's **Routing bounds (0/1)** setting defaults to 1. Set it to 0 for the original routing master. The Python API accepts `routing_bounds=False`, and the CLI accepts `--no-routing-bounds`.

No known TSP or CVRP optimum is supplied. Preprocessing derives a certified full-customer TSP lower bound from the cost matrix. Symmetric matrices use 600 iterations of minimum 1-tree bounds with integral, fixed-point node potentials. Directed matrices use a minimum outgoing-edge bound. Integer ceilings are valid because tour costs are integral. A nearest-neighbor tour chooses step sizes only; its length is never treated as a lower bound.

Let z_i indicate omission, D be omitted revenue and C be total travel. For guaranteed-retained anchors, compute the worst insertion increment over every possible successor and minimize over anchors. Add C + sum(B_i z_i) >= L - allowance. Revenue-budget guards guarantee that customer anchors remain present. The depot-only row is unconditional and includes insertion into an empty route. Negative revenues disable customer-anchor guards but retain the depot row.

The merging allowance is (number of vehicles - 1) times max(0, c(a,b)-c(a,0)-c(0,b)). It is calculated from the actual matrix; metric distances have zero allowance. No assumption about Euclidean distances or rounding is required. The constraints hold independently of truck capacity and packing restrictions.

Preprocessing respects cancellation and the overall time deadline. Bounds are recomputed for the current instance, including GUI changes. Packing cuts and proof criteria are unchanged. These inequalities need not close the CVRP capacity gap, even when the full TSP lower bound is tight.

Correctness checks include exhaustive omitted sets, route orders and two-vehicle splits for random symmetric and directed nonmetric matrices; enabled/disabled optimization against independent enumeration; integral floating-point inputs from the instance loader; empty solutions and cancellation. Existing exact Benders tests also pass.
