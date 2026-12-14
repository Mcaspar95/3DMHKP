# Ten unresolved packing loads from E-n51-29-e

Files E-n51-29-e-hard-01.json through E-n51-29-e-hard-10.json follow the diagnostic report's ordering. The CSV lists original request multiplicities, weights and completed proof limits. Each JSON contains a full item-to-original-customer mapping.

Each file is an independent **all-boxes feasibility problem**: pack all 13 boxes into one 29 × 18 × 12 container. Axis-aligned rotations are allowed. Enforce containment and pairwise non-overlap, with weight capacity 160. There are no support, gravity, stability or unloading-order constraints. Each load occupies 6,048 volume units; all proper subsets have feasible packing certificates. Feasibility of the full load is UNKNOWN, not proven infeasible.

Repeated requests are expanded into distinct item IDs 1–13. Original box dimensions, weights and revenues are retained. Original customer coordinates are retained for input compatibility, but gamma=0 disables routing costs: these are packing tests, not routing optimization problems.

The JSON files load with the project's current instance loader. **The existing general optimizer can still select a subset**: the required_items/problem_type/packing_target fields describe the benchmark but do not add enforcement to that loader. When testing a packer, explicitly require every item, or verify it packs 13 items and achieves total revenue 2,800 (all revenues are positive and routing cost is zero). A feasible subset is not a solution to the all-boxes question; a heuristic failure or timeout is not an infeasibility proof. Enable rotations in any GUI/packer that controls them separately.

Exports were checked against the diagnostic count vectors and source instance, loaded with instance_io.load_instance, and checked for correct box counts, volumes, weights and zero routing costs. No new packing attempts were performed by this export.
