from pathlib import Path
import json,hashlib
r=Path(__file__).resolve().parent
rows=json.loads((r/'results/analysis.json').read_text());domains=json.loads((r/'probes/domain_sizes.json').read_text())
before=sum(x['before']['status']=='OPTIMAL' for x in rows);after=sum(x['after']['status']=='OPTIMAL' for x in rows)
hard=[x for x in rows if x['before']['status']!='OPTIMAL'];solved=sum(x['after']['status']=='OPTIMAL' for x in hard)
parts=[f'''# Exact placement scaling: 60-second comparison

Date: 7 December 2026. Application: `/Users/admin/python/3dkp_cvrp`.

The new two-axis placement oracle was implemented and tested. It resolves **{solved} of the three previously UNKNOWN cases** in this paired run. Proven optima across the six-case control suite: **{before}/6 before, {after}/6 with the candidate**. Smaller placement models are a measured representation improvement; they are not evidence of faster proofs.

The candidate is available as an explicit option. The installed default remains the previous MIM-coordinate fallback because this experiment does not establish a proof-performance improvement. Complete 3D placements, the native bound engine, master selection logic and the fast oracle probes remain unchanged.

## Paired end-to-end benchmark

Each run has the same 60-second end-to-end budget, one CP-SAT worker, seed zero, the enhanced native bound stack, the same instance and the same deterministic initial packing. Runs were serial in alternating before/after order. Only one repetition was performed. Imports, parsing, native loading, a tiny warmup and independent post-run checks are outside timing; initialization, model building, presolve, search and in-search validation are inside it. The controls include all three previously solved cases.

Gap is `(upper − lower) / lower`, matching the earlier benchmark. Branches are CP-SAT's summed branch counters across master and oracle solves, not comparable counts of unique nodes in a common search tree. A timed-out pair provides no proof-time speedup estimate.

''',(r/'results/table.md').read_text(),'''
The complete inputs, per-solve logs, packing witnesses, master certificates, oracle metadata and time-limit overruns are saved in `runs/`. `protocol.json` records versions and SHA-256 hashes of all frozen inputs, source files, native engines and harness files. `analyze.py` checks those hashes before summarizing. All returned incumbent packings and rational root-bound certificates passed independent post-run validation.

## How far the formulation scales

These counts refer to the unresolved selected item sets captured in `targets.json`, not to all items in the original instances. The new master keeps complete MIM positions on two axes and defers the third axis to exact scheduling. Each column has an integer multiplicity for a physical type and orientation.

| Selected case | Selected items / types | Complete 3D placements | Two-axis columns | Count reduction |
|---|---:|---:|---:|---:|
''']
for d in domains:
 columns=min(d['two_dimensional_columns'])
 parts.append(f"| {d['name']}, rotations {'on' if d['rotate'] else 'off'} | {d['selected_items']} / {d['types']} | {d['placement_count']:,} | {columns:,} | {d['placement_count']/columns:.1f}× |\n")
parts.append('''
This is a count comparison, not a byte-for-byte memory comparison: the old placement variables are binary, while the new columns can have integer multiplicity. Peak process RSS is recorded in `results/analysis.json`; it includes Python, native libraries and all search phases.

The adopted formulation uses lazy integer bar-capacity constraints, native conservative height scales, explicit global area–height-scale inequalities, type aggregation and an axis-exchange symmetry where valid. The optional eager row generator uses bitsets and exact superset pruning. Exact vertical scheduling accepts only independently validated 3D packings. Scheduling conflicts cut column multiplicities, never the physical selected set directly. Resource limits yield UNKNOWN without a cut. `METHOD.md` gives the mathematical justification and references.

## Where time remains

| Case | Bar setup | Bar master solves / refinements | Final capacity rows / scales | Exact vertical scheduling calls | Candidate oracle CP time |
|---|---:|---:|---:|---:|---:|
''')
for x in hard:
 a=x['after'];bars=[o for o in a['oracle_details'] if o.get('method')=='two-axis placements and exact vertical scheduling']
 for o in bars:
  parts.append(f"| {x['name']}, rotations {'on' if x['rotate'] else 'off'} | {o.get('setup_seconds',0):.3f}s | {o['bar_rounds']} / {o['bar_refinement_rounds']} | {o['bar_rows']} / {o['vertical_scales']} | {o['schedule_calls']} | {a['role_totals']['oracle']['seconds']:.3f}s |\n")
if all(all(o.get('schedule_calls',0)==0 for o in x['after']['oracle_details']) for x in hard):
 parts.append('''
None of the hard candidates reached the exact vertical scheduler. The solver found some assignments to the relaxed two-axis master, added valid capacity rows, and then used the remaining budget searching the strengthened master. In the rotated 40-item run, the first three bar solves spent 4.04s, 8.01s and 13.82s before beginning search; the final solve stopped during presolve. Rebuilding and presolving the increasingly constrained model is therefore also material. Thus vertical scheduling is not the measured bottleneck in these runs; finding or refuting a capacity-feasible two-axis assignment is. Lower branch counts do not imply less work per branch or a stronger final global bound.
''')
parts.append('''
The 20-second exploratory traces in `probes/` explain the implementation choices. Eager rows consumed too much construction time or hit resource guards. Bitsets reduced row representation cost but did not solve the hard selections. Coarse floor-scaled relaxations did not certify infeasibility in their probes. Native rational LP screening added setup cost and produced no infeasibility certificate; its prototype is archived but excluded from the adopted oracle and the final timed comparison.

Further possibilities include stronger two-dimensional incompatibility cuts and search-state reuse across row refinements. These are proposals, not implemented improvements or measured claims. A longer limit or a stronger solver might help, but these results do not establish that either would resolve the cases.

## Verification

- 7 new oracle test methods pass. They include 480 exhaustive small shape-multiset cases in each of three configurations (eager/unscaled, lazy/unscaled and lazy/scaled), plus 146 additional independent grid-enumeration cases.
- An odd-cycle scheduling example is impossible for one fixed two-axis arrangement, while the same physical boxes pack elsewhere. The test verifies both facts and confirms the full oracle can find a valid arrangement.
- Bounded integer assignments verify the bitset row-pruning equivalence. Timeout, construction-guard, invalid-option and fallback behavior are tested.
- All 23 existing exactness/decomposed/integrated regression methods and 8 prior stronger-oracle methods pass.
- All 32 independent grid-enumerated end-to-end preflight checks pass.
- The deployment smoke checks additionally exercise the public API, force the bar fallback on a small geometric infeasibility example, verify the proven optimum, and check the unchanged default and invalid-option handling. Their results are in `results/deployment_staged.json` and `results/deployment_installed.json`. Both staged and freshly installed checks pass.

## Reproduction and installed option

From the application directory, the public Python entry point accepts:

```python
from packing_decomposed import solve_exact
result = solve_exact(instance, time_limit=60, stage="enhanced",
                     seed=0, oracle_large_placement_strategy="bar")
```

The default is `oracle_large_placement_strategy="mim"`. The option applies to the CP-SAT oracle in the ordinary decomposed search; it does not change integrated or deferred search. Input is the existing JSON-compatible instance schema. The benchmark additionally supplies the deterministic initializer recorded in `protocol.json`.

The frozen benchmark enables the identical bar implementation through its monitoring wrapper. The deployed master adds only public option forwarding, option validation and result metadata; it is tested separately. The deployed wrapper and bar-module hashes match the frozen candidate. Full runs can be reproduced with the application's virtual-environment Python using `preflight.py` and `run_all.py`; run from an archive copy to avoid overwriting the original evidence. `analyze.py` and `write_report.py` regenerate the summaries.

Changed application files are `packing_bar_oracle.py`, `packing_cp_oracle.py` and `packing_decomposed/exact.py`. The complete experiment archive is `experiments/scaled_geometric_oracle_20261207`, with original application files in `pre_install_backup/`. `deployment_manifest.json` and `results/install.json` identify exact before/after SHA-256 hashes. The application has no Git metadata, so no commit IDs are available. No synced project source was edited.

## Limits of the evidence

This is one serial paired run per configuration, not a statistical speed study. Time-limited solver trajectories can vary even with a fixed seed, because wall-clock cutoffs affect the point at which search stops. Unchanged fast paths can therefore show small timing/branch differences. Construction guards deliberately trade completeness under a finite resource budget for UNKNOWN; they never justify infeasibility. CP-SAT proof results are solver-trusted, while witnesses and root-bound rational certificates are independently checked. No additional optimum should be inferred from column reductions, partial oracle assignments or branch reductions.
''')
(r/'REPORT.md').write_text(''.join(parts))
print('Wrote',r/'REPORT.md')
