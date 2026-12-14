Five-second temperature sweep, 60-U-R-90 with rotations

Seeds73001..73016, same8physical worker cores and frozen native kernel.
All schedules have20piecewise-constant decisions at0,.25,...,4.75seconds.
Last geometric/linear temperature is reached at4.75s and held until5s.
Constants:1,14,28,40,56.26824148665,80,112,224,448.
Geometric cooling:224->14,112->28,56->7,448->28.
Linear cooling:112->28,224->14.
Two-stage:224 for1second,then28 for4seconds.
Control:previous fixed reference schedule (same zero-residual mapping).

17configurations x16seeds=272runs. Two blocks of8seeds, randomized schedule
order within each block (order seeds9100,9101), fixed seed-to-core mapping.
Policy inference is absent, but all methods use the same persistent wrapper
and include controller/IPC overhead inside the5-second deadline.
Final packing and decoder state independently audited for every run.
Explicit action logs checked against prescribed temperatures.

Outputs suite/manifest.json,profits.json,summary.json,ranking.png,status.json.
Summary ranks mean profit and reports paired differences fromT56.268,
wins/ties/losses and exploratory bootstrap intervals. These repeated seeds
are used for parameter selection; intervals are not multiple-testing adjusted
and do not establish unbiased generalization of the selected winner.
Remote:/home/wendt/Projects/anchor_schedule5_sweep_20261209.
