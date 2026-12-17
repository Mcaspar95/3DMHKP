# AnchorSA rectangle benchmarks

The 2D decoder sped up the same 1,024-rectangle search by **1.30× on ARM
NEON**, **2.84× on x86 AVX-512BW** and **3.10× on x86 AVX2** in the standalone
executable. The corresponding GUI engine speedups were **1.33×**, **2.96×**
and **3.25×**. In separate one-second runs against the unmodified GitLab
version, 2D earned higher revenue on all 25 synthetic instances on each CPU.

## Same moves and packings

The control uses the 3D decoder from `c8aa132`. A temporary copy changes
initialization and proposals to keep z at zero and limits orientations to
in-plane rotations. The GUI control receives the same restricted orientation
list. This isolates geometry costs. A value above 1 means the new search
processed more proposals per second.

| Rectangles | Proposals | NEON CLI | NEON GUI | AVX-512BW CLI | AVX-512BW GUI | AVX2 CLI | AVX2 GUI |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 60 | 75,000 | 1.11× | 1.15× | 1.33× | 1.23× | 1.54× | 1.46× |
| 128 | 40,000 | 1.23× | 1.24× | 1.70× | 1.73× | 1.93× | 2.00× |
| 256 | 18,000 | 1.35× | 1.31× | 2.14× | 2.13× | 2.32× | 2.40× |
| 512 | 6,000 | 1.43× | 1.40× | 2.51× | 2.65× | 2.70× | 2.80× |
| 1,024 | 1,800 | 1.30× | 1.33× | 2.84× | 2.96× | 3.10× | 3.25× |

The CLI timer covers the search loop. GUI timing covers `na_advance` in the
native library, excluding initialization, snapshots, Python and Tk rendering.
The numbers are medians of five paired 3D/2D time ratios. Each time is the
median of three repetitions for one seed. Run order was
shuffled per seed and rotated between repetitions. AVX2 uses its own AVX2
control on the same x86 CPU. The AVX2 build was slightly faster in absolute
time here too. At 1,024 items its median CLI time was 35.10 ms compared with
36.69 ms on AVX-512BW. The default x86 build keeps CPU feature dispatch.

For matched runs the script requires identical current and best states,
revenues, accepted counts, move counts, RNG hashes and ordered best packings.
Both GUI snapshots must match the corresponding CLI assignments, orders,
revenues, steps and acceptance counts. The GUI best layout must match every
placement. All checks passed. [Fixed-work data](benchmark_2d.csv) includes
the original unrestricted search as a separate variant.

## Unmodified 3D solver

The original `c8aa132` search allows z moves and rotations that put a long
edge along the unit-depth axis. It can process many unsuccessful placements
cheaply. In the fixed-work runs at 1,024 items the new solver processed **0.29×**
as many proposals per second on ARM and **0.55×** on x86 AVX-512BW, while
packing **3.18×** as many rectangles in its best layout (median paired ratios,
standalone). Those raw proposal rates measure different searches.

For a direct time-budget comparison, both standalone executables also ran
with their production defaults for one second per seed on identical padded
inputs. Entries below are median best revenues over five instances. Each
ratio is the median of the five individual 2D/3D ratios.

| Rectangles | ARM 3D | ARM 2D | Ratio | x86 3D | x86 2D | Ratio |
|---:|---:|---:|---:|---:|---:|---:|
| 60 | 40,335 | 63,232 | 1.60× | 40,335 | 63,232 | 1.60× |
| 128 | 63,094 | 119,742 | 2.13× | 63,094 | 119,742 | 1.99× |
| 256 | 87,421 | 242,287 | 2.81× | 87,556 | 242,287 | 2.79× |
| 512 | 153,689 | 487,005 | 3.17× | 153,689 | 487,005 | 3.17× |
| 1,024 | 293,990 | 953,988 | 3.37× | 293,990 | 953,988 | 3.37× |

These are short synthetic runs with adaptive reheating. One second covers
only the start of the first temperature stage. Longer budgets, different
rectangle distributions and real instances may give different gains.
[Equal-time data](benchmark_2d_timed.csv) includes proposal and packing counts.

## Reproduction

Measurements used Apple M4 (virtual, ARM64, Apple Clang 17) and AMD Ryzen
Threadripper PRO 7965WX (Linux x86-64, GCC 16.2.1, pinned to logical CPU 21
at nice level 10 on a shared host). Both used C99, `-O3 -ffp-contract=off`.
The default x86 builds added `-march=native`. AVX2-only builds used
`-DANCHOR_AVX2_ONLY` with portable compiler defaults.

The generator uses seeds 1–5 at each size, side lengths uniformly sampled
from 8 through 80 and profit equal to rounded area times a uniform factor
from 0.8 to 1.2. The square container has approximately 75% of total item
area. All inputs use unit depth for compatibility. Fixed-work cooling
multiplies temperature by `exp(-10 / proposals)` per proposal.

From this directory with Git history available, run the following commands.
Add `--avx2` to the first command on a compatible x86 host. For a machine
without Git history, supply `--baseline PATH` pointing to an extracted
`c8aa132` tree containing `native_anchor_core.c` and `native_anchor_sa/src`.

```sh
python3 benchmark_2d.py --output /tmp/rectangles.csv
python3 benchmark_2d.py --seconds 1 --output /tmp/rectangles-timed.csv
```

The checked-in CSVs combine both hosts with a leading `host` column.
`tests/edges.py` also compares each changed proposal against the independent
full 3D decoder with address and undefined-behavior sanitizers. The scalar,
NEON, AVX2 and AVX-512BW builds each passed 152 boundary cases, dense
prefixes through 1,024 items, equivalent input formats and a thin 3D case.
