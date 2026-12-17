# AnchorSA through 1,024 boxes

On 17 December 2026 the standalone solver processed **6.63×** as many
proposals per second on ARM64 and **4.74×** as many on x86-64 at 128 boxes
as the GitLab baseline `c2fec00`. The library used by the GUI improved by
**6.99×** and **4.73×** respectively. At 60 boxes the GUI engine on ARM was
about 1% slower in this sample. Small differences are subject to timing noise.

At 1,024 boxes the new standalone solver reached **10,166 proposals/s** on
ARM and **13,744 proposals/s** on x86. These rates were 13.81× and 8.79×
the new scalar control. The baseline rejected inputs above 128 boxes.

## Measurements

Each entry is the median of five proposal rates in proposals per second,
rounded to the nearest integer. A dash means the baseline could not run
the instance. The ARM default is NEON. The x86 default on this worker is
AVX-512BW. AVX2 was also measured independently on the same x86 CPU.

### Standalone executable

| Boxes | Steps | ARM old | ARM new | ARM scalar | x86 old | x86 new | x86 AVX2 | x86 scalar |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20 | 120,000 | 1,453,752 | 1,758,061 | 760,731 | 2,044,751 | 2,360,327 | 2,254,258 | 1,287,047 |
| 60 | 80,000 | 605,400 | 639,304 | 100,317 | 738,576 | 760,444 | 745,263 | 193,697 |
| 64 | 80,000 | 505,747 | 548,554 | 93,972 | 678,310 | 703,326 | 668,984 | 170,224 |
| 65 | 32,000 | 102,834 | 619,063 | 103,396 | 174,239 | 705,402 | 681,056 | 175,810 |
| 128 | 20,000 | 38,017 | 251,940 | 32,014 | 72,065 | 341,910 | 333,836 | 74,761 |
| 129 | 16,000 | — | 325,793 | 37,963 | — | 355,299 | 348,928 | 76,375 |
| 256 | 8,000 | — | 129,130 | 13,738 | — | 159,007 | 158,442 | 28,766 |
| 512 | 4,000 | — | 43,987 | 3,421 | — | 51,842 | 51,678 | 7,453 |
| 1,024 | 1,800 | — | 10,166 | 736 | — | 13,744 | 13,649 | 1,564 |

### GUI C engine

| Boxes | Steps | ARM old | ARM new | ARM scalar | x86 old | x86 new | x86 AVX2 | x86 scalar |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20 | 120,000 | 1,628,992 | 2,044,534 | 793,982 | 2,163,739 | 2,587,475 | 2,472,272 | 1,349,873 |
| 60 | 80,000 | 637,716 | 630,944 | 100,237 | 754,869 | 789,496 | 766,742 | 195,067 |
| 64 | 80,000 | 523,692 | 580,351 | 83,745 | 690,274 | 714,473 | 685,344 | 171,080 |
| 65 | 32,000 | 106,443 | 597,552 | 102,043 | 174,945 | 740,793 | 697,977 | 178,768 |
| 128 | 20,000 | 38,450 | 268,680 | 36,150 | 72,950 | 345,405 | 339,671 | 75,159 |
| 129 | 16,000 | — | 354,006 | 38,020 | — | 361,419 | 349,913 | 76,507 |
| 256 | 8,000 | — | 132,870 | 13,989 | — | 162,009 | 160,471 | 28,694 |
| 512 | 4,000 | — | 43,974 | 3,488 | — | 50,255 | 51,168 | 7,470 |
| 1,024 | 1,800 | — | 9,927 | 711 | — | 13,744 | 13,640 | 1,568 |

## Method and checks

- The ARM machine was an ARM64 macOS virtual machine with Apple Clang 17.
  The Linux x86-64 worker was an AMD Ryzen Threadripper PRO 7965WX with GCC
  16.2.1, pinned to one logical CPU. Each run used one chain. Compare
  variants within a machine, as host load and scheduling vary.
- The 20- and 60-box problems are EP3-20-L-C-90 and EP3-60-U-R-90.
  All other sizes are synthetic. They cycle the EP3-60 items with unique
  IDs and scale each container edge by the cube root of N/60, rounding
  to integers. Different sizes can have different packing densities and
  cache hit rates.
- Seeds 1–5, rotations enabled, no exchange, initial temperature 5% of
  total profit and a geometric multiplier of exp(−10 / steps) per move.
  Variant order was shuffled deterministically within each size and seed.
  Step counts decrease with size to bound scalar run time. This tests
  throughput and fixed-work equivalence. Equal-time solution quality and
  the default time-driven reheating schedule were outside the benchmark.
- The executable reports elapsed search-loop time, excluding setup and final
  audits. The GUI measurement times one call to the native `na_advance`
  function, excluding Python construction, snapshots and Tk rendering.
  Both use `-O3 -std=c99 -ffp-contract=off`, plus `-march=native` on x86
  except for the portable AVX2 control. The scalar build disables explicit
  SIMD projection with `-DANCHOR_SCALAR`.
- Across all 45 size/seed pairs the two hosts agreed on best revenue,
  accepted count and final RNG hash. On each host the executable also
  matched final and best states, current revenue, best packing and move
  counts across available variants. Both snapshots from each GUI engine
  matched the executable on assignment, order, revenue and counters, and
  the best packing matched down to customer IDs, coordinates and dimensions.
- Separate ASan/UBSan builds checked the incremental decoder against a
  full reference decode for both rotation policies, including 1,024 items,
  vector tails, a densely packed row, and dimensions on either side of the
  SIMD threshold. Backend checks covered NEON, AVX2, AVX-512BW and scalar.
- On ARM an additional trace comparison used seed 4294967303, cooling
  multiplier 0.997 and both rotation policies. Every proposal, acceptance
  decision, score and state hash matched byte for byte against the prior
  executable through 128 boxes and the new scalar control above 128.
  The runs used 1,500 proposals through 129 boxes and 200 for larger inputs.

## Reproduce

From the repository root with Git history containing `c2fec00`, a C99
compiler and Python 3, run the command for your platform. The AVX2 flag
adds a comparison build and checks that AVX2 was selected.

```sh
python3 native_anchor_sa/benchmark.py --seeds 5 --output arm.csv
python3 native_anchor_sa/benchmark.py --seeds 5 --avx2 --output x86.csv
```

For a separate baseline checkout, add `--baseline /path/to/checkout`.
The [combined raw measurements](benchmark_1024.csv) add a host column to
the two output files. The [driver](benchmark.py) uses the Python standard
library. The [standalone instructions](README.txt) list validation commands.
