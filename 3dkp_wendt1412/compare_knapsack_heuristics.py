"""Compare the Python knapsack decoder with the original C HEUR1--HEUR4.

The C programs in SOURCE target DOS.  This module makes temporary, portable
builds (text output, no key presses) and communicates with them through their
original ``prob`` file format.  No generated files are left in the repository.
"""

from __future__ import annotations

from rotation_policy import rotation_policy
from native_build import compile_cached
import argparse
import re
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable

from instance_io import load_instance
from metaheuristics import Decoder, Placement, Solution, validate_solution


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "SOURCE"
DEFAULT_INSTANCE = ROOT / "instances" / "Mohanty-instances" / "instance16.json"


@dataclass(frozen=True)
class Result:
    heuristic: str
    container: int
    revenue: float
    pieces: int
    seconds: float


def _portable_bp(directory: Path, allow_rotations=True) -> None:
    """Copy shared packing code with graphics and obsolete includes disabled."""
    bp_h = (SOURCE / "BP.H").read_text(errors="replace").replace(
        "#define GRAPHICS    YES", "#define GRAPHICS    NO"
    )
    if not allow_rotations:
        bp_h = bp_h.replace("#define NORIENT     6", "#define NORIENT     1")
    (directory / "bp.h").write_text(bp_h)
    bp_c = (SOURCE / "BP.C").read_text(errors="replace").replace(
        "#include <random.h>", "/* unused DOS random library */"
    )
    (directory / "bp.c").write_text(bp_c)


def _portable_sources(directory: Path, compiler: str, allow_rotations=True) -> dict[str, Path]:
    """Create non-interactive builds without changing the historical sources."""
    _portable_bp(directory, allow_rotations)

    executables = {}
    for number in range(1, 5):
        source = (SOURCE / f"HEUR{number}.C").read_text(errors="replace").replace("\x1a", "")
        source = source.replace("main()", "int main(void)")
        if not allow_rotations:
            source = source.replace("Or < 6", "Or < 1")
            # Layer heuristics also rotate by sorting the dimensions directly.
            source = source.replace("for( d = DIM-1; d > 0; d-- )",
                                    "for( d = DIM-1; 0; d-- )")
        # The original layer code swaps geometry without swapping item IDs.
        # Preserve identity/revenue when the preferred order of a pair changes.
        source = source.replace("memcpy( &Piece2, &NewSpare, sizeof( vector ) );",
            "memcpy( &Piece2, &NewSpare, sizeof( vector ) );\n"
            "        Tmp = iOpt; iOpt = jOpt; jOpt = Tmp;")
        # 0xffff represented infinity on the original 16-bit target, but is
        # smaller than Mohanty's first two container volumes on modern C.
        source = source.replace("unsigned Vol, MinVol;", "unsigned Vol, MinVol;")
        source = source.replace("MinVol = 0xffff;", "MinVol = ~0u;")
        source = source.replace("MinVol < 0xffff", "MinVol < ~0u")
        # The stubs make the old display prompt non-interactive. With GRAPHICS
        # disabled, draw_packing prints placements that we validate and count.
        source = "int kbhit(void){return 1;}\nint getch(void){return 0;}\n" + source
        c_path = directory / f"heur{number}.c"
        c_path.write_text(source)
        executable = directory / f"heur{number}"
        executable = compile_cached(
            [compiler, "-std=c99", "-O2", "-Wno-error=incompatible-function-pointer-types",
             "-I", str(directory), str(c_path), "-o", str(executable)],
            [c_path, *directory.glob('*.h')], executable)
        executables[f"HEUR{number}"] = executable
    return executables


def _portable_ga(directory: Path, compiler: str, seconds: float = 1.0,
                 population_size: int = 150, mutation_rate: float = .005,
                 heuristic_mutation_rate: float = .005,
                 crossover_rate: float = .6, selection_pressure: float = 2.0,
                 niche_size: int = 0, location_code: str = "absolute",
                 scaling: bool = True, annealing: bool = False,
                 print_interval: int = 100, capture_population: bool = False) -> Path:
    """Build the historical GA with a timed, seedable modern-C entry point."""
    if seconds <= 0:
        raise ValueError("GA duration must be positive")
    # Its function named random conflicts with POSIX random() on modern systems.
    random_h = (SOURCE / "RANDOM.H").read_text(errors="replace").replace("\x1a", "")
    random_h = random_h.replace("random", "bp_random")
    (directory / "random.h").write_text(random_h)
    random_c = (SOURCE / "RANDOM.C").read_text(errors="replace").replace("\x1a", "")
    random_c = random_c.replace("random", "bp_random")
    random_c = random_c.replace("<bp_random.h>", '"random.h"')
    random_c = random_c.replace("#include <time.h>", "#include <time.h>\n#include <stdlib.h>")
    random_c = random_c.replace(
        "ul1 = time( &now );",
        'const char *value = getenv("GA_SEED");\n'
        "        now = value ? (time_t)strtoul(value, NULL, 10) : time(NULL);\n"
        "        if (!now) now = 1;\n        ul1 = (unsigned long int)now;",
    )
    # log(1-p) rounds to log(1)=0 for tiny positive annealed rates.
    # That produced -inf, then an undefined unsigned cast (zero on ARM),
    # leaving mutation event loops stuck. Use a stable logarithm and a
    # sentinel large enough not to force mutations in ordinary populations.
    random_c = random_c.replace("return 60000U;", "return UINT_MAX;")
    random_c = random_c.replace("log( 1.0 - prob )", "log1p( -prob )")
    random_c = random_c.replace(
        "return ( next > 60000.0 ) ? 60000U : (unsigned int)next;",
        "return (!isfinite(next) || next >= UINT_MAX) ? UINT_MAX : "
        "(next < 1.0 ? 1U : (unsigned int)next);")
    (directory / "random.c").write_text(random_c)

    source = (SOURCE / "GA.C").read_text(errors="replace").replace("\x1a", "")
    source = source.replace("random()", "bp_random()")
    source = source.replace("main()", "int main(void)")
    source = source.replace(
        "problem Prob;",
        "problem Prob;\nstatic double WeightCapacity = -1.0;\n"
        "static double *ItemWeight;\n"
        "static void read_weights(void) {\n"
        "    FILE *f = fopen(\"weights\", \"r\"); unsigned i;\n"
        "    ItemWeight = calloc(Prob.nPieces, sizeof(double));\n"
        "    if (!f) return;\n"
        "    if (fscanf(f, \"%lf\", &WeightCapacity) != 1) WeightCapacity = -1.0;\n"
        "    for (i=0; i<Prob.nPieces; ++i) if (fscanf(f, \"%lf\", &ItemWeight[i]) != 1) ItemWeight[i]=0.0;\n"
        "    fclose(f);\n"
        "}",
    )
    source = source.replace("unsigned Revenue = 0;",
                            "unsigned Revenue = 0;\n    double PackedWeight = 0.0;")
    source = source.replace(
        "if( fit_to_packing( Pck, &Prob.Piece[ PcNo ]",
        "if( (WeightCapacity < 0.0 || PackedWeight + ItemWeight[PcNo] <= WeightCapacity + 1e-9) && fit_to_packing( Pck, &Prob.Piece[ PcNo ]",
    )
    source = source.replace("Revenue += Prob.Revenue[ PcNo ];",
                            "Revenue += Prob.Revenue[ PcNo ];\n            PackedWeight += ItemWeight[PcNo];")
    source = source.replace('read_problem( &Prob, "prob" );',
                            'read_problem( &Prob, "prob" );\n    read_weights();')
    source = source.replace("#define NOINDIV     150", f"#define NOINDIV     {population_size}")
    source = source.replace("#define NICHESIZE   0", f"#define NICHESIZE   {niche_size}")
    source = source.replace("#define SCALING     YES", f"#define SCALING     {'YES' if scaling else 'NO'}")
    source = source.replace("#define LOCATION    ABS", f"#define LOCATION    {'ABS' if location_code == 'absolute' else 'REL'}")
    source = source.replace("#define ANNEAL      NO", f"#define ANNEAL      {'YES' if annealing else 'NO'}")
    source = source.replace("double  p_mut =     0.005;", f"double  p_mut =     {mutation_rate!r};")
    source = source.replace("double  p_heu =     0.005;", f"double  p_heu =     {heuristic_mutation_rate!r};")
    source = source.replace("double  p_xov =     0.6;", f"double  p_xov =     {crossover_rate!r};")
    source = source.replace("double  sel_press = 2.0;", f"double  sel_press = {selection_pressure!r};")
    source = source.replace("draw_packing( &Pck );",
                            'puts("BEGIN_BEST_PACKING");\n    draw_packing( &Pck );\n'
                            '    puts("END_BEST_PACKING");')
    # Retain useful generation checkpoints without allowing a long GUI run to
    # accumulate millions of lines in the subprocess pipe.
    checkpoint = f"if (Gen % {max(1, print_interval)} == 0) {{"
    if capture_population:
        checkpoint += ('puts("BEGIN_POPULATION"); '
                       'for (unsigned member=0; member<Pop->nIndiv; ++member) '
                       'print_indiv(&Pop->Indiv[member]); '
                       'puts("END_POPULATION"); ')
    checkpoint += ('puts("BEGIN_CURRENT"); print_indiv(&Pop->Indiv[Pop->Best]); '
                   'puts("END_CURRENT"); printf("RATES %.17g %.17g\\n", p_mut, p_heu); puts( Buffer ); }')
    source = source.replace("puts( Buffer );", checkpoint)
    source = source.replace("int main(void)\n{",
                            "int main(void)\n{\n    setvbuf(stdout, NULL, _IOLBF, 0);")
    source = (
        "#include <time.h>\n#include \"random.h\"\n"
        f"static clock_t ga_start;\nstatic const double ga_seconds={seconds!r};\n"
        "int kbhit(void){if(!ga_start)ga_start=clock();"
        "return (double)(clock()-ga_start)/CLOCKS_PER_SEC>=ga_seconds;}\n"
        "int getch(void){return 0;}\n" + source
    )
    c_path = directory / "ga.c"
    c_path.write_text(source)
    executable = directory / "ga"
    return compile_cached(
        [compiler, "-std=c99", "-O2", "-Wno-error=incompatible-function-pointer-types",
         "-I", str(directory), str(c_path), str(directory / "random.c"),
         "-lm", "-o", str(executable)],
        [c_path, directory / "random.c", *directory.glob('*.h')], executable)


_GA_PLACEMENT = re.compile(
    r"^\s*\d+\.\s+(\d+)\s+=\s+\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)"
    r"\s+at\s+\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)"
)


def _last_ga_packing(output: str, customer_ids: list[int]) -> list[Placement]:
    """Extract the most recently printed best phenotype from historical GA output."""
    current: list[Placement] = []
    last: list[Placement] = []
    for line in output.splitlines():
        match = _GA_PLACEMENT.match(line)
        if match:
            local_id, dx, dy, dz, x, y, z = map(int, match.groups())
            if not 1 <= local_id <= len(customer_ids):
                raise RuntimeError(f"Historical GA returned invalid piece {local_id}")
            current.append(Placement(customer_ids[local_id - 1], (x, y, z),
                                     (dx, dy, dz)))
        elif current:
            last, current = current, []
    return current or last


def _write_weights(path: Path, instance: dict, customers: Iterable[int]) -> None:
    customers = list(customers)
    capacity = instance.get("weight_capacity")
    weights = instance.get("weights", {})
    lines = [str(-1.0 if capacity is None else float(capacity))]
    lines.extend(str(float(weights.get(customer, 0.0))) for customer in customers)
    path.write_text("\n".join(lines) + "\n")


def historical_genetic_algorithm(instance: dict, seed: int | None = None,
                                 time_limit: float | None = None,
                                 progress_callback=None, progress_interval: int = 100,
                                 compiler: str | None = None,
                                 population_size: int = 150,
                                 mutation_rate: float = .005,
                                 heuristic_mutation_rate: float = .005,
                                 crossover_rate: float = .6,
                                 selection_pressure: float = 2.0,
                                 niche_size: int = 0,
                                 location_code: str = "absolute",
                                 scaling: int = 1, annealing: int = 0,
                                 stop_callback=None, capture_population: bool = False, allow_rotations=None) -> Solution:
    """Run the original C ``GA.C`` and adapt its best packing for the GUI.

    The historical algorithm solves one routing-free 3-D knapsack. Its source
    constants and operators are retained; only DOS I/O, seeding, and the timed
    stopping condition are made portable.
    """
    instance = rotation_policy(instance, allow_rotations)
    if instance["m"] != 1:
        raise ValueError("Historical C GA supports exactly one container")
    if float(instance.get("gamma", 0.0)) != 0.0:
        raise ValueError("Historical C GA is a pure 3DKP solver; set travel multiplier to 0")
    seconds = 1.0 if time_limit is None else float(time_limit)
    if seconds <= 0:
        raise ValueError("Historical C GA requires a positive time limit")
    if population_size < 2:
        raise ValueError("Historical C GA population must be at least 2")
    if niche_size < 0:
        raise ValueError("Historical C GA niche size must not be negative")
    if location_code not in ("absolute", "relative"):
        raise ValueError("Historical C GA location code must be 'absolute' or 'relative'")
    if not all(0 <= value <= 1 for value in
               (mutation_rate, heuristic_mutation_rate, crossover_rate)):
        raise ValueError("Historical C GA probabilities must be between 0 and 1")
    if selection_pressure <= 0:
        raise ValueError("Historical C GA selection pressure must be positive")
    if progress_interval < 1:
        raise ValueError("Historical C GA output interval must be positive")
    if scaling not in (0, 1) or annealing not in (0, 1):
        raise ValueError("Historical C GA scaling and annealing must be 0 or 1")
    compiler = compiler or shutil.which("cc")
    if compiler is None:
        raise RuntimeError("No C compiler found; the historical GA requires cc")
    customers = sorted(instance["items"])
    with tempfile.TemporaryDirectory(prefix="3dkp-historical-ga-") as temporary:
        workdir = Path(temporary)
        _portable_bp(workdir, instance.get("allow_rotations", True))
        executable = _portable_ga(
            workdir, compiler, seconds, population_size, mutation_rate,
            heuristic_mutation_rate, crossover_rate, selection_pressure,
            niche_size, location_code, bool(scaling), bool(annealing),
            progress_interval, capture_population,
        )
        _write_problem(workdir / "prob", instance, customers, instance["vehicles"][1])
        _write_weights(workdir / "weights", instance, customers)
        started = time.perf_counter()
        process = subprocess.Popen(
            [str(executable)], cwd=workdir, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, bufsize=1,
            env={**__import__("os").environ, "GA_SEED": str(1 if seed is None else seed)},
        )
        process_done = threading.Event()

        def stop_watcher() -> None:
            while not process_done.wait(0.05):
                if stop_callback is not None and stop_callback():
                    if process.poll() is None:
                        process.terminate()
                    return

        watcher = threading.Thread(target=stop_watcher, daemon=True)
        watcher.start()
        output: list[str] = []
        latest_packing: list[Placement] = []
        pending_packing: list[Placement] = []
        in_population = False
        in_current = False
        current_packing = []
        population_packings = []
        population_members = ()
        mutation_rates = (None, None)
        assert process.stdout is not None
        for line in process.stdout:
            if line.startswith("RATES "):
                mutation_rates = tuple(map(float, line.split()[1:]))
                continue
            if line.strip() == "BEGIN_CURRENT":
                in_current = True
                continue
            if line.strip() == "END_CURRENT":
                in_current = False
                continue
            if line.strip() == "BEGIN_POPULATION":
                in_population = True
                population_packings = []
                continue
            if line.strip() == "END_POPULATION":
                in_population = False
                continue
            if not in_population and not in_current:
                output.append(line)
            if line.strip() == "BEGIN_BEST_PACKING":
                pending_packing = []
                continue
            if line.strip() == "END_BEST_PACKING":
                if in_current:
                    current_packing, pending_packing = pending_packing, []
                elif in_population:
                    population_packings.append(pending_packing)
                    pending_packing = []
                else:
                    latest_packing, pending_packing = pending_packing, []
                continue
            match = _GA_PLACEMENT.match(line)
            if match:
                local_id, dx, dy, dz, x, y, z = map(int, match.groups())
                pending_packing.append(Placement(
                    customers[local_id - 1], (x, y, z), (dx, dy, dz)))
                continue
            generation = re.search(r"Gen\.\s*(\d+):", line)
            average = re.search(r"Avg=\s*([0-9.]+)", line)
            if generation and capture_population:
                population_members = tuple(_ga_solution(
                    instance, customers, packing, int(generation.group(1)), None)
                    for packing in population_packings)
            if generation and progress_callback is not None:
                progress_callback(replace(_ga_solution(
                    instance, customers, current_packing, int(generation.group(1)),
                    float(average.group(1)) if average else None,
                ), population_members=population_members,
                    mutation_rate=mutation_rates[0], heuristic_mutation_rate=mutation_rates[1]))
        stderr = process.stderr.read() if process.stderr is not None else ""
        return_code = process.wait()
        process_done.set()
        watcher.join(timeout=0.2)
        process.stdout.close()
        if process.stderr is not None:
            process.stderr.close()
        stopped = stop_callback is not None and stop_callback()
        if return_code and not stopped:
            raise subprocess.CalledProcessError(
                return_code, executable, "".join(output), stderr)
    text_output = "".join(output)
    packing = latest_packing or _last_ga_packing(text_output, customers)
    if not packing and not stopped:
        raise RuntimeError("Historical GA did not print a feasible best packing")
    generations = [int(value) for value in re.findall(r"Gen\.\s*(\d+):", text_output)]
    averages = [float(value) for value in re.findall(r"Avg=\s*([0-9.]+)", text_output)]
    return replace(_ga_solution(instance, customers, packing, max(generations, default=0),
                        averages[-1] if averages else None), population_members=population_members,
                   mutation_rate=mutation_rates[0], heuristic_mutation_rate=mutation_rates[1])


def _ga_solution(instance: dict, customers: list[int], packing: list[Placement],
                 generation: int, average: float | None) -> Solution:
    """Adapt a historical phenotype to the shared GUI solution structure."""
    packed_ids = {placement.customer for placement in packing}
    revenue = sum(instance["revenues"][customer] for customer in packed_ids)
    solution = Solution(
        revenue, revenue, 0.0,
        {1: [0] + [placement.customer for placement in packing] + [0]},
        {1: list(packing)}, sorted(packed_ids),
        tuple(1 if customer in packed_ids else 0 for customer in customers),
        tuple(range(len(customers))), search_steps=generation,
        population_average_objective=average,
    )
    validate_solution(instance, solution)
    return solution


def run_ga(instance_path: Path = DEFAULT_INSTANCE, seconds: float = 1.0,
           seeds: Iterable[int] = (1,), compiler: str | None = None) -> list[Result]:
    """Run the original C GA independently on each container and seed."""
    instance = load_instance(instance_path)
    compiler = compiler or shutil.which("cc")
    if compiler is None:
        raise RuntimeError("No C compiler found (pass a compiler or install cc)")
    results = []
    with tempfile.TemporaryDirectory(prefix="3dkp-ga-") as temporary:
        workdir = Path(temporary)
        _portable_bp(workdir)
        executable = _portable_ga(workdir, compiler, seconds)
        for container_id, container in instance["vehicles"].items():
            _write_problem(workdir / "prob", instance, instance["items"], container)
            _write_weights(workdir / "weights", instance, instance["items"])
            for seed in seeds:
                started = time.perf_counter()
                process = subprocess.run(
                    [str(executable)], cwd=workdir, check=True, capture_output=True,
                    text=True, env={**__import__("os").environ, "GA_SEED": str(seed)},
                )
                elapsed = time.perf_counter() - started
                best = [int(value) for value in re.findall(r"\[\s*(\d+)\]", process.stdout)]
                if not best:
                    raise RuntimeError("Could not parse GA output")
                results.append(Result(f"GA(seed={seed})", container_id,
                                      float(max(best)), 0, elapsed))
    return results


def _write_problem(path: Path, instance: dict, customers: Iterable[int],
                   container: tuple[int, int, int]) -> None:
    customers = list(customers)
    lines = ["[Problem]", f"C={','.join(map(str, container))}",
             f"N={len(customers)}", "[Pieces]"]
    for local_id, customer in enumerate(customers, 1):
        dims = instance["items"][customer]
        lines.append(f"{local_id}={','.join(map(str, dims))}")
    lines.append("[Revenues]")
    for local_id, customer in enumerate(customers, 1):
        revenue = instance["revenues"][customer]
        if not float(revenue).is_integer() or revenue < 0:
            raise ValueError("The original C heuristics require unsigned integer revenues")
        lines.append(f"{local_id}={int(revenue)}")
    path.write_text("\n".join(lines) + "\n")


def _run_c(executable: Path, workdir: Path, name: str, container_id: int) -> Result:
    started = time.perf_counter()
    process = subprocess.run([str(executable)], cwd=workdir, check=True,
                             capture_output=True, text=True)
    elapsed = time.perf_counter() - started
    packed = re.findall(r"^\s*\d+\.\s+\d+\s+=", process.stdout, re.MULTILINE)
    totals = re.findall(r"(?:cum\. revenue:|Total Revenue:)\s*(\d+)", process.stdout)
    return Result(name, container_id, float(totals[-1]) if totals else 0.0,
                  len(packed), elapsed)


def compare(instance_path: Path = DEFAULT_INSTANCE, compiler: str | None = None,
            customers: Iterable[int] | None = None) -> list[Result]:
    instance = load_instance(instance_path)
    pool = tuple(sorted(instance["items"] if customers is None else customers))
    compiler = compiler or shutil.which("cc")
    if compiler is None:
        raise RuntimeError("No C compiler found (pass --cc or install cc)")

    results = []
    with tempfile.TemporaryDirectory(prefix="3dkp-heuristics-") as temporary:
        workdir = Path(temporary)
        executables = _portable_sources(workdir, compiler)
        for container_id, container in instance["vehicles"].items():
            _write_problem(workdir / "prob", instance, pool, container)
            decoder = Decoder(instance)
            started = time.perf_counter()
            packing = decoder._solve_knapsack(pool, container)
            elapsed = time.perf_counter() - started
            revenue = sum(instance["revenues"][p.customer] for p in packing)
            results.append(Result("Python", container_id, revenue, len(packing), elapsed))
            results.extend(_run_c(exe, workdir, name, container_id)
                           for name, exe in executables.items())
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("instance", nargs="?", type=Path, default=DEFAULT_INSTANCE)
    parser.add_argument("--cc", help="C compiler (default: cc from PATH)")
    args = parser.parse_args()
    results = compare(args.instance, args.cc)
    print(f"{'container':>9}  {'heuristic':<8} {'revenue':>10} {'pieces':>7} {'ms':>10}")
    for result in results:
        print(f"{result.container:>9}  {result.heuristic:<8} {result.revenue:>10.0f} "
              f"{result.pieces:>7} {result.seconds * 1000:>10.3f}")


if __name__ == "__main__":
    main()
