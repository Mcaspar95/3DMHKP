# December 8 EP3 benchmark

Run these commands from the repository root. Assembly uses only the Python
standard library. It checks every input and source against the December 9
export manifest, then creates a separate directory for the experiment.

```sh
python3 reproduction/assemble.py
cd reproduction/bundle
python3 reproduce.py verify
bash setup.sh
.venv/bin/python reproduce.py quick
.venv/bin/python reproduce.py full
```

The first three commands need no solver installation. For setup use Linux,
Python 3.14.10 with development headers, CMake, a C++17 compiler and GMP
development files. Set `PACKING_PYTHON` if the interpreter is not named
`python3.14`. Setup installs the pinned dependencies and builds the supplied
HiGHS 1.16.0 source under a private library name to avoid an OR-Tools conflict.
See the [export instructions](template/README.md) for all settings and outputs.

Use `quick` for a 30-second check per combination. The full command runs the
regression and pilot checks first, then all 240 jobs with 3,600 seconds each,
one solver worker each and up to 48 processes. The coordinator reserves 24 GiB
of free memory. Use `full --parallel 8` for a smaller server. This changes load
and timing. Resume from the existing bundle with the same full command.
Assembly never overwrites an existing directory. To create another copy, pass
a fresh destination path to `assemble.py`.

The template holds the original launcher, worker, checks, report code and
build inputs. Run them from the assembled directory. The source and instance
files come from this checkout. Only historical data and reports are compressed
in `reference_data.zip`. New results are separate from the archived reference.
The GUI calls the same worker directly and does not require the full batch.
