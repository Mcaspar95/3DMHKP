# Extraction validation

Validated on macOS arm64 with Python 3.14 and HiGHS 1.16.0.

- Built and installed the wheel into an isolated target directory.
- Compiled the native extension with a fresh temporary cache; no prebuilt application extension was supplied.
- All 14 test methods passed, including exhaustive scale/group patterns, Python/native parity, exact certificate replay, row preprocessing and package-source hash checks.
- Unpacked the repository ZIP and verified the Git index.
- Ran the installed command-line example; certified upper bound is exactly 8.
- The C++ engine is byte-identical to the source application.
- Linux/Windows builds have not been tested.

The Git repository has an unborn main branch with files staged, because no user
Git author identity was configured. No commits or original history are fabricated.
