"""Build and verify a HiGHS library with the ABI required by native_bounds.cpp."""
import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parent
TEMPLATE = ROOT / "reproduction" / "template"
ARCHIVE = TEMPLATE / "vendor" / "highs-1.16.0.tar.gz"
ARCHIVE_SHA256 = "0fa9da512955fb08c6cca7bfb274ca12e8a0e8a12e44189bd6e0c355ce7701bc"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=4, help="CMake build parallelism")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if platform.system() != "Linux":
        raise RuntimeError("The native bounds HiGHS runtime builder requires Linux")
    if not shutil.which("cmake"):
        raise RuntimeError("CMake is required to build the private HiGHS runtime")

    import highspy
    version = highspy.Highs().version()
    if version != "1.16.0":
        raise RuntimeError(f"Expected highspy 1.16.0, found {version}")
    if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() != ARCHIVE_SHA256:
        raise RuntimeError("Bundled HiGHS source checksum mismatch")

    runtime_dir = Path.home() / ".cache" / "3dkp-native-bounds"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    source = runtime_dir / "HiGHS-1.16.0"
    if not source.exists():
        with tarfile.open(ARCHIVE) as archive:
            archive.extractall(runtime_dir, filter="data")
    cmake_file = source / "CMakeLists.txt"
    if not cmake_file.is_file():
        raise RuntimeError(f"HiGHS source tree is incomplete: {source}")
    adapter = (TEMPLATE / "highs_build_adapter.txt").read_text(encoding="utf-8")
    cmake_text = cmake_file.read_text(encoding="utf-8")
    if adapter not in cmake_text:
        with cmake_file.open("a", encoding="utf-8") as handle:
            handle.write(adapter)

    build = runtime_dir / "highs-build"
    command = [
        "cmake", "-S", str(source), "-B", str(build),
        "-DCMAKE_BUILD_TYPE=Release",
        "-DBUILD_CXX=ON",
        "-DBUILD_SHARED_LIBS=ON",
        "-DBUILD_SHARED_EXTRAS_LIB=OFF",
        "-DBUILD_TESTING=OFF",
        "-DBUILD_EXTRA_UNIT_TESTS=OFF",
        "-DBUILD_EXAMPLES=OFF",
        "-DBUILD_CXX_EXE=OFF",
        "-DBUILD_STATIC_EXE=OFF",
        "-DBUILD_OPENBLAS=OFF",
        "-DFAST_BUILD=ON",
        "-DHIGHSINT64=OFF",
    ]
    subprocess.run(command, check=True)
    subprocess.run(
        ["cmake", "--build", str(build), "--parallel", str(args.jobs)],
        check=True,
    )

    candidates = sorted(
        path for path in build.rglob("libhighs_ep3.so*") if path.is_file()
    )
    library = next(
        (path for path in candidates if path.name == "libhighs_ep3.so"),
        None,
    )
    if library is None:
        library = next(
            (path for path in candidates if path.name == "libhighs_ep3.so.1.16.0"),
            None,
        )
    if library is None and candidates:
        library = candidates[0]
    if library is None:
        found = ", ".join(str(path) for path in candidates) or "none"
        raise FileNotFoundError(
            f"Could not locate the built private HiGHS library under {build}; found: {found}"
        )
    library = library.resolve(strict=True)
    highs = ctypes.CDLL(str(library))
    highs.Highs_version.restype = ctypes.c_char_p
    highs.Highs_getSizeofHighsInt.restype = ctypes.c_int
    actual_version = highs.Highs_version().decode()
    integer_bytes = highs.Highs_getSizeofHighsInt()
    if actual_version != version or integer_bytes != 4:
        raise RuntimeError(
            f"Wrong HiGHS version/ABI: {actual_version}, {integer_bytes}-byte integers"
        )

    record = {
        "highs_library": str(library),
        "highs_version": actual_version,
        "highs_int_bytes": integer_bytes,
        "library_sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
        "source_archive_sha256": ARCHIVE_SHA256,
    }
    runtime = runtime_dir / "runtime.json"
    temporary = runtime.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    temporary.replace(runtime)
    print(f"Prepared compatible HiGHS runtime: {runtime}")


if __name__ == "__main__":
    main()
