"""Build the private Linux HiGHS C API and write a relocatable runtime record."""
from pathlib import Path
import argparse
import ctypes
import hashlib
import json
import os
import platform
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parent
TAR_SHA256 = '0fa9da512955fb08c6cca7bfb274ca12e8a0e8a12e44189bd6e0c355ce7701bc'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--jobs', type=int, default=4, help='C++ build parallelism only')
    args = ap.parse_args()
    if args.jobs < 1:
        ap.error('--jobs must be positive')
    import highspy
    import highspy._core
    if highspy.Highs().version() != '1.16.0':
        raise SystemExit('Install requirements-benchmark.txt: HiGHS 1.16.0 is required.')
    if platform.system() == 'Linux':
        archive = ROOT / 'vendor/highs-1.16.0.tar.gz'
        if hashlib.sha256(archive.read_bytes()).hexdigest() != TAR_SHA256:
            raise SystemExit('Bundled HiGHS source checksum mismatch')
        source = ROOT / 'vendor/HiGHS-1.16.0'
        if not source.exists():
            with tarfile.open(archive) as tar:
                tar.extractall(ROOT / 'vendor', filter='data')
        cmake = source / 'CMakeLists.txt'
        adapter = (ROOT / 'highs_build_adapter.txt').read_text()
        if adapter not in cmake.read_text():
            with cmake.open('a') as f:
                f.write(adapter)
        build = ROOT / 'vendor/highs-build'
        command = ['cmake', '-S', str(source), '-B', str(build),
                   '-DCMAKE_INSTALL_LIBDIR=lib',
                   '-DCMAKE_BUILD_TYPE=Release', '-DBUILD_CXX=ON',
                   '-DBUILD_SHARED_LIBS=ON', '-DBUILD_SHARED_EXTRAS_LIB=OFF',
                   '-DBUILD_TESTING=OFF', '-DBUILD_EXTRA_UNIT_TESTS=OFF',
                   '-DBUILD_EXAMPLES=OFF', '-DBUILD_CXX_EXE=OFF',
                   '-DBUILD_STATIC_EXE=OFF', '-DBUILD_OPENBLAS=OFF',
                   '-DFAST_BUILD=ON', '-DHIGHSINT64=OFF']
        subprocess.run(command, check=True)
        subprocess.run(['cmake', '--build', str(build), '--parallel', str(args.jobs)], check=True)
        library = build / 'lib/libhighs_ep3.so.1.16.0'
    elif platform.system() == 'Darwin':
        library = Path(highspy._core.__file__)
    else:
        raise SystemExit('This frozen POSIX loader supports Linux/macOS, not Windows. Use Linux or WSL2.')
    library = library.resolve(strict=True)
    dll = ctypes.CDLL(str(library))
    dll.Highs_version.restype = ctypes.c_char_p
    dll.Highs_getSizeofHighsInt.restype = ctypes.c_int
    version = dll.Highs_version().decode()
    int_bytes = dll.Highs_getSizeofHighsInt()
    if version != '1.16.0' or int_bytes != 4:
        raise SystemExit(f'Wrong HiGHS version/ABI: {version}, {int_bytes} bytes')
    record = dict(highs_library=str(library), highs_version=version,
                  highs_int_bytes=int_bytes,
                  library_sha256=hashlib.sha256(library.read_bytes()).hexdigest(),
                  source_tar_sha256=TAR_SHA256, platform=platform.platform(),
                  python=sys.version, build_adapter='highs_build_adapter.txt')
    env = os.environ.copy()
    env.update(PACKING_HIGHS_LIBRARY=str(library), PACKING_BOUNDS_BACKEND='native',
               PACKING_BOUNDS_LP_SECONDS='5', PACKING_BOUNDS_REUSE_LP='1',
               PACKING_BOUNDS_COMPACT_LP='1', PYTHONPATH=str(ROOT / 'src'))
    # Import OR-Tools in the same process: catches a HiGHS SONAME collision.
    subprocess.run([sys.executable, '-c',
        "import native_packing_bounds as n; from ortools.sat.python import cp_model; "
        "n.build((3,3,3), [((2,2,2),1)], False, 'enhanced'); "
        "print('Native engine and OR-Tools load together successfully')"], env=env, check=True)
    (ROOT / 'runtime.json').write_text(json.dumps(record, indent=2) + '\n')
    print('Prepared', library)
    print('Run prepare_runtime.py again if you move this directory or recreate the environment.')


if __name__ == '__main__':
    main()
