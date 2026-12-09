"""Compile/load the C++17 bound engine in the content-addressed native cache."""
from pathlib import Path
import importlib.util
import os
import platform
import shutil
import sysconfig
from native_build import compile_cached

def load():
    root=Path(__file__).resolve().parent
    source=root/'native_bounds.cpp'
    headers=root/'native_bounds_vendor'/'pybind11'/'include'
    compiler=shutil.which('clang++') or shutil.which('g++')
    if not compiler:raise RuntimeError('Native bounds require a C++17 compiler')
    prefix=Path(os.environ.get('GMP_PREFIX','/opt/homebrew' if Path('/opt/homebrew/include/gmpxx.h').exists() else '/usr'))
    if not (prefix/'include/gmpxx.h').exists():
        raise RuntimeError('Native bounds require GMP development headers (brew install gmp, or libgmp-dev); set GMP_PREFIX if needed')
    target=root/('_native_bounds'+sysconfig.get_config_var('EXT_SUFFIX'))
    cmd=[compiler,'-O3','-std=c++17','-ffp-contract=off','-shared','-fPIC',
         '-I'+sysconfig.get_paths()['include'],'-I'+str(headers),'-I'+str(prefix/'include'),
         str(source),'-L'+str(prefix/'lib'),'-lgmpxx','-lgmp','-o',str(target)]
    if platform.system()=='Darwin':cmd[1:1]=['-undefined','dynamic_lookup']
    inputs=[source,*headers.rglob('*.h'),prefix/'include/gmpxx.h']
    artifact=compile_cached(cmd,inputs,target)
    spec=importlib.util.spec_from_file_location('_native_bounds',artifact)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    import highspy._core
    # Linux highspy wheels may hide the C API. A separately built, matching
    # native library can supply it without Python callbacks or bound changes.
    highs_library=os.environ.get('PACKING_HIGHS_LIBRARY',highspy._core.__file__)
    if 'PACKING_HIGHS_LIBRARY' in os.environ:
        import ctypes, highspy
        dll=ctypes.CDLL(highs_library)
        version=dll.Highs_version;version.restype=ctypes.c_char_p
        if version().decode()!=highspy.Highs().version():
            raise RuntimeError('Native HiGHS library and highspy versions differ')
    module.initialize(highs_library)
    return module
