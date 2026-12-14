from pathlib import Path
import subprocess,sysconfig
r=Path(__file__).parent
cmd=['clang++','-O3','-std=c++17','-ffp-contract=off','-shared','-fPIC','-undefined','dynamic_lookup','-I'+sysconfig.get_paths()['include'],'-I'+str(r/'vendor/pybind11/include'),'-I/opt/homebrew/include',str(r/'src/native_bounds.cpp'),'-L/opt/homebrew/lib','-lgmpxx','-lgmp','-o',str(r/('_native_bounds'+sysconfig.get_config_var('EXT_SUFFIX')))]
subprocess.run(cmd,check=True)
