from pathlib import Path
import sysconfig,subprocess,sys
r=Path(__file__).resolve().parent
for version in ['before','after']:
 folder=r/'engines'/version
 cmd=['clang++','-O3','-std=c++17','-ffp-contract=off','-shared','-fPIC','-undefined','dynamic_lookup','-I'+sysconfig.get_paths()['include'],'-I'+str(r/'vendor/pybind11/include'),'-I/opt/homebrew/include',str(folder/'native_bounds.cpp'),'-L/opt/homebrew/lib','-lgmpxx','-lgmp','-o',str(folder/('_native_bounds'+sysconfig.get_config_var('EXT_SUFFIX')))]
 subprocess.run(cmd,check=True)
 print(version,'built')
