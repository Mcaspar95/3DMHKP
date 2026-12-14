from pathlib import Path
import subprocess,sysconfig,argparse
r=Path(__file__).parent
ap=argparse.ArgumentParser();ap.add_argument('--baseline',action='store_true');args=ap.parse_args()
source=r/('baseline/native_bounds.cpp' if args.baseline else 'src/native_bounds.cpp')
out=r/'baseline' if args.baseline else r
cmd=['clang++','-O3','-std=c++17','-ffp-contract=off','-shared','-fPIC','-undefined','dynamic_lookup','-I'+sysconfig.get_paths()['include'],'-I'+'/Users/admin/python/3dkp_cvrp/native_bounds_vendor/pybind11/include','-I/opt/homebrew/include',str(source),'-L/opt/homebrew/lib','-lgmpxx','-lgmp','-o',str(out/('_native_bounds'+sysconfig.get_config_var('EXT_SUFFIX')))]
subprocess.run(cmd,check=True)
