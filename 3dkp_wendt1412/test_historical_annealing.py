import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from compare_knapsack_heuristics import (_portable_bp, _portable_ga, _write_problem,
    _write_weights, historical_genetic_algorithm)
from instance_io import load_instance
from metaheuristics import validate_solution

class HistoricalAnnealingTests(unittest.TestCase):
    def test_tiny_and_zero_rates_have_safe_event_distances(self):
        with tempfile.TemporaryDirectory() as temporary:
            d=Path(temporary);_portable_bp(d)
            _portable_ga(d,shutil.which('cc'),seconds=.1)
            (d/'probe.c').write_text('''#include <assert.h>
#include <limits.h>
#include "random.h"
int main(void) {
 double p[]={0,1e-320,1e-30,1e-17,1e-12,.005,1};
 for(int i=0;i<7;i++)for(int j=0;j<10000;j++)assert(next_event(p[i])>=1);
 assert(next_event(0)==UINT_MAX); assert(next_event(1)==1);
 return 0; }
''')
            subprocess.run(['cc','-std=c99','-O1','-fsanitize=undefined,float-cast-overflow',
                            '-I',str(d),str(d/'probe.c'),str(d/'random.c'),'-o',str(d/'probe')],check=True,capture_output=True)
            result=subprocess.run([str(d/'probe')],capture_output=True,text=True,timeout=10)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertEqual(result.stderr,'')

    def test_annealing_runs_past_previous_stall_range(self):
        instance=load_instance(Path(__file__).with_name('instances')/'BL9.json')
        with tempfile.TemporaryDirectory() as temporary:
            d=Path(temporary);_portable_bp(d)
            executable=_portable_ga(d,shutil.which('cc'),seconds=1,population_size=4,
                                    annealing=True,print_interval=1000)
            customers=sorted(instance['items'])
            _write_problem(d/'prob',instance,customers,instance['vehicles'][1])
            _write_weights(d/'weights',instance,customers)
            result=subprocess.run([str(executable)],cwd=d,env={**os.environ,'GA_SEED':'42'},
                                  capture_output=True,text=True,timeout=10)
            self.assertEqual(result.returncode,0,result.stderr)
            generations=[int(v) for v in re.findall(r'Gen\.\s*(\d+):',result.stdout)]
            self.assertGreater(max(generations),4000)
            print('Annealing progressed to generation',max(generations))
        snapshots=[]
        final=historical_genetic_algorithm(instance,time_limit=.03,population_size=4,
                   annealing=1,progress_interval=10,seed=42,progress_callback=snapshots.append)
        self.assertTrue(snapshots)
        for snap in [*snapshots,final]:
            self.assertIsNotNone(snap.mutation_rate)
            self.assertIsNotNone(snap.heuristic_mutation_rate)
            validate_solution(instance,snap)

if __name__=='__main__':unittest.main()
