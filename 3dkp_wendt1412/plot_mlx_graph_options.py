"""Plot the measured kernel alternatives, not end-to-end search performance."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

p=argparse.ArgumentParser();p.add_argument('directory',type=Path);args=p.parse_args()
rows=json.loads((args.directory/'results.json').read_text())['results']
threads=json.loads((args.directory/'cpu_threads.json').read_text())['results']
fig,ax=plt.subplots(figsize=(9,5.4))
for backend,label,color in [('native','Native C, one thread','#64748b'),('tensor','MLX tensor','#2563eb'),('metal','Fused Metal','#db6600')]:
 r=[r for r in rows if r['backend']==backend]
 ax.plot([x['batch'] for x in r],[x['resident_ms'] for x in r],'-o',label=label,color=color)
ax.plot([r['batch'] for r in threads],[r['median_ms'] for r in threads],'-s',label='Native C, up to four threads',color='#111827')
ax.set(xscale='log',yscale='log',xlabel='Graphs per batch (60 boxes each)',ylabel='Median synchronized batch latency (ms)',
       title='Packing graph evaluation: CPU vs MLX options')
ax.set_xticks([1,8,32,128,512]);ax.xaxis.set_major_formatter(ScalarFormatter())
ax.grid(which='both',alpha=.18);ax.legend()
fig.text(.5,.025,'GPU inputs resident; warm kernels; Apple Paravirtual device. Decoder microbenchmark, not full SA speed.',ha='center',fontsize=9)
fig.tight_layout(rect=(0,.06,1,1));fig.savefig(args.directory/'kernel_comparison.png',dpi=170);fig.savefig(args.directory/'kernel_comparison.svg')
