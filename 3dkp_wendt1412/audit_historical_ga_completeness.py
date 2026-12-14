"""Enumerate nine-box tilings and certify witnesses with the original C decoder.

This is an instance-specific audit, NOT a general completeness proof.
Every full tiling lies on the normalized integer grid: a generic line through
any box partitions a container axis into integer-length box intervals. Thus its
endpoints are integer sums. Axis scaling (100, 10, 1) restores the GUI instance.
Run from the repository root with .venv/bin/python.
"""
from itertools import product
import json,time
from pathlib import Path
import subprocess
import tempfile
import hashlib

ROOT = Path(__file__).resolve().parent
D=[(2,4,9),(3,7,4),(5,2,4),(6,3,4),(4,6,4),(3,6,5),(5,3,5),(6,2,5),(4,7,5)]
full=(1<<729)-1
bycell=[[] for _ in range(729)]
placements=[]
for i,s in enumerate(D):
 for p in product(*(range(10-v) for v in s)):
  cells=[x+9*y+81*z for x in range(p[0],p[0]+s[0]) for y in range(p[1],p[1]+s[1]) for z in range(p[2],p[2]+s[2])]
  bits=sum(1<<c for c in cells)
  rec=(i,p,bits)
  placements.append(rec)
  for c in cells: bycell[c].append(rec)
solutions=[]; nodes=0; start=time.time()
def closure(pos):
 support=[[0]*3 for _ in D]
 for i,p in enumerate(pos):
  for a in range(3):
   if p[a]==0: continue
   for j,q in enumerate(pos):
    if i!=j and q[a]+D[j][a]==p[a] and all(a==b or (q[b]<p[b]+D[i][b] and p[b]<q[b]+D[j][b]) for b in range(3)):
     support[i][a]|=1<<j
 done=0;order=[]
 while True:
  eligible=[i for i,p in enumerate(pos) if not done>>i&1 and all(p[a]==0 or support[i][a]&done for a in range(3))]
  if not eligible: break
  for i in eligible: done|=1<<i;order.append(i+1)
 return order,support

def dfs(occupied,used,pos):
 global nodes
 nodes+=1
 if used==511:
  order,support=closure(pos)
  solutions.append({'positions':pos.copy(),'stable_prefix':order,'support_masks':support})
  return
 free=full^occupied
 c=(free&-free).bit_length()-1
 for i,p,bits in bycell[c]:
  if used>>i&1 or bits&occupied: continue
  pos[i]=p
  dfs(occupied|bits,used|1<<i,pos)
dfs(0,0,[None]*9)
result={'nodes':nodes,'seconds':time.time()-start,'placements':len(placements),'tilings':len(solutions),'sequentially_stable':sum(len(s['stable_prefix'])==9 for s in solutions),'solutions':solutions}
print(json.dumps({k:v for k,v in result.items() if k!='solutions'}),flush=True)
def shift(i,p,placed,pos):
 p=list(p);a=0
 while a<3:
  lo=0;hi=65535
  for j in placed:
   q=pos[j]
   if all(b==a or q[b]<p[b]+D[i][b] and p[b]<q[b]+D[j][b] for b in range(3)):
    end=q[a]+D[j][a]
    if end<=p[a]:lo=max(lo,end)
    else:hi=min(hi,q[a])
  if hi-lo<D[i][a]: return None
  if p[a]>lo:p[a]=lo;a=0
  else:a+=1
 return tuple(p)
def relative_path(pos):
 paths={0:[]}
 for mask in range(512):
  if mask not in paths:continue
  placed=[j for j in range(9) if mask>>j&1]
  for i in range(9):
   if mask>>i&1:continue
   anchors=[(None,None,(0,0,0))] if not placed else [(j,a,tuple(pos[j][b]+(D[j][b] if a==b else 0) for b in range(3))) for j in placed for a in range(3)]
   for j,a,p in anchors:
    if shift(i,p,placed,pos)==tuple(pos[i]):
     paths.setdefault(mask|1<<i,paths[mask]+[(i+1,None if j is None else j+1,a)])
     break
 return paths.get(511)
for s in solutions:s['relative_path']=relative_path(s['positions'])
print('Relative reachable tilings',sum(s['relative_path'] is not None for s in solutions))
from visualize_robot_counterexample import BOXES
pos=[tuple(v//scale for v,scale in zip(p,(100,10,1))) for d,p in BOXES]
print('GUI absolute order:',closure(pos)[0], 'relative:',relative_path(pos))
def verify_original_c(mode, steps):
 # Compile the original construct() body, genom declaration and BP.C; only
 # disable obsolete graphics/random includes. No packing logic is rewritten.
 ga=(ROOT/'SOURCE/GA.C').read_text()
 genome=ga[ga.index('typedef struct {'):ga.index('} genom;')+len('} genom;')]
 begin=ga.index('unsigned construct( packing *Pck, genom *pIndiv )')
 construct=ga[begin:ga.index('double distance(',begin)]
 sizes=','.join('{{'+','.join(map(str,d))+'}}' for d,p in BOXES)
 locations=','.join('{{'+','.join(map(str,p))+'}}' for d,p in BOXES)
 order=','.join(str(i-1) for i,j,a in steps)
 supports=[0]*9; sides=[0]*9
 for i,j,a in steps:
  if j is not None: supports[i-1]=j-1;sides[i-1]=a
 genes=('g.Loc=loc;' if mode=='ABS' else 'g.Support=sup;g.Side=side;')
 harness=f'''
#include "bp.c"
#define ABS 1
#define REL 0
#define LOCATION {mode}
problem Prob;
{genome}
{construct}
int main(void) {{
 block dims[9]={{{sizes}}}; vector loc[9]={{{locations}}};
 unsigned rev[9]={{1,1,1,1,1,1,1,1,1}}, order[9]={{{order}}}, ori[9]={{0}};
 unsigned sup[9]={{{','.join(map(str,supports))}}}, side[9]={{{','.join(map(str,sides))}}};
 packing p; genom g;
 Prob.nPieces=9; Prob.Piece=dims; Prob.Revenue=rev;
 Prob.Container=(block){{{{900,90,9}}}};
 g.PcNo=order; g.Orient=ori; {genes}
 if (!create_packing(&p,9)) return 1;
 unsigned score=construct(&p,&g);
 if (score!=9 || p.nPieces!=9) return 2;
 for (unsigned k=0;k<9;k++) {{
  unsigned id=p.PcNo[k];
  for (unsigned a=0;a<3;a++)
   if (p.Location[k].coord[a]!=loc[id].coord[a] || p.Piece[k].edge[a]!=dims[id].edge[a]) return 3;
 }}
 printf("{mode}: profit=%u, all nine GUI coordinates reproduced\\n",score);
 kill_packing(&p); return 0;
}}
'''
 with tempfile.TemporaryDirectory() as temp:
  folder=Path(temp)
  (folder/'bp.h').write_text((ROOT/'SOURCE/BP.H').read_text().replace('#define GRAPHICS    YES','#define GRAPHICS    NO'))
  (folder/'bp.c').write_text((ROOT/'SOURCE/BP.C').read_text().replace('#include <random.h>','/* unused DOS header */'))
  (folder/'audit.c').write_text(harness)
  subprocess.run(['cc','-std=c99','-O2','-I',temp,str(folder/'audit.c'),'-o',str(folder/'audit')],check=True,capture_output=True,text=True)
  return subprocess.run([str(folder/'audit')],check=True,capture_output=True,text=True).stdout.strip()

absolute=[(i,None,None) for i in closure(pos)[0]]
relative=relative_path(pos)
assert relative is not None
result['gui_witnesses']={'absolute_order':[i for i,j,a in absolute],
 'relative_steps':relative,
 'native_checks':[verify_original_c('ABS',absolute),verify_original_c('REL',relative)]}
result['scope']='Instance-specific reachability; general optimization completeness remains unproved.'
result['source_sha256']={name:hashlib.sha256((ROOT/'SOURCE'/name).read_bytes()).hexdigest() for name in ('GA.C','BP.C','BP.H')}
out=ROOT/'experiments/historical_ga_completeness_20261123'
out.mkdir(parents=True,exist_ok=True)
(out/'certificate.json').write_text(json.dumps(result,indent=2)+'\n')
print('\n'.join(result['gui_witnesses']['native_checks']))
print(out/'certificate.json')
