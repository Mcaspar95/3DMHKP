import gzip,resource,shutil,os
import ast,json,time,math,ctypes,hashlib,itertools,sqlite3
from pathlib import Path
from decimal import Decimal,localcontext
from collections import Counter
from functools import lru_cache
P=Path(__file__).resolve().parent
SOURCE=Path('/Users/admin/python/3dkp_cvrp/instances/cvrp26_a140.py')
DOWN=-math.inf;UP=math.inf

def down(x):return math.nextafter(x,DOWN)
def up(x):return math.nextafter(x,UP)
def interval(d):
 f=float(d);exact=Decimal.from_float(f)
 return (down(f) if exact>d else f, up(f) if exact<d else f)
def plus(a,b):return down(a[0]+b[0]),up(a[1]+b[1])
class TwoBit:
 def __init__(self,n):self.n=n;self.data=bytearray((n+3)//4)
 def __len__(self):return len(self.data)
 def __getitem__(self,i):return (self.data[i>>2]>>((i&3)*2))&3
 def __setitem__(self,i,v):
  shift=(i&3)*2;b=i>>2;self.data[b]=(self.data[b]&~(3<<shift))|(v<<shift)

class Packing:
 def __init__(self,container):
  lib=ctypes.CDLL(str(P/'packing.dylib'));self.fn=lib.pack
  self.fn.argtypes=[ctypes.c_int,ctypes.POINTER(ctypes.c_int),ctypes.POINTER(ctypes.c_int),ctypes.c_double,ctypes.POINTER(ctypes.c_int)]
  self.fn.restype=ctypes.c_int;self.container=container;self.c=(ctypes.c_int*3)(*container);self.stats=Counter();self.seconds=0.;self.longest=0.;self.cache={};self.compact=None
 def check(self,shapes):
  key=tuple(sorted(tuple(sorted(s)) for s in shapes))
  if self.compact is not None:
   indices=sorted(self.shape_ids[s] for s in key)
   rank=self.offsets[len(indices)]+sum(self.choose[i+1][a+i] for i,a in enumerate(indices))
   code=self.compact[rank]
   if code:return {1:1,2:-1,3:0}[code]
   if len(indices)>=4:
    for omitted in range(len(indices)):
     sub=indices[:omitted]+indices[omitted+1:]
     subrank=self.offsets[len(sub)]+sum(self.choose[i+1][a+i] for i,a in enumerate(sub))
     if self.compact[subrank]==2:
      self.compact[rank]=2;self.stats['inferred_infeasible']+=1;return -1
  elif key in self.cache:return self.cache[key]
  start=time.perf_counter();box=(ctypes.c_int*(3*len(key)))(*(v for s in key for v in s));layout=(ctypes.c_int*(6*len(key)))()
  result=self.fn(len(key),box,self.c,10.,layout);assert result in [-1,0,1]
  elapsed=time.perf_counter()-start;self.seconds+=elapsed;self.longest=max(self.longest,elapsed)
  if result==1:
   for i,s in enumerate(key):
    pos=list(layout[6*i:6*i+3]);dims=list(layout[6*i+3:6*i+6]);assert sorted(dims)==list(s)
    assert all(0<=pos[a] and pos[a]+dims[a]<=self.container[a] for a in range(3))
    for j in range(i):assert any(pos[a]+dims[a]<=layout[6*j+a] or layout[6*j+a]+layout[6*j+3+a]<=pos[a] for a in range(3))
  self.stats[{1:'feasible',-1:'infeasible',0:'unknown'}[result]]+=1;
  if self.compact is not None:self.compact[rank]={1:1,-1:2,0:3}[result]
  else:self.cache[key]=result
  return result

def read_source():
 d={}
 for node in ast.parse(SOURCE.read_text()).body:
  if not isinstance(node,ast.Assign) or len(node.targets)!=1 or not isinstance(node.targets[0],ast.Name):raise ValueError('Expected literal assignments only')
  d[node.targets[0].id]=ast.literal_eval(node.value)
 return d

def main():
 start=time.perf_counter();raw=read_source();ids=sorted(raw['items']);N=len(ids)
 assert set(ids)==set(raw['revenues'])==set(raw['weights']);assert 0 not in ids
 # Decimal input is scaled exactly, never rounded to whole box dimensions or money.
 dimscale=10**max(max(0,-Decimal(str(v)).as_tuple().exponent) for d in [raw['C']]+list(raw['items'].values()) for v in d)
 shapes=[tuple(int(Decimal(str(x))*dimscale) for x in raw['items'][i]) for i in ids]
 C=tuple(int(Decimal(str(x))*dimscale) for x in raw['C']);cap=Decimal(str(raw['Q']))
 weights=[Decimal(str(raw['weights'][i])) for i in ids];revenues=[interval(Decimal(str(raw['revenues'][i]))) for i in ids]
 coords=[raw['coords'][0]]+[raw['coords'][i] for i in ids];edges={}
 with localcontext() as ctx:
  ctx.prec=70
  for a in range(N+1):
   for b in range(a,N+1):
    squared=sum((Decimal(str(x))-Decimal(str(y)))**2 for x,y in zip(coords[a],coords[b]));dist=squared.sqrt()
    # next_minus/plus contain the exact square root before conversion to binary64.
    lo=interval(dist.next_minus())[0] if squared else 0.;hi=interval(dist.next_plus())[1] if squared else 0.
    edges[a,b]=edges[b,a]=(lo,hi)
 pack=Packing(C);stats=Counter();results=[]
 unique=sorted({tuple(sorted(s)) for s in shapes});pack.shape_ids={s:i for i,s in enumerate(unique)}
 pack.offsets=[0];total=0
 for k in range(1,6):pack.offsets.append(total);total+=math.comb(len(unique)+k-1,k)
 pack.compact=TwoBit(total);pack.choose=[[math.comb(a,k) for a in range(len(unique)+5)] for k in range(6)]
 # Import prior geometric certificates without modifying the previous run.
 prior=P.parent/'cvrp26_a140_h4_20261115'
 if (prior/'packing_status.bin').exists():
  import numpy as np
  meta=json.loads((prior/'packing_index.json').read_text());oldconfig=json.loads((prior/'config.json').read_text())
  assert oldconfig['sha256']==hashlib.sha256(SOURCE.read_bytes()).hexdigest()
  assert [list(s) for s in unique]==meta['shapes'] and pack.offsets[:5]==meta['offsets']
  source=np.memmap(prior/'packing_status.bin',dtype=np.uint8,mode='r')
  for begin in range(0,len(source),4_000_000):
   part=np.array(source[begin:begin+4_000_000]);part=np.pad(part,(0,(-len(part))%4));q=part.reshape(-1,4)
   encoded=q[:,0]|(q[:,1]<<2)|(q[:,2]<<4)|(q[:,3]<<6)
   pack.compact.data[begin//4:begin//4+len(encoded)]=encoded.tobytes()
  del source
 weightscale=10**max(max(0,-w.as_tuple().exponent) for w in weights+[cap])
 intweights=[int(w*weightscale) for w in weights];intcap=int(cap*weightscale)
 volumes=[math.prod(s) for s in shapes];volume=math.prod(C)
 lib=ctypes.CDLL(str(P/'packing.dylib'));routefn=lib.route
 routefn.argtypes=[ctypes.c_int,ctypes.POINTER(ctypes.c_int),ctypes.c_int,ctypes.POINTER(ctypes.c_double),ctypes.POINTER(ctypes.c_double),ctypes.POINTER(ctypes.c_double)]
 edge_lo=(ctypes.c_double*((N+1)**2))(*(edges[a,b][0] for a in range(N+1) for b in range(N+1)))
 edge_hi=(ctypes.c_double*((N+1)**2))(*(edges[a,b][1] for a in range(N+1) for b in range(N+1)))
 checkpoint=sqlite3.connect(P/'bellman_checkpoint.sqlite')
 checkpoint.execute('PRAGMA journal_mode=DELETE');checkpoint.execute('PRAGMA synchronous=FULL')
 checkpoint.execute('CREATE TABLE IF NOT EXISTS values_cache (k INTEGER, load TEXT, lo REAL, hi REAL, PRIMARY KEY(k,load))')
 checkpoint.execute('CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT)')
 source_hash=hashlib.sha256(SOURCE.read_bytes()).hexdigest()
 stored=checkpoint.execute("SELECT value FROM metadata WHERE key='source_sha256'").fetchone()
 if stored:assert stored[0]==source_hash
 else:checkpoint.execute("INSERT INTO metadata VALUES ('source_sha256',?)",(source_hash,));checkpoint.commit()
 root_branches=[]
 def publish(state,h):
  data=dict(peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,bellman_cache_entries=value.cache_info().currsize,root_branches_done=len(root_branches),state=state,horizon=h,elapsed_seconds=time.perf_counter()-start,packing_checks=dict(pack.stats),packing_seconds=pack.seconds,longest_packing_seconds=pack.longest,stats=dict(stats),results=results)
  tmp=P/'status.json.tmp'
  try:tmp.write_text(json.dumps(data,indent=2));tmp.replace(P/'status.json')
  except OSError as exc:
   if exc.errno!=28:raise
   print('STATUS_WRITE_SKIPPED_DISK_FULL',flush=True)
 def feasible(load):
  if sum(intweights[i] for i in load)>intcap:stats['weight_rejected']+=1;return -1
  if sum(volumes[i] for i in load)>volume:stats['volume_rejected']+=1;return -1
  return pack.check([shapes[i] for i in load])
 @lru_cache(20000)
 def terminal(load):
  items=(ctypes.c_int*len(load))(*load);out=(ctypes.c_double*2)()
  routefn(len(load),items,N+1,edge_lo,edge_hi,out)
  return out[0],out[1]
 @lru_cache(100000)
 def value(k,load):
  diskkey=json.dumps(load,separators=(',',':')) if k>=3 else None
  if diskkey is not None:
   row=checkpoint.execute('SELECT lo,hi FROM values_cache WHERE k=? AND load=?',(k,diskkey)).fetchone()
   if row is not None:stats['durable_cache_hits']+=1;return tuple(row)
  stats['bellman_nonterminal_states']+=1
  reject=terminal(load) if k==1 else value(k-1,load)
  total=(0.,0.)
  for j in range(N):
   nxt=tuple(sorted(load+(j,)));st=feasible(nxt);lo,hi=reject
   if st!=-1:
    child=terminal(nxt) if k==1 else value(k-1,nxt);accept=plus(revenues[j],child)
    if st==1:lo=max(lo,accept[0])
    hi=max(hi,accept[1])
   total=plus(total,(lo,hi));stats['arrival_evaluations']+=1
  if stats['bellman_nonterminal_states']%500==0:publish('running',current)
  answer=(down(total[0]/N),up(total[1]/N))
  if diskkey is not None:
   checkpoint.execute('INSERT OR REPLACE INTO values_cache VALUES (?,?,?,?)',(k,diskkey,*answer));checkpoint.commit()
  return answer
 config=dict(instance=str(SOURCE),sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),customers=N,trucks=1,container=raw['C'],capacity=raw['Q'],dimension_integer_scale=dimscale,arrivals='uniform IID with replacement',rotations=True,travel='unrounded Euclidean, gamma=1',packing_time_limit_per_geometry=10,arithmetic='outward-rounded binary64; decimal inputs retained')
 (P/'config.json').write_text(json.dumps(config,indent=2))
 for current in range(1,6):
  t=time.perf_counter();publish('running',current)
  refpath=P.parent/'cvrp26_a140_h4_20261115/results.json'
  if current<5 and refpath.exists():
   saved=json.loads(refpath.read_text())[current-1];lo,hi=saved['lower'],saved['upper']
  elif current<5:lo,hi=value(current,())
  else:
   if refpath.exists():
    saved=json.loads(refpath.read_text())[3];reject=(saved['lower'],saved['upper'])
   else:reject=value(4,())
   total=(0.,0.)
   for j in range(N):
    st=feasible((j,));blo,bhi=reject
    if st!=-1:
     accept=plus(revenues[j],value(4,(j,)))
     if st==1:blo=max(blo,accept[0])
     bhi=max(bhi,accept[1])
    total=plus(total,(blo,bhi));root_branches.append(dict(customer=ids[j],lower=blo,upper=bhi))
    temp=P/'root_branches.json.tmp';temp.write_text(json.dumps(root_branches,indent=2));temp.replace(P/'root_branches.json')
    publish('running',5);print('ROOT_BRANCH',j+1,N,flush=True)
   lo,hi=down(total[0]/N),up(total[1]/N)
  refpath=P.parent/'cvrp26_a140_h4_20261115/results.json'
  if current<=4 and refpath.exists():
   ref=json.loads(refpath.read_text())[current-1]
   assert lo<=ref['upper'] and hi>=ref['lower'] and hi-lo<1e-7,'H1-H4 regression mismatch'
  r=dict(horizon=current,lower=lo,upper=hi,gap=up(hi-lo),seconds=time.perf_counter()-t,packing_cache_bytes=len(pack.compact),packing_checks=dict(pack.stats));results.append(r);(P/'results.json').write_text(json.dumps(results,indent=2));print(json.dumps(r),flush=True);publish('running',current)
 # Saving bounds is mandatory; saving a large reusable cache is optional.
 saved=False;target=P/'packing_status.2bit.gz';temp=P/'packing_status.2bit.gz.tmp'
 try:
  with gzip.open(temp,'wb',compresslevel=1) as file:
   for begin in range(0,len(pack.compact.data),4*1024*1024):
    if shutil.disk_usage(P).free<80*1024*1024:raise OSError('Reserve disk space for results')
    file.write(memoryview(pack.compact.data)[begin:begin+4*1024*1024])
  temp.replace(target);saved=True
 except OSError as exc:
  temp.unlink(missing_ok=True);(P/'cache_save_note.txt').write_text(str(exc))
 (P/'packing_index.json').write_text(json.dumps(dict(shapes=unique,offsets=pack.offsets,encoding={'unchecked':0,'feasible':1,'infeasible':2,'unknown':3}),indent=2))
 (P/'results.json').write_text(json.dumps(results,indent=2));checkpoint.close();publish('complete',5)
 lines=['# cvrp26_a140: one truck, first five SDP horizons','','199 request types, uniform IID with replacement. One 60 × 25 × 30 container, weight capacity 200. Axis-aligned rotations and repacking allowed; exact decimal dimensions/weights/revenues retained, unrounded Euclidean terminal tour cost with gamma=1.','', '| Horizon | Lower expected net profit | Upper | Gap |','|---|---:|---:|---:|']
 for r in results:lines.append(f"| {r['horizon']} | {r['lower']:.12f} | {r['upper']:.12f} | {r['gap']:.6g} |")
 lines+=['',f'Total wall time: {time.perf_counter()-start:.3f} seconds. Packing outcomes: {dict(pack.stats)}. Longest check: {pack.longest:.6f} seconds.','', 'The exact geometric checker enumerates all fitting rotations and one separating-axis direction per pair, checking the resulting difference constraints. Integer scaling is exact for this input. Every returned packing is independently validated. UNKNOWN is allowed only by the upper recurrence; lower decisions require certified feasibility. Arithmetic bounds round each operation outward.']
 (P/'RESULTS.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
