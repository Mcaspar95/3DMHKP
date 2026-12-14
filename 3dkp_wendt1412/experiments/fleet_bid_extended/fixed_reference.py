from experiment import *
def build(g):
 a='abcde'[g];folder=B.SRC/a;dest=np.load(folder/'next.npy',mmap_mode='r');terminal=np.load(folder/'terminal.npy');N=len(B.OWN[g]);v=terminal.copy();pol=np.zeros((101,N,(len(v)+7)//8),np.uint8);roots=[]
 for kk in range(101):
  if kk:
   w=(50-N)*v
   for j,i in enumerate(B.OWN[g]):
    ix=dest[j];candidate=p.rev[i]+v[np.maximum(ix,0)];pol[kk,j]=np.packbits((ix>=0)&(candidate>v+1e-8));w+=np.where(ix>=0,np.maximum(v,candidate),v)
   v=w/50
  roots.append(float(v[0]))
 streams=np.load(OUT/'test_streams.npy');local={i:j for j,i in enumerate(B.OWN[g])};result={'root_values':{str(H):roots[H] for H in (50,100)}}
 for H in (50,100):
  s=np.zeros(len(streams),np.int32);gross=np.zeros(len(s));dec=np.zeros((len(s),H),bool)
  for t in range(H):
   for row,i in enumerate(streams[:,t]):
    if int(i) not in local:continue
    j=local[int(i)];take=bool((pol[H-t,j,s[row]//8]>>(7-s[row]%8))&1)
    if take:s[row]=dest[j,s[row]];gross[row]+=p.rev[int(i)];dec[row,t]=True
  result[str(H)]={'net':(gross+terminal[s]).tolist(),'revenue':gross.tolist(),'decisions':dec.tolist()}
 (OUT/f'fixed_{a}.json').write_text(json.dumps(result));print('FIXED',a,flush=True)
if __name__=='__main__':build(int(sys.argv[1]))
