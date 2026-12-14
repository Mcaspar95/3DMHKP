#include <algorithm>
#include <array>
#include <vector>
#include <chrono>
using D=std::array<int,3>;
struct Checker {
 int n,C[3],dims[5][3],pos[5][3],u[10],v[10],ax[10],pairs[10][2],P;
 std::vector<D> rotations[5];bool timed=false;long nodes=0;
 std::chrono::steady_clock::time_point start;double limit;
 bool partial(int e){
  for(int i=0;i<n;i++)for(int a=0;a<3;a++)pos[i][a]=0;
  for(int rep=0;rep<n;rep++){
   bool change=false;
   for(int q=0;q<e;q++){
    int val=pos[u[q]][ax[q]]+dims[u[q]][ax[q]];
    if(val>pos[v[q]][ax[q]]){pos[v[q]][ax[q]]=val;change=true;}
   }
   if(!change)break;
   if(rep==n-1)return false;
  }
  for(int i=0;i<n;i++)for(int a=0;a<3;a++)if(pos[i][a]+dims[i][a]>C[a])return false;
  return true;
 }
 bool sep(int e){
  if((++nodes&1023)==0 && std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()>=limit){timed=true;return false;}
  if(e==P)return true;
  int i=pairs[e][0],j=pairs[e][1];
  for(int a=0;a<3;a++)if(dims[i][a]+dims[j][a]<=C[a])for(int direction=0;direction<2;direction++){
   u[e]=direction?j:i;v[e]=direction?i:j;ax[e]=a;
   if(partial(e+1)&&sep(e+1))return true;
   if(timed)return false;
  }
  return false;
 }
 bool orient(int i){
  if(i==n)return partial(0)&&sep(0);
  for(auto d:rotations[i]){
   for(int a=0;a<3;a++)dims[i][a]=d[a];
   if(orient(i+1))return true;
   if(timed)return false;
  }
  return false;
 }
};
extern "C" int pack(int n,const int* boxes,const int* container,double seconds,int* layout){
 if(n<1||n>5)return -2;
 Checker s;s.n=n;s.P=0;s.limit=seconds;s.start=std::chrono::steady_clock::now();
 for(int a=0;a<3;a++)s.C[a]=container[a];
 for(int i=0;i<n;i++){
  D d={boxes[3*i],boxes[3*i+1],boxes[3*i+2]};std::sort(d.begin(),d.end());
  do{if(d[0]<=s.C[0]&&d[1]<=s.C[1]&&d[2]<=s.C[2])s.rotations[i].push_back(d);}while(std::next_permutation(d.begin(),d.end()));
  for(int j=i+1;j<n;j++){s.pairs[s.P][0]=i;s.pairs[s.P++][1]=j;}
 }
 bool good=s.orient(0);
 if(good){for(int i=0;i<n;i++)for(int a=0;a<3;a++){layout[i*6+a]=s.pos[i][a];layout[i*6+3+a]=s.dims[i][a];}return 1;}
 return s.timed?0:-1;
}

#include <cmath>
#include <limits>
extern "C" void route(int n,const int* raw,int N,const double* lo,const double* hi,double* out){
 int ids[5];for(int i=0;i<n;i++)ids[i]=raw[i]+1;
 std::sort(ids,ids+n);n=std::unique(ids,ids+n)-ids;
 if(!n){out[0]=out[1]=0;return;}
 double bestlo=INFINITY,besthi=INFINITY;
 do{
  if(n>1&&ids[0]>ids[n-1])continue;
  double l=0,h=0;int prev=0;
  for(int i=0;i<=n;i++){
   int dest=i<n?ids[i]:0;
   l=std::nextafter(l+lo[prev*N+dest],-INFINITY);h=std::nextafter(h+hi[prev*N+dest],INFINITY);prev=dest;
  }
  bestlo=std::min(bestlo,l);besthi=std::min(besthi,h);
 }while(std::next_permutation(ids,ids+n));
 out[0]=-besthi;out[1]=-bestlo;
}
