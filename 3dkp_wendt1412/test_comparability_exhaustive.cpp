#include "native_packing_class.cpp"
#include <iostream>
int main(){
 int n=6;std::vector<std::pair<int,int>> pairs;
 for(int i=0;i<n;i++)for(int j=i+1;j<n;j++)pairs.emplace_back(i,j);
 for(int mask=0;mask<(1<<15);mask++){
  Graph g{},out{};for(int k=0;k<15;k++)if(mask>>k&1){auto [u,v]=pairs[k];g[u]|=bit(v);g[v]|=bit(u);}
  bool actual=orient(n,g,out),expected=false;std::array<int,6> perm{0,1,2,3,4,5};
  do {int rank[6];for(int k=0;k<n;k++)rank[perm[k]]=k;Graph arcs{};
   for(auto [u,v]:pairs)if(g[u]&bit(v)){if(rank[u]<rank[v])arcs[u]|=bit(v);else arcs[v]|=bit(u);}
   bool valid=true;for(int u=0;u<n&&valid;u++)for(int v=0;v<n;v++)if(arcs[u]&bit(v))if(arcs[v]&~arcs[u]){valid=false;break;}
   if(valid){expected=true;break;}
  }while(std::next_permutation(perm.begin(),perm.end()));
  if(actual!=expected){std::cerr<<"mismatch "<<mask<<std::endl;return 1;}
 }
 std::cout<<"All 32768 six-vertex graphs match independent permutation enumeration\n";
}
