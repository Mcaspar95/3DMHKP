// Controlled slower-cooling and critical-path experiment on the shaded EP decoder.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
using Triple = std::array<std::vector<int>,3>;
using Point = std::array<int,3>;
struct Problem { int n; Point bin; std::vector<Point> dims; std::vector<int> profit; };
struct Layout { long long profit=0; std::vector<Point> pos; std::vector<int> inside; std::vector<std::array<uint64_t,3>> binding; };
Problem read_problem() {
    Problem p;
    if (!(std::cin >> p.n >> p.bin[0] >> p.bin[1] >> p.bin[2]) || p.n<1 || p.n>64)
        throw std::runtime_error("invalid problem size");
    for (int x:p.bin) if(x<=0) throw std::runtime_error("invalid bin");
    p.dims.resize(p.n); p.profit.resize(p.n);
    for(int i=0;i<p.n;++i) {
        if(!(std::cin>>p.dims[i][0]>>p.dims[i][1]>>p.dims[i][2]>>p.profit[i])) throw std::runtime_error("invalid item");
        for(int x:p.dims[i]) if(x<=0) throw std::runtime_error("invalid dimensions");
        if(p.profit[i]<0) throw std::runtime_error("negative profit");
    }
    return p;
}
Layout decode(const Problem& p,const Triple& s,bool shaded) {
    std::array<std::vector<int>,2> rank;
    for(int k=0;k<2;++k){rank[k].resize(p.n);for(int q=0;q<p.n;++q)rank[k][s[2*k][q]]=q;}
    Layout out; out.pos.resize(p.n); out.binding.resize(p.n); std::vector<int> active; active.reserve(p.n);
    for(int i:s[1]) {
        Point v{0,0,0};
        for(int j:active) {
            bool a=rank[0][j]<rank[0][i], c=rank[1][j]<rank[1][i];
            int axis=(a&&!c)?0:(!a&&c)?1:2;
            int endpoint=out.pos[j][axis]+p.dims[j][axis];
            if(endpoint>v[axis]) {v[axis]=endpoint;out.binding[i][axis]=uint64_t(1)<<j;}
            else if(endpoint==v[axis]) out.binding[i][axis]|=uint64_t(1)<<j;
        }
        out.pos[i]=v;
        if(v[0]+p.dims[i][0]<=p.bin[0] && v[1]+p.dims[i][1]<=p.bin[1] && v[2]+p.dims[i][2]<=p.bin[2]) {
            out.profit+=p.profit[i]; out.inside.push_back(i);
        }
        if(shaded) active.erase(std::remove_if(active.begin(),active.end(),[&](int j){
            return out.pos[j][0]+p.dims[j][0]<=v[0]+p.dims[i][0] &&
                   out.pos[j][1]+p.dims[j][1]<=v[1]+p.dims[i][1] &&
                   out.pos[j][2]+p.dims[j][2]<v[2]+p.dims[i][2];
        }),active.end());
        active.push_back(i);
    }
    return out;
}
void print_layout(const Layout& v) {
    std::cout<<"\"objective\":"<<v.profit<<",\"positions\":[";
    for(size_t i=0;i<v.pos.size();++i) {if(i)std::cout<<',';auto p=v.pos[i];std::cout<<'['<<p[0]<<','<<p[1]<<','<<p[2]<<']';}
    std::cout<<"],\"inside\":[";
    for(size_t i=0;i<v.inside.size();++i){if(i)std::cout<<',';std::cout<<v.inside[i];}
    std::cout<<"],\"binding\":[";
    for(size_t i=0;i<v.binding.size();++i){if(i)std::cout<<',';auto b=v.binding[i];std::cout<<'['<<b[0]<<','<<b[1]<<','<<b[2]<<']';}
    std::cout<<']';
}
// Exact volume knapsack, profit-indexed DP. Minimal volume among equal-profit subsets.
std::pair<int,int> relaxation(const Problem& p) {
    int total=std::accumulate(p.profit.begin(),p.profit.end(),0);
    if(total>10000000)throw std::runtime_error("profit-indexed DP limit exceeded");
    long long cap=1LL*p.bin[0]*p.bin[1]*p.bin[2], inf=std::numeric_limits<long long>::max()/4;
    std::vector<long long> volume(total+1,inf); std::vector<int> count(total+1,0);volume[0]=0;
    int reach=0;
    for(int i=0;i<p.n;++i) {
        long long w=1LL*p.dims[i][0]*p.dims[i][1]*p.dims[i][2]; int profit=p.profit[i];
        for(int v=reach;v>=0;--v)if(volume[v]!=inf && volume[v]+w<volume[v+profit]){
            volume[v+profit]=volume[v]+w;count[v+profit]=count[v]+1;
        }
        reach+=profit;
    }
    for(int v=total;v>=0;--v)if(volume[v]<=cap)return {v,count[v]};
    return {0,0};
}
// Bindings are captured before each placement's shading removal. Thus only
// constraints actually used by the shaded decoder can guide the search.
bool guided_pair(const Problem& p,const Triple& s,const Layout& current,
                 std::mt19937_64& rng,int& first,int& second,int& mask) {
    std::vector<double> weights(p.n,0.0); double total=0;
    for(int i=0;i<p.n;++i) {
        double excess=0;bool fits=true;
        for(int a=0;a<3;++a){fits &= p.dims[i][a]<=p.bin[a];excess+=std::max(0.0,double(current.pos[i][a]+p.dims[i][a]-p.bin[a])/p.bin[a]);}
        if(fits&&excess>0&&p.profit[i]>0)total+=(weights[i]=p.profit[i]/(1+excess));
    }
    if(total==0)return false;
    int target=std::discrete_distribution<int>(weights.begin(),weights.end())(rng);
    std::array<double,3> excess{};
    for(int a=0;a<3;++a)excess[a]=std::max(0.0,double(current.pos[target][a]+p.dims[target][a]-p.bin[a])/p.bin[a]);
    int axis=std::discrete_distribution<int>(excess.begin(),excess.end())(rng);
    uint64_t visited=0;std::vector<int> pending{target};std::vector<std::pair<int,int>> edges;
    while(!pending.empty()) {
        int child=pending.back();pending.pop_back();uint64_t bit=uint64_t(1)<<child;
        if(visited&bit)continue;
        visited|=bit;
        uint64_t parents=current.binding[child][axis];
        while(parents){int parent=__builtin_ctzll(parents);parents&=parents-1;edges.emplace_back(parent,child);pending.push_back(parent);}
    }
    if(edges.empty())return false;
    auto edge=edges[std::uniform_int_distribution<int>(0,int(edges.size())-1)(rng)];
    first=edge.first;second=edge.second;
    bool a=std::find(s[0].begin(),s[0].end(),first)<std::find(s[0].begin(),s[0].end(),second);
    bool c=std::find(s[2].begin(),s[2].end(),first)<std::find(s[2].begin(),s[2].end(),second);
    std::vector<int> masks;
    for(int m=1;m<=7;++m){bool aa=a^bool(m&1),cc=c^bool(m&4);int new_axis=(aa&&!cc)?0:(!aa&&cc)?1:2;
        if((m&2)||new_axis!=axis)masks.push_back(m);}
    mask=masks[std::uniform_int_distribution<int>(0,int(masks.size())-1)(rng)];
    return true;
}
#ifndef EP_GUIDED_LIBRARY
int main(int argc,char** argv) {try {
    std::cout<<std::setprecision(15);
    Problem p=read_problem(); std::string mode=argc>1?argv[1]:"relax";
    if(mode=="relax") {auto [ub,n1]=relaxation(p);std::cout<<"{\"upper_bound\":"<<ub<<",\"n1\":"<<n1<<"}\n";return 0;}
    if(mode=="decode") {
        Triple s;for(auto& seq:s){seq.resize(p.n);std::vector<bool> seen(p.n);for(int& i:seq){if(!(std::cin>>i)||i<0||i>=p.n||seen[i])throw std::runtime_error("invalid permutation");seen[i]=true;}}
        std::cout<<'{';print_layout(decode(p,s,argc>2?std::stoi(argv[2])!=0:true));std::cout<<"}\n";return 0;
    }
    if(mode!="search"||argc!=11)throw std::runtime_error("search seconds seed n1 mask_classes(7|5) shaded(0|1) max_steps(0=unlimited) guidance_probability start_temperature end_temperature");
    double seconds=std::stod(argv[2]);uint64_t seed=std::stoull(argv[3]);int n1=std::stoi(argv[4]),classes=std::stoi(argv[5]);
    bool shaded=std::stoi(argv[6])!=0;uint64_t limit=std::stoull(argv[7]);
    double guidance=std::stod(argv[8]),start_temp=std::stod(argv[9]),end_temp=std::stod(argv[10]);
    if(!std::isfinite(guidance)||guidance<0||guidance>1||!std::isfinite(start_temp)||!std::isfinite(end_temp)||end_temp<=0||start_temp<end_temp||classes!=7||!shaded)throw std::runtime_error("invalid experiment settings");
    if(!std::isfinite(seconds)||seconds<=0||n1<=0||(classes!=5&&classes!=7))throw std::runtime_error("invalid search settings");
    std::mt19937_64 rng(seed);auto draw=[&](int n){return std::uniform_int_distribution<int>(0,n-1)(rng);};
    Triple s;for(auto& seq:s){seq.resize(p.n);std::iota(seq.begin(),seq.end(),0);std::shuffle(seq.begin(),seq.end(),rng);}
    Layout current=decode(p,s,shaded),best=current;Triple best_s=s;long long initial=current.profit;
    uint64_t steps=0,accepted=0,worse=0,equal=0,guided=0;
    std::array<std::array<uint64_t,4>,10> bins{}; // proposed, worse proposed, worse accepted, guided
    double temperature=start_temp;
    auto start=std::chrono::steady_clock::now();auto elapsed=[&](){return std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();};
    double best_time=0;std::vector<std::pair<double,long long>> history{{0,best.profit}};
    while((!limit||steps<limit)&&elapsed()<seconds&&p.n>1) {
        double fraction=limit?double(steps)/limit:elapsed()/seconds;
        temperature=start_temp*std::pow(end_temp/start_temp,std::min(1.0,fraction));
        int bin=std::min(9,int(fraction*10));
        int i=draw(p.n),j=draw(p.n-1);if(j>=i)++j;
        int mask=1+draw(7);
        if(classes==5){int k=draw(5);int pair_masks[]={3,5,6,7};mask=k==0?(1<<draw(3)):pair_masks[k-1];}
        bool was_guided=false;
        if(guidance>0 && std::generate_canonical<double,53>(rng)<guidance)
            was_guided=guided_pair(p,s,current,rng,i,j,mask);
        guided+=was_guided;++bins[bin][0];bins[bin][3]+=was_guided;
        std::array<int,3> a{},b{};
        for(int k=0;k<3;++k)if(mask&(1<<k)){a[k]=std::find(s[k].begin(),s[k].end(),i)-s[k].begin();b[k]=std::find(s[k].begin(),s[k].end(),j)-s[k].begin();std::swap(s[k][a[k]],s[k][b[k]]);}
        Layout trial=decode(p,s,shaded);bool accept=trial.profit>=current.profit;
        if(!accept){++bins[bin][1];double loss=double(current.profit-trial.profit)/current.profit;
            accept=std::generate_canonical<double,53>(rng)<std::exp(-loss/temperature);if(accept)++bins[bin][2];}
        ++steps;
        if(accept){worse+=trial.profit<current.profit;equal+=trial.profit==current.profit;++accepted;current=std::move(trial);
            if(current.profit>best.profit){best=current;best_s=s;best_time=elapsed();history.emplace_back(best_time,best.profit);}
        }else for(int k=0;k<3;++k)if(mask&(1<<k))std::swap(s[k][a[k]],s[k][b[k]]);
    }
    std::cout<<'{';print_layout(best);
    std::cout<<",\"initial_objective\":"<<initial<<",\"final_objective\":"<<current.profit<<",\"steps\":"<<steps<<",\"accepted\":"<<accepted<<",\"accepted_worse\":"<<worse<<",\"accepted_equal\":"<<equal<<",\"seconds\":"<<elapsed()<<",\"best_time\":"<<best_time<<",\"guided_moves\":"<<guided<<",\"guidance_probability\":"<<guidance<<",\"start_temperature\":"<<start_temp<<",\"end_temperature\":"<<end_temp<<",\"genome\":[";
    for(int k=0;k<3;++k){if(k)std::cout<<',';std::cout<<'[';for(int q=0;q<p.n;++q){if(q)std::cout<<',';std::cout<<best_s[k][q];}std::cout<<']';}
    std::cout<<"],\"acceptance_bins\":[";
    for(int k=0;k<10;++k){if(k)std::cout<<',';auto b=bins[k];std::cout<<'['<<b[0]<<','<<b[1]<<','<<b[2]<<','<<b[3]<<']';}
    std::cout<<"],\"history\":[";for(size_t i=0;i<history.size();++i){if(i)std::cout<<',';std::cout<<'['<<history[i].first<<','<<history[i].second<<']';}std::cout<<"]}\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
#endif
