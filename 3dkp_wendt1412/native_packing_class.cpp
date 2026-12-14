// Direct partial packing-class search. Fixed or orthogonally rotated, <=64 boxes.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <deque>
#include <stdexcept>
#include <vector>
using Bits=uint64_t;
using Graph=std::array<Bits,64>;
struct Edge {int a,u,v,s;};
struct State {std::array<Graph,3> p{},m{};std::array<unsigned,64> domains{};int depth=0;};
static int pop(Bits &b){int v=__builtin_ctzll(b);b&=b-1;return v;}
static Bits bit(int i){return Bits(1)<<i;}
static std::pair<int,int> pairkey(int u,int v){return {std::min(u,v),std::max(u,v)};}

// Golumbic implication-class decomposition: orient a forcing class, delete
// its undirected edges, and repeat. Final transitivity is always checked.
static bool orient(int n,const Graph &input,Graph &out){
    Graph g=input;out.fill(0);
    for(;;){
        int u=0;while(u<n&&!g[u])u++;if(u==n)break;
        int v=__builtin_ctzll(g[u]);Graph cls{};
        std::vector<std::pair<int,int>> q{{u,v}};cls[u]|=bit(v);
        for(size_t k=0;k<q.size();k++){
            auto [a,b]=q[k];
            Bits same=g[a]&~g[b]&~bit(b);
            while(same){int c=pop(same);if(cls[c]&bit(a))return false;
                if(!(cls[a]&bit(c))){cls[a]|=bit(c);q.emplace_back(a,c);}}
            same=g[b]&~g[a]&~bit(a);
            while(same){int c=pop(same);if(cls[b]&bit(c))return false;
                if(!(cls[c]&bit(b))){cls[c]|=bit(b);q.emplace_back(c,b);}}
        }
        for(auto [a,b]:q){out[a]|=bit(b);g[a]&=~bit(b);g[b]&=~bit(a);}
    }
    for(int u=0;u<n;u++){
        Bits vs=out[u];while(vs){int v=pop(vs);if(out[v]&~out[u])
            throw std::runtime_error("decomposition returned a nontransitive orientation");}
    }
    return true;
}

// An original-graph forcing path from (u,v) to (v,u) certifies failure.
// Missing edges used in forcing are already fixed overlaps in the search.
// Hence at least one present edge on the two paths must be deleted from H.
static std::vector<std::pair<int,int>> obstruction(int n,const Graph &g){
    std::array<int,4096> parent;parent.fill(-2);
    for(int u=0;u<n;u++){Bits vs=g[u];while(vs){int v=pop(vs),root=u*64+v;
        if(parent[root]!=-2)continue;
        std::vector<int> q{root};parent[root]=-1;
        for(size_t k=0;k<q.size();k++){
            int cur=q[k],a=cur/64,b=cur%64;
            std::vector<int> next;
            Bits cs=g[a]&~g[b]&~bit(b);while(cs){int c=pop(cs);next.push_back(a*64+c);}
            cs=g[b]&~g[a]&~bit(a);while(cs){int c=pop(cs);next.push_back(c*64+b);}
            for(int e:next){
                if(parent[e]!=-2)continue;
                parent[e]=cur;q.push_back(e);
                if(e==v*64+u){
                    std::vector<std::pair<int,int>> result;
                    for(int t=e;t!=-1;t=parent[t])result.push_back(pairkey(t/64,t%64));
                    std::sort(result.begin(),result.end());result.erase(std::unique(result.begin(),result.end()),result.end());return result;
                }
            }
        }
    }}
    // Full H is still a valid deletion obstruction after proven recognition
    // failure. This fallback is weaker, but never discards a valid completion.
    std::vector<std::pair<int,int>> all;
    for(int u=0;u<n;u++)for(int v=u+1;v<n;v++)if(g[u]&bit(v))all.emplace_back(u,v);
    return all;
}

struct Solver {
    int n; Bits all; int64_t d[64][3],cap[3];
    bool rotations=false; int option_count[64]{},group[64]{};
    bool strengthened=true;
    uint64_t extra[6]{};
    int64_t options[64][6][3]{}; int64_t *chosen=nullptr;
    std::chrono::steady_clock::time_point deadline;
    uint64_t *stats; int64_t *answer;
    int ticks=0;
    void check(){if((++ticks&255)==0 && std::chrono::steady_clock::now()>=deadline)throw 1;}
    bool set(State &s,std::deque<Edge>&q,int a,int u,int v,int sign){
        Graph &yes=sign?s.p[a]:s.m[a],&no=sign?s.m[a]:s.p[a];
        if(no[u]&bit(v))return false;
        if(!(yes[u]&bit(v))){yes[u]|=bit(v);yes[v]|=bit(u);q.push_back({a,u,v,sign});stats[1]++;}
        return true;
    }
    // Complete per-box orientation domains. Coordinatewise minima are a
    // relaxation only; a witness is accepted only when every domain is singleton.
    // Identical boxes use nondecreasing orientation indices to enumerate counts
    // rather than permutations of equal copies. Edge symmetry is disabled for
    // unresolved orientation domains (otherwise these symmetry rules conflict).
    bool domains(State&s,std::deque<Edge>&q,bool &changed){
        changed=false;if(!rotations)return true;
        bool again=true;
        auto reduce=[&](int i,unsigned mask){
            unsigned old=s.domains[i];s.domains[i]&=mask;
            if(old!=s.domains[i]){stats[13]+=__builtin_popcount(old)-__builtin_popcount(s.domains[i]);again=true;changed=true;}
            return s.domains[i]!=0;
        };
        while(again){
            again=false;
            for(int u=0;u<n;u++)for(int v=u+1;v<n;v++){
                check();
                if(group[u]==group[v]){
                    int lo=__builtin_ctz(s.domains[u]),hi=31-__builtin_clz(s.domains[v]);
                    if(!reduce(u,(1u<<(hi+1))-1)||!reduce(v,63u&~((1u<<lo)-1))){stats[15]++;return false;}
                }
                unsigned keepu=0,keepv=0;
                for(int i=0;i<option_count[u];i++)if(s.domains[u]&(1u<<i))
                    for(int j=0;j<option_count[v];j++)if(s.domains[v]&(1u<<j)){
                        bool valid=true,separates=false;
                        for(int a=0;a<3;a++){
                            bool fits=options[u][i][a]+options[v][j][a]<=cap[a];
                            if((s.m[a][u]&bit(v))&&!fits)valid=false;
                            if(!(s.p[a][u]&bit(v))&&fits)separates=true;
                        }
                        if(valid&&separates){keepu|=1u<<i;keepv|=1u<<j;}
                    }
                if(!reduce(u,keepu)||!reduce(v,keepv)){stats[15]++;return false;}
            }
        }
        for(int u=0;u<n;u++)for(int a=0;a<3;a++){
            int first=__builtin_ctz(s.domains[u]);d[u][a]=options[u][first][a];
            for(int i=first+1;i<option_count[u];i++)if(s.domains[u]&(1u<<i))d[u][a]=std::min(d[u][a],options[u][i][a]);
        }
        for(int a=0;a<3;a++)for(int u=0;u<n;u++)for(int v=u+1;v<n;v++)
            if(d[u][a]+d[v][a]>cap[a]&&!set(s,q,a,u,v,1))return false;
        return true;
    }
    // C4 forbidden pattern: four positive perimeter edges, two negative chords.
    bool c4pattern(State&s,std::deque<Edge>&q,int a,int i,int j,int k,int l){
        int us[6]={i,j,k,l,i,j},vs[6]={j,k,l,i,k,l};
        int count=0,missing=-1;
        for(int e=0;e<6;e++){
            int u=us[e],v=vs[e];bool positive=e<4;
            if((positive?s.m[a][u]:s.p[a][u])&bit(v))return true;
            if(!((positive?s.p[a][u]:s.m[a][u])&bit(v))){count++;missing=e;if(count>1)return true;}
        }
        if(!count){stats[3]++;return false;}
        stats[2]++;return set(s,q,a,us[missing],vs[missing],missing>=4);
    }
    // Paper section 4.3: maximum-weight clique on comparability-induced
    // subgraphs; greedy sufficient clique if recognition fails.
    int64_t clique_weight(const Graph&g,Bits vertices,int a){
        if(!vertices)return 0;
        if(strengthened){
            Graph induced{},dag{};Bits scan=vertices;
            while(scan){int u=pop(scan);induced[u]=g[u]&vertices;}
            if(orient(n,induced,dag)){
                extra[0]++;int indegree[64]={};int64_t dist[64]={};
                scan=vertices;while(scan){int u=pop(scan);Bits b=dag[u];while(b)indegree[pop(b)]++;}
                std::vector<int> ready;scan=vertices;
                while(scan){int u=pop(scan);if(!indegree[u])ready.push_back(u);}
                int64_t best=0;
                for(size_t k=0;k<ready.size();k++){
                    check();int u=ready[k];best=std::max(best,dist[u]+d[u][a]);Bits b=dag[u];
                    while(b){int v=pop(b);dist[v]=std::max(dist[v],dist[u]+d[u][a]);if(!--indegree[v])ready.push_back(v);}
                }
                return best;
            }
            extra[1]++;
        }
        int64_t weight=0;
        while(vertices){
            int best=__builtin_ctzll(vertices);Bits scan=vertices;
            while(scan){int j=pop(scan);if(d[j][a]>d[best][a])best=j;}
            weight+=d[best][a];vertices&=g[best];
        }
        return weight;
    }
    // Lemma 20 (Fekete/Schepers bounds paper), used at graph depth <= 5.
    // For box u, exclude its forced-overlap neighbors from possible stable
    // sets. A 0/1 subset-sum ignoring other conflicts gives a SAFE UPPER bound
    // on their possible total width. Stretch u by the unused width, then
    // repeat with the already conservative sizes. Never alter actual sizes.
    bool scale_prune(const State&s){
        if(!strengthened||s.depth>5)return false;
        for(int a=0;a<3;a++)if(cap[a]>10000)return false; // bounded DP work
        if(rotations)for(int u=0;u<n;u++)if(__builtin_popcount(s.domains[u])!=1)return false;
        extra[3]++;int64_t lifted[64][3];std::memcpy(lifted,d,sizeof(d));
        // A finite family of conservative floor scales, including identity.
        // Mixed products can detect overloads that ordinary volume misses.
        if(s.depth==0){
            struct Scale {std::array<int64_t,64> w{};int64_t cap;};
            std::array<std::vector<Scale>,3> maps;
            for(int a=0;a<3;a++){
                std::vector<int64_t> divisors;
                for(int k=1;k<=std::min<int64_t>(cap[a],16);k++)divisors.push_back(k);
                for(int u=0;u<n;u++)divisors.push_back(d[u][a]);
                for(int k=1;k<=8;k++)if(cap[a]/k)divisors.push_back(cap[a]/k);
                std::sort(divisors.begin(),divisors.end());divisors.erase(std::unique(divisors.begin(),divisors.end()),divisors.end());
                for(auto k:divisors){
                    check();Scale next;next.cap=cap[a]/k;for(int u=0;u<n;u++)next.w[u]=d[u][a]/k;
                    auto dominates=[&](const Scale&x,const Scale&y){for(int u=0;u<n;u++)if(x.w[u]*y.cap<y.w[u]*x.cap)return false;return true;};
                    bool redundant=false;for(const auto&old:maps[a])if(dominates(old,next)){redundant=true;break;}
                    if(redundant)continue;
                    maps[a].erase(std::remove_if(maps[a].begin(),maps[a].end(),[&](const Scale&old){return dominates(next,old);}),maps[a].end());
                    maps[a].push_back(next);
                }
            }
            for(const auto&x:maps[0])for(const auto&y:maps[1])for(const auto&z:maps[2]){
                check();__int128 volume=0;
                for(int u=0;u<n;u++)volume+=(__int128)x.w[u]*y.w[u]*z.w[u];
                if(volume>(__int128)x.cap*y.cap*z.cap){extra[4]++;return true;}
            }
        }
        auto exceeds=[&](){
            __int128 volume=0;for(int u=0;u<n;u++)volume+=(__int128)lifted[u][0]*lifted[u][1]*lifted[u][2];
            return volume>(__int128)cap[0]*cap[1]*cap[2];
        };
        for(int pass=0;pass<2;pass++)for(int a=0;a<3;a++)for(int u=0;u<n;u++){
            check();int room=int(cap[a]-lifted[u][a]);std::vector<unsigned char> dp(room+1,0);dp[0]=1;
            for(int v=0;v<n;v++)if(v!=u && !(s.p[a][u]&bit(v)) && lifted[v][a]<=room){
                int w=int(lifted[v][a]);for(int c=room;c>=w;c--){check();dp[c]|=dp[c-w];}
            }
            int best=room;while(!dp[best])best--;
            if(best<room){lifted[u][a]+=room-best;extra[5]++;if(exceeds()){extra[4]++;return true;}}
        }
        return false;
    }
    bool propagate(State&s,std::deque<Edge>&q){
        for(;;){
            bool changed=false;if(!domains(s,q,changed))return false;
            while(!q.empty()){
                check();Edge e=q.front();q.pop_front();
                int positives=0,freeaxis=-1;
                for(int a=0;a<3;a++)if(s.p[a][e.u]&bit(e.v))positives++;else freeaxis=a;
                if(positives==3)return false;
                if(positives==2&&!set(s,q,freeaxis,e.u,e.v,0))return false;
                // All four-vertex patterns containing the changed edge.
                for(int k=0;k<n;k++)if(k!=e.u&&k!=e.v)
                    for(int l=k+1;l<n;l++)if(l!=e.u&&l!=e.v){
                        check();
                        if(!c4pattern(s,q,e.a,e.u,e.v,k,l)||
                           !c4pattern(s,q,e.a,e.u,e.v,l,k)||
                           !c4pattern(s,q,e.a,e.u,k,e.v,l))return false;
                    }
            }
            // Greedy sufficient Avoid_cliques propagation. Never assumes a
            // failed greedy clique search proves absence of a larger clique.
            for(int a=0;a<3;a++)for(int u=0;u<n;u++)for(int v=u+1;v<n;v++){
                check();if(s.p[a][u]&bit(v))continue;
                Bits common=s.m[a][u]&s.m[a][v];
                int64_t weight=d[u][a]+d[v][a]+clique_weight(s.m[a],common,a);
                if(weight>cap[a]){
                    if(s.m[a][u]&bit(v)){stats[5]++;return false;}
                    stats[4]++;if(!set(s,q,a,u,v,1))return false;
                }else if(strengthened && !(s.m[a][u]&bit(v))){
                    // Lemma 8 / Avoid_cliques: if an overweight clique needs
                    // only free edges in ONE symmetry orbit, one of them must
                    // overlap; choose this representative without loss.
                    Bits tu=0,tv=0;for(int j=0;j<n;j++){
                        if(twins(s,u,j))tu|=bit(j);if(twins(s,v,j))tv|=bit(j);
                    }
                    if(__builtin_popcountll(tu)>1||__builtin_popcountll(tv)>1){
                        Graph g=s.m[a];bool added=false;
                        for(int x=0;x<n;x++)for(int y=x+1;y<n;y++)
                            if(((tu&bit(x))&&(tv&bit(y)))||((tv&bit(x))&&(tu&bit(y)))){
                                if(!(s.p[a][x]&bit(y))&&!(s.m[a][x]&bit(y))){g[x]|=bit(y);g[y]|=bit(x);added=true;}
                            }
                        if(added&&d[u][a]+d[v][a]+clique_weight(g,g[u]&g[v],a)>cap[a]){
                            extra[2]++;if(!set(s,q,a,u,v,1))return false;
                        }
                    }
                }
            }
            if(q.empty()){
                if(!domains(s,q,changed))return false;
                if(q.empty()&&!changed)return true;
            }
        }
    }
    bool twins(const State&s,int u,int v){
        if(u==v)return true;
        if(rotations && (group[u]!=group[v] || s.domains[u]!=s.domains[v] || __builtin_popcount(s.domains[u])!=1))return false;
        for(int a=0;a<3;a++)if(d[u][a]!=d[v][a]||
            ((s.p[a][u]^s.p[a][v])&~(bit(u)|bit(v)))||
            ((s.m[a][u]^s.m[a][v])&~(bit(u)|bit(v))))return false;
        return true;
    }
    // Return -1 conflict, 0 success, 1 forced augmentation, 2 branch.
    int test(State&s,Edge &choice){
        for(int a=0;a<3;a++){
            check();Graph h{},dag{};for(int u=0;u<n;u++)h[u]=all&~s.p[a][u]&~bit(u);
            std::vector<std::pair<int,int>> need;stats[6]++;
            if(!orient(n,h,dag)){stats[7]++;need=obstruction(n,h);}
            else {
                // Maximum-weight clique in comparability graph = longest
                // weighted path in any transitive orientation.
                int indegree[64]={},parent[64];int64_t coord[64]={};std::fill(parent,parent+64,-1);
                for(int u=0;u<n;u++){Bits b=dag[u];while(b)indegree[pop(b)]++;}
                std::vector<int> ready;for(int u=0;u<n;u++)if(!indegree[u])ready.push_back(u);
                int largest=0;
                for(size_t k=0;k<ready.size();k++){
                    int u=ready[k];if(coord[u]+d[u][a]>coord[largest]+d[largest][a])largest=u;
                    Bits b=dag[u];while(b){int v=pop(b);
                        if(coord[v]<coord[u]+d[u][a]){coord[v]=coord[u]+d[u][a];parent[v]=u;}
                        if(!--indegree[v])ready.push_back(v);
                    }
                }
                if(int(ready.size())!=n)throw std::runtime_error("cyclic orientation");
                if(coord[largest]+d[largest][a]>cap[a]){
                    stats[8]++;std::vector<int> clique;
                    for(int u=largest;u!=-1;u=parent[u])clique.push_back(u);
                    for(size_t i=0;i<clique.size();i++)for(size_t j=i+1;j<clique.size();j++)need.push_back(pairkey(clique[i],clique[j]));
                }else{
                    for(int u=0;u<n;u++)answer[3*u+a]=coord[u];
                    bool found=false;
                    for(int u=0;u<n&&!found;u++)for(int v=u+1;v<n&&!found;v++)if(!(s.p[a][u]&bit(v))){
                        Bits common=s.p[a][u]&s.p[a][v];
                        while(common&&!found){int k=pop(common);Bits others=common&~s.p[a][k];
                            if(others){int l=__builtin_ctzll(others);need={pairkey(u,v),pairkey(k,l)};found=true;stats[9]++;}}
                    }
                }
            }
            if(!need.empty()){
                std::vector<std::pair<int,int>> available;
                for(auto [u,v]:need)if(!(s.m[a][u]&bit(v)))available.emplace_back(u,v);
                if(available.empty())return -1;
                auto best=*std::max_element(available.begin(),available.end(),[&](auto x,auto y){return d[x.first][a]+d[x.second][a]<d[y.first][a]+d[y.second][a];});
                choice={a,best.first,best.second,1};return available.size()==1?1:2;
            }
        }
        return 0;
    }
    int run(){
        State root;std::deque<Edge> initial;
        if(rotations){
            for(int u=0;u<n;u++){if(!option_count[u])return 0;root.domains[u]=(1u<<option_count[u])-1;}
            bool changed=false;if(!domains(root,initial,changed))return 0;
        }
        for(int a=0;a<3;a++)for(int u=0;u<n;u++)for(int v=u+1;v<n;v++)
            if(d[u][a]+d[v][a]>cap[a])set(root,initial,a,u,v,1);
        if(!propagate(root,initial))return 0;
        std::vector<State> stack{root};
        while(!stack.empty()){
            if(std::chrono::steady_clock::now()>=deadline)throw 1;
            State s=stack.back();stack.pop_back();stats[0]++;
            if(rotations){std::deque<Edge>q;if(!propagate(s,q))continue;}
            for(;;){
                // Resolve orientation domains before graph enumeration. This
                // avoids spending the budget enumerating artificial overlap
                // graphs for coordinatewise-minimum (nonphysical) boxes.
                int variable=-1;
                if(rotations)for(int u=0;u<n;u++)if(__builtin_popcount(s.domains[u])>1){variable=u;break;}
                if(variable>=0){
                    stats[12]++;
                    for(int i=option_count[variable]-1;i>=0;i--)if(s.domains[variable]&(1u<<i)){
                        State child=s;child.domains[variable]=1u<<i;stack.push_back(child);
                    }
                    stats[11]=std::max<uint64_t>(stats[11],stack.size());break;
                }
                if(scale_prune(s))break;
                Edge choice{};int result=test(s,choice);
                if(result==-1)break;
                if(result==0){
                    if(rotations){stats[14]++;for(int u=0;u<n;u++)for(int a=0;a<3;a++)chosen[3*u+a]=d[u][a];}
                    return 1;
                }
                if(result==1){std::deque<Edge>q;if(!set(s,q,choice.a,choice.u,choice.v,1)||!propagate(s,q))break;continue;}
                // Negative branch also excludes edges interchangeable at this
                // parent. The positive sibling covers their isomorphic cases.
                s.depth++;State negative=s;std::deque<Edge> nq;bool ok=true;
                for(int u=0;u<n;u++)for(int v=u+1;v<n;v++){
                    if((twins(s,u,choice.u)&&twins(s,v,choice.v))||
                       (twins(s,u,choice.v)&&twins(s,v,choice.u))){
                        if(!set(negative,nq,choice.a,u,v,0))ok=false;else stats[10]++;
                    }
                }
                if(ok&&propagate(negative,nq))stack.push_back(negative);
                // Propagating the negative child changed the solver's relaxed
                // lengths; restore the positive child's domains before use.
                std::deque<Edge> pq;
                if(set(s,pq,choice.a,choice.u,choice.v,1)&&propagate(s,pq))stack.push_back(s);
                stats[11]=std::max<uint64_t>(stats[11],stack.size());break;
            }
        }
        return 0;
    }
};
extern "C" int pc_orient(int n,const uint64_t *g,uint64_t *out){
    if(n<0||n>64)return -1;
    try{Graph input{},result{};for(int i=0;i<n;i++)input[i]=g[i];
        bool ok=orient(n,input,result);for(int i=0;i<n;i++)out[i]=result[i];return ok?1:0;
    }catch(...){return -1;}
}
static int solve_fixed(int n,const int64_t*d,const int64_t*cap,double seconds,int64_t*out,uint64_t*stats,bool enhanced,uint64_t*extra){
    if(n<1||n>64)return -2;
    Solver s;s.strengthened=enhanced;s.n=n;s.all=n==64?~Bits(0):(bit(n)-1);s.stats=stats;s.answer=out;
    std::fill(stats,stats+12,0);for(int i=0;i<n;i++)for(int a=0;a<3;a++)s.d[i][a]=d[3*i+a];
    for(int a=0;a<3;a++)s.cap[a]=cap[a];
    s.deadline=std::chrono::steady_clock::now()+std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(seconds));
    int result;try{result=s.run();}catch(int){result=-1;}catch(...){result=-2;}
    if(extra)std::copy(s.extra,s.extra+6,extra);return result;
}
static int solve_rot(int n,const int64_t*original,const int64_t*cap,double seconds,int64_t*out,int64_t*chosen,uint64_t*stats,bool enhanced,uint64_t*extra){
    if(n<1||n>64)return -2;
    Solver s;s.strengthened=enhanced;s.n=n;s.rotations=true;s.all=n==64?~Bits(0):(bit(n)-1);s.stats=stats;s.answer=out;s.chosen=chosen;
    std::fill(stats,stats+16,0);for(int a=0;a<3;a++)s.cap[a]=cap[a];
    for(int u=0;u<n;u++){
        std::array<int64_t,3> shape{original[3*u],original[3*u+1],original[3*u+2]};
        std::sort(shape.begin(),shape.end());
        do {if(shape[0]<=cap[0]&&shape[1]<=cap[1]&&shape[2]<=cap[2]){
            int k=s.option_count[u]++;for(int a=0;a<3;a++)s.options[u][k][a]=shape[a];
        }}while(std::next_permutation(shape.begin(),shape.end()));
        s.group[u]=u;
        for(int v=0;v<u;v++)if(s.option_count[v]==s.option_count[u]&&
            std::memcmp(s.options[u],s.options[v],sizeof(s.options[u]))==0){s.group[u]=s.group[v];break;}
    }
    s.deadline=std::chrono::steady_clock::now()+std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(seconds));
    int result;try{result=s.run();}catch(int){result=-1;}catch(...){result=-2;}
    if(extra)std::copy(s.extra,s.extra+6,extra);return result;
}
extern "C" int pc_solve(int n,const int64_t*d,const int64_t*cap,double seconds,int64_t*out,uint64_t*stats){return solve_fixed(n,d,cap,seconds,out,stats,false,nullptr);}
extern "C" int pc_solve_rot(int n,const int64_t*d,const int64_t*cap,double seconds,int64_t*out,int64_t*chosen,uint64_t*stats){return solve_rot(n,d,cap,seconds,out,chosen,stats,false,nullptr);}
extern "C" int pc_solve_ex(int n,const int64_t*d,const int64_t*cap,double seconds,int64_t*out,int64_t*chosen,uint64_t*stats,int rotations,int enhanced){
    std::fill(stats,stats+22,0);
    if(rotations)return solve_rot(n,d,cap,seconds,out,chosen,stats,enhanced,stats+16);
    std::copy(d,d+3*n,chosen);return solve_fixed(n,d,cap,seconds,out,stats,enhanced,stats+16);
}
