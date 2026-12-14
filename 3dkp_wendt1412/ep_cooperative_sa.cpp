// Cooperative population experiment; shares the validated shaded decoder.
#define EP_GUIDED_LIBRARY
#include "ep_guided_sa.cpp"
#include <set>
struct Genotype { Triple seq; std::vector<Point> dims; };
struct Chain { Genotype state; Problem geometry; Layout layout; std::mt19937_64 rng; uint64_t local=0,accepted=0; };
int pick(std::mt19937_64& rng,int n){return std::uniform_int_distribution<int>(0,n-1)(rng);}
double unit(std::mt19937_64& rng){return std::generate_canonical<double,53>(rng);}
Genotype import_box(Genotype recipient,const Genotype& peer,int box,bool rotations) {
    for(int a=0;a<3;++a) {
        auto it=std::find(peer.seq[a].begin(),peer.seq[a].end(),box);
        int previous=it==peer.seq[a].begin()?-1:*(it-1);
        auto& seq=recipient.seq[a];seq.erase(std::find(seq.begin(),seq.end(),box));
        seq.insert(previous<0?seq.begin():std::find(seq.begin(),seq.end(),previous)+1,box);
    }
    if(rotations)recipient.dims[box]=peer.dims[box];
    return recipient;
}
std::vector<Point> orientations(Point dims){std::sort(dims.begin(),dims.end());std::vector<Point> out;do{out.push_back(dims);}while(std::next_permutation(dims.begin(),dims.end()));return out;}
void print_genotype(const Genotype& g){
    std::cout<<"\"genome\":[";
    for(int k=0;k<3;++k){if(k)std::cout<<',';std::cout<<'[';for(size_t q=0;q<g.seq[k].size();++q){if(q)std::cout<<',';std::cout<<g.seq[k][q];}std::cout<<']';}
    std::cout<<"],\"dimensions\":[";
    for(size_t i=0;i<g.dims.size();++i){if(i)std::cout<<',';auto d=g.dims[i];std::cout<<'['<<d[0]<<','<<d[1]<<','<<d[2]<<']';}std::cout<<']';
}
#ifndef EP_COOP_LIBRARY
int main(int argc,char** argv){try {
    std::cout<<std::setprecision(15);Problem base=read_problem();
    if(argc!=9)throw std::runtime_error("seconds seed population cooperate(0|1) rotations(0|1) max_rounds(0=time) interval coop_probability");
    double seconds=std::stod(argv[1]);uint64_t seed=std::stoull(argv[2]);int pop=std::stoi(argv[3]);
    bool cooperate=std::stoi(argv[4])!=0,rotate=std::stoi(argv[5])!=0;
    int max_rounds=std::stoi(argv[6]),interval=std::stoi(argv[7]);double coop_probability=std::stod(argv[8]);
    if(!std::isfinite(seconds)||seconds<=0||pop<1||pop>100||interval<1||max_rounds<0||!std::isfinite(coop_probability)||coop_probability<0||coop_probability>1)throw std::runtime_error("invalid parameters");
    std::vector<std::vector<Point>> choices;for(auto d:base.dims)choices.push_back(orientations(d));
    std::vector<Chain> chains;std::vector<long long> initial;
    for(int k=0;k<pop;++k){
        Chain c;c.geometry=base;c.rng.seed(seed+uint64_t(k)*0x9e3779b97f4a7c15ULL);c.state.dims=base.dims;
        for(auto& seq:c.state.seq){seq.resize(base.n);std::iota(seq.begin(),seq.end(),0);std::shuffle(seq.begin(),seq.end(),c.rng);}
        c.layout=decode(c.geometry,c.state.seq,true);initial.push_back(c.layout.profit);chains.push_back(std::move(c));
    }
    int champion=std::max_element(initial.begin(),initial.end())-initial.begin();
    Layout best=chains[champion].layout;Genotype best_state=chains[champion].state;
    uint64_t local_steps=0,accepted=0,worse=0,guided=0,rotations=0,coop_attempts=0,coop_accepted=0,coop_improved=0,coop_noops=0,coop_best=0,coop_worse=0;
    std::array<std::array<uint64_t,5>,10> bins{}; // proposals, worsening proposals, accepted worsening, guided, rotations
    auto start=std::chrono::steady_clock::now();auto elapsed=[&](){return std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();};
    std::vector<std::pair<double,long long>> history{{0,best.profit}};
    struct Trace { double time,temp;long long best;int unique;std::vector<long long> profits; };
    std::vector<Trace> trace;double next_sample=0,best_time=0;int rounds=0;double temperature=.02;
    auto sample=[&](bool force){double now=elapsed();if(!force&&now<next_sample)return;
        Trace t{now,temperature,best.profit,0,{}};std::set<std::vector<int>> unique;
        for(auto& c:chains){t.profits.push_back(c.layout.profit);std::vector<int> key;for(auto& seq:c.state.seq)key.insert(key.end(),seq.begin(),seq.end());for(auto d:c.state.dims)key.insert(key.end(),d.begin(),d.end());unique.insert(std::move(key));}
        t.unique=int(unique.size());trace.push_back(std::move(t));next_sample=now+1.0;};
    auto record_best=[&](const Chain& c,bool from_coop){if(c.layout.profit>best.profit){best=c.layout;best_state=c.state;best_time=elapsed();history.emplace_back(best_time,best.profit);if(from_coop)++coop_best;}};
    auto accept=[&](long long current,long long trial,std::mt19937_64& rng){return trial>=current||unit(rng)<std::exp(-(double(current-trial)/current)/temperature);};
    sample(true);
    while((!max_rounds||rounds<max_rounds)&&elapsed()<seconds){
        bool completed=true;
        for(int k=0;k<pop&&completed;++k){auto& c=chains[k];
            for(int step=0;step<interval;++step){
                double now=elapsed();if(now>=seconds){completed=false;break;}
                double fraction=max_rounds?double(rounds*pop*interval+k*interval+step)/(double(max_rounds)*pop*interval):now/seconds;
                temperature=.02*std::pow(.0001/.02,std::min(1.0,fraction));int bin=std::min(9,int(fraction*10));
                sample(false);
                int i=-1,j=-1,mask=0;std::array<int,3> a{},b{};Point previous{};bool rotation=false,was_guided=false;
                if(rotate&&unit(c.rng)<.1){
                    i=pick(c.rng,base.n);std::vector<Point> alternatives;for(auto d:choices[i])if(d!=c.state.dims[i])alternatives.push_back(d);
                    if(!alternatives.empty()){rotation=true;previous=c.state.dims[i];c.state.dims[i]=alternatives[pick(c.rng,int(alternatives.size()))];c.geometry.dims[i]=c.state.dims[i];}
                }
                if(!rotation&&base.n>1){
                    i=pick(c.rng,base.n);j=pick(c.rng,base.n-1);if(j>=i)++j;mask=1+pick(c.rng,7);
                    if(unit(c.rng)<.8)was_guided=guided_pair(c.geometry,c.state.seq,c.layout,c.rng,i,j,mask);
                    for(int axis=0;axis<3;++axis)if(mask&(1<<axis)){auto& seq=c.state.seq[axis];a[axis]=std::find(seq.begin(),seq.end(),i)-seq.begin();b[axis]=std::find(seq.begin(),seq.end(),j)-seq.begin();std::swap(seq[a[axis]],seq[b[axis]]);}
                }
                Layout trial=decode(c.geometry,c.state.seq,true);bool declining=trial.profit<c.layout.profit;
                ++local_steps;++c.local;++bins[bin][0];bins[bin][1]+=declining;guided+=was_guided;rotations+=rotation;bins[bin][3]+=was_guided;bins[bin][4]+=rotation;
                if(accept(c.layout.profit,trial.profit,c.rng)){++accepted;++c.accepted;worse+=declining;bins[bin][2]+=declining;c.layout=std::move(trial);record_best(c,false);}
                else if(rotation){c.state.dims[i]=previous;c.geometry.dims[i]=previous;}
                else for(int axis=0;axis<3;++axis)if(mask&(1<<axis))std::swap(c.state.seq[axis][a[axis]],c.state.seq[axis][b[axis]]);
            }
        }
        if(!completed)break;
        ++rounds;
        if(cooperate&&pop>1&&coop_probability>0){
            std::vector<Genotype> peers;for(auto& c:chains)peers.push_back(c.state);
            for(int k=0;k<pop;++k){if(elapsed()>=seconds)break;auto& c=chains[k];
                if(unit(c.rng)>=coop_probability)continue;
                int donor=pick(c.rng,pop-1);if(donor>=k)++donor;int box=pick(c.rng,base.n);
                Genotype proposal=import_box(c.state,peers[donor],box,rotate);++coop_attempts;
                if(proposal.seq==c.state.seq&&proposal.dims==c.state.dims)++coop_noops;
                Problem geometry=base;geometry.dims=proposal.dims;Layout trial=decode(geometry,proposal.seq,true);
                bool improvement=trial.profit>c.layout.profit,declining=trial.profit<c.layout.profit;
                // One shared time-dependent temperature, including cooperation.
                double f=max_rounds?double(rounds)/max_rounds:elapsed()/seconds;temperature=.02*std::pow(.0001/.02,std::min(1.0,f));
                if(accept(c.layout.profit,trial.profit,c.rng)){++coop_accepted;coop_improved+=improvement;coop_worse+=declining;c.state=std::move(proposal);c.geometry=std::move(geometry);c.layout=std::move(trial);record_best(c,true);}
            }
        }
    }
    sample(true);
    std::cout<<'{';print_layout(best);std::cout<<',';print_genotype(best_state);
    std::cout<<",\"population\":"<<pop<<",\"cooperate\":"<<(cooperate?"true":"false")<<",\"rotations_allowed\":"<<(rotate?"true":"false")<<",\"seconds\":"<<elapsed()<<",\"best_time\":"<<best_time<<",\"rounds\":"<<rounds<<",\"local_steps\":"<<local_steps<<",\"accepted\":"<<accepted<<",\"accepted_worse\":"<<worse<<",\"guided_moves\":"<<guided<<",\"rotation_moves\":"<<rotations<<",\"coop_attempts\":"<<coop_attempts<<",\"coop_accepted\":"<<coop_accepted<<",\"coop_improved\":"<<coop_improved<<",\"coop_noops\":"<<coop_noops<<",\"coop_new_best\":"<<coop_best<<",\"coop_accepted_worse\":"<<coop_worse<<",\"initial_objectives\":[";
    for(int k=0;k<pop;++k){if(k)std::cout<<',';std::cout<<initial[k];}
    std::cout<<"],\"history\":[";for(size_t k=0;k<history.size();++k){if(k)std::cout<<',';std::cout<<'['<<history[k].first<<','<<history[k].second<<']';}
    std::cout<<"],\"trace\":[";for(size_t k=0;k<trace.size();++k){if(k)std::cout<<',';auto& t=trace[k];std::cout<<"{\"seconds\":"<<t.time<<",\"temperature\":"<<t.temp<<",\"best\":"<<t.best<<",\"unique\":"<<t.unique<<",\"current_profits\":[";for(int j=0;j<pop;++j){if(j)std::cout<<',';std::cout<<t.profits[j];}std::cout<<"]}";}
    std::cout<<"],\"final_chains\":[";for(int k=0;k<pop;++k){if(k)std::cout<<',';auto& c=chains[k];std::cout<<'{';print_layout(c.layout);std::cout<<',';print_genotype(c.state);std::cout<<",\"local_steps\":"<<c.local<<",\"accepted\":"<<c.accepted<<'}';}
    std::cout<<"]}\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
#endif
