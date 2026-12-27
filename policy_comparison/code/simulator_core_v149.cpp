// Frozen experiment engine. The learner receives d, r, counted oracle answers,
// and selected-coordinate observations only. Means and evaluator state are private.
// Build: g++ -O3 -std=c++17 -Wall -Wextra code/simulator.cpp -o code/simulator
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
using Mask=uint64_t;
constexpr int DMAX=32;
using Counts=std::array<int64_t,DMAX>;
using Values=std::array<double,DMAX>;
inline Mask bit(int i){return Mask(1)<<i;}
inline int pop(Mask m){return __builtin_popcountll(m);}
inline uint64_t splitmix_next(uint64_t &state){
    uint64_t z=(state+=UINT64_C(0x9e3779b97f4a7c15));
    z=(z^(z>>30))*UINT64_C(0xbf58476d1ce4e5b9);
    z=(z^(z>>27))*UINT64_C(0x94d049bb133111eb);
    return z^(z>>31);
}
inline double divergence(double p,double u){
    if(p==0) return -std::log1p(-u);
    if(p==1) return -std::log(u);
    if(u>=1) return std::numeric_limits<double>::infinity();
    return p*std::log(p/u)+(1-p)*std::log((1-p)/(1-u));
}
// Mode 48/60 is plain bisection; mode 0 is safeguarded Newton with a
// bisection fallback. It solves the same scalar KL inequality, not a new policy.
inline double kl_index(int64_t s,int64_t n,double f,int mode,double previous){
    if(n==0 || s==n) return 1.;
    double p=double(s)/n, target=f/n;
    if(mode==0 && n>=128 && p>0 && target<.2){
        // Deterministic starting value: equal sufficient statistics must produce
        // exactly equal numerical indices, independent of past cached roots.
        (void)previous;
        double lo=p,hi=1., u=std::min(1.-1e-12,p+std::sqrt(2*p*(1-p)*target));
        for(int k=0;k<24;++k){
            double value=divergence(p,u)-target;
            if(std::abs(value)<=1e-15+2e-13*target) return u;
            if(value>0) hi=u; else lo=u;
            double deriv=(u-p)/(u*(1-u));
            double next=u-value/deriv;
            if(!(next>lo && next<hi) || !std::isfinite(next)) next=(lo+hi)*.5;
            if(std::abs(next-u)<2e-15) return next;
            u=next;
        }
        for(int k=0;k<48;++k){double mid=(lo+hi)*.5;
            if(divergence(p,mid)<=target) lo=mid;else hi=mid;}
        return hi;
    }
    double lo=p,hi=1.;
    int iterations=mode ? mode : 48;
    for(int k=0;k<iterations;++k){double mid=(lo+hi)*.5;
        if(divergence(p,mid)<=target)lo=mid;else hi=mid;}
    return hi;
}
struct Specification {
    int d,r,type,nvertices; Values mu{};
    std::array<int,DMAX> groups{},u{},v{};
    std::array<uint64_t,DMAX> seeds{};
    std::vector<int64_t> checkpoints;
    Specification(const std::string &path){
        std::ifstream in(path); if(!in) throw std::runtime_error("Missing specification");
        in>>d>>r>>type>>nvertices;
        if(d<2||d>DMAX||r<1||r>=d)throw std::runtime_error("Invalid dimensions");
        for(int i=0;i<d;++i)in>>mu[i];
        for(int i=0;i<d;++i)in>>groups[i];
        for(int i=0;i<d;++i)in>>u[i]>>v[i];
        for(int i=0;i<d;++i)in>>seeds[i];
        int nc; in>>nc; checkpoints.resize(nc);for(auto &t:checkpoints)in>>t;
        if(!in)throw std::runtime_error("Truncated specification");
    }
    bool independent(Mask m)const{
        if(pop(m)>r)return false;
        if(type==0)return true;
        if(type==1){Mask seen=0;
            while(m){int i=__builtin_ctzll(m);m&=m-1;if(seen&bit(groups[i]))return false;seen|=bit(groups[i]);}
            return true;
        }
        // Additional evaluator-only oracle families; policy access is unchanged.
        if(type==3){
            std::array<uint32_t,DMAX> piv{};
            while(m){int i=__builtin_ctzll(m);m&=m-1;uint32_t x=uint32_t(u[i]);
                while(x){int k=31-__builtin_clz(x);if(piv[k])x^=piv[k];else{piv[k]=x;break;}}
                if(!x)return false;
            }return true;
        }
        if(type==4){
            std::array<int,DMAX> counts{};
            while(m){int i=__builtin_ctzll(m);m&=m-1;if(++counts[groups[i]]>2)return false;}return true;
        }
        if(type==5){
            std::array<Mask,DMAX> local{};
            while(m){int i=__builtin_ctzll(m);m&=m-1;local[groups[i]]|=bit(u[i]);}
            const Mask forbidden[]={15,51,195,60,204};
            for(Mask x:local){if(pop(x)>4)return false;if(pop(x)==4)for(Mask bad:forbidden)if(x==bad)return false;}return true;
        }
        std::array<int,DMAX+1> par{};std::iota(par.begin(),par.end(),0);
        auto find=[&](int a){while(par[a]!=a)a=par[a];return a;};
        while(m){int i=__builtin_ctzll(m);m&=m-1;int a=find(u[i]),b=find(v[i]);if(a==b)return false;par[a]=b;}
        return true;
    }
    double reward(Mask m)const {double x=0;while(m){int i=__builtin_ctzll(m);m&=m-1;x+=mu[i];}return x;}
};
struct Environment {
private:
    Specification spec;
    std::array<uint64_t,DMAX> streams{};
    std::vector<unsigned char> truth;
    std::vector<double> losses;
    Counts observations{},successes{};
    int64_t query_count_=0,last_query_=0,round_=0;
    long double regret_=0;
    double optimum_=0;
    Mask optimum_mask_=0;
    uint64_t trace_hash_=UINT64_C(1469598103934665603);
    std::ofstream trace;
public:
    std::function<void(Mask,bool,int64_t)> query_log;
    Environment(const Specification &s,const std::string &trace_path):spec(s),streams(s.seeds){
        std::vector<int> order(s.d);std::iota(order.begin(),order.end(),0);
        std::sort(order.begin(),order.end(),[&](int a,int b){return s.mu[a]>s.mu[b];});
        for(int i:order){if(s.independent(optimum_mask_|bit(i)))optimum_mask_|=bit(i);if(pop(optimum_mask_)==s.r)break;}
        optimum_=s.reward(optimum_mask_);
        if(s.d<=12){truth.resize(1<<s.d);losses.resize(1<<s.d);
            for(size_t m=0;m<truth.size();++m){truth[m]=s.independent(m);losses[m]=optimum_-s.reward(m);}}
        if(trace_path!="-"){trace.open(trace_path,std::ios::binary);if(!trace)throw std::runtime_error("Trace open failed");}
    }
    bool ask(Mask mask){++query_count_;last_query_=round_;bool yes=truth.empty()?spec.independent(mask):bool(truth[mask]);
        if(query_log)query_log(mask,yes,round_);return yes;}
    Mask play(Mask mask){
        bool feasible=truth.empty()?spec.independent(mask):bool(truth[mask]);
        if(pop(mask)!=spec.r || !feasible)throw std::runtime_error("INFEASIBLE ACTION");
        regret_+=losses.empty()?optimum_-spec.reward(mask):losses[mask];
        ++round_;Mask rewards=0,m=mask;
        while(m){int i=__builtin_ctzll(m);m&=m-1;double x=(splitmix_next(streams[i])>>11)*0x1.0p-53;
            bool z=x<spec.mu[i];++observations[i];successes[i]+=z;if(z)rewards|=bit(i);}
        // Reconstructible full-trajectory hash; optional actions retained for crosschecks.
        trace_hash_^=mask;trace_hash_*=UINT64_C(1099511628211);
        trace_hash_^=rewards;trace_hash_*=UINT64_C(1099511628211);
        if(trace){uint32_t a=uint32_t(mask),z=uint32_t(rewards);trace.write(reinterpret_cast<const char*>(&a),4);trace.write(reinterpret_cast<const char*>(&z),4);}
        return rewards;
    }
    int64_t queries()const{return query_count_;} int64_t round()const{return round_;}
    int64_t last_query()const{return last_query_;} double regret()const{return double(regret_);}
    Mask optimum_mask()const{return optimum_mask_;}
    bool cert_correct(const std::vector<std::pair<int,int>>&edges)const{for(auto [a,b]:edges)if(spec.mu[a]>spec.mu[b]+1e-14)return false;return true;}
    bool order_correct(const std::vector<int>&sigma)const{for(size_t k=1;k<sigma.size();++k)if(spec.mu[sigma[k-1]]<spec.mu[sigma[k]]-1e-14)return false;return true;}
    void check_counts(const Counts &N,const Counts &S)const{for(int i=0;i<spec.d;++i)if(N[i]!=observations[i]||S[i]!=successes[i])throw std::runtime_error("Global count mismatch");}
    uint64_t hash()const{return trace_hash_;}
};
struct Learner {
    int d,r,mode;bool full;
    std::function<bool(Mask)> oracle;
    Counts N{},S{},n{},s{},ordering_s{};
    Values U{};
    std::vector<int> sigma,basis,outside,partner;
    std::vector<std::pair<int,int>> edges;
    std::vector<Mask> cover;
    Mask basis_mask=0;
    int64_t age=0,ell=0,cycles=0,builds=0,started=0,completed=0;
    int64_t last_rebuild=0,ordering_start=-1,first_completion=-1;
    int cover_pos=0;
    enum Phase{COVER,LEARNING,ORDERING};Phase phase=COVER;
    std::function<void(const std::string&,int64_t)> event;
    Learner(int d_,int r_,int mode_,bool full_,std::function<bool(Mask)> ask):d(d_),r(r_),mode(mode_),full(full_),oracle(ask),sigma(d_),partner(d_,-1){
        std::iota(sigma.begin(),sigma.end(),0);U.fill(1.);
        if(full)build(0);
    }
    Mask greedy(const std::vector<int>&order,std::vector<int>*selected=nullptr){Mask mask=0;
        if(selected)selected->clear();
        for(int i:order){if(oracle(mask|bit(i))){mask|=bit(i);if(selected)selected->push_back(i);if(pop(mask)==r)break;}}
        if(pop(mask)!=r)throw std::runtime_error("Greedy did not reach rank");return mask;
    }
    virtual void build(int64_t time){
        basis_mask=greedy(sigma,&basis);outside.clear();edges.clear();cover.clear();std::fill(partner.begin(),partner.end(),-1);
        std::vector<Mask> prefix(r+1,0);for(int k=0;k<r;++k)prefix[k+1]=prefix[k]|bit(basis[k]);
        for(int k=1;k<r;++k)edges.emplace_back(basis[k],basis[k-1]);
        cover.push_back(basis_mask);
        for(int i=0;i<d;++i)if(!(basis_mask&bit(i))){outside.push_back(i);
            int lo=1,hi=r;while(lo<hi){int mid=(lo+hi)/2;if(oracle(prefix[mid]|bit(i)))lo=mid+1;else hi=mid;}
            partner[i]=basis[lo-1];edges.emplace_back(i,partner[i]);cover.push_back((basis_mask^bit(partner[i]))|bit(i));}
        ++builds;last_rebuild=time;n.fill(0);s.fill(0);age=ell=0;cover_pos=0;phase=COVER;
        if(event)event("build",time);
    }
    Mask decide(int64_t t){
        if(!full){double f=std::log(double(t)+1)+6*std::log(1+std::log(double(t)+1));
            for(int i=0;i<d;++i)U[i]=kl_index(S[i],N[i],f,mode,U[i]);
            std::vector<int> order(d);std::iota(order.begin(),order.end(),0);
            std::sort(order.begin(),order.end(),[&](int a,int b){return U[a]==U[b]?a<b:U[a]>U[b];});
            basis_mask=greedy(order,&basis);sigma=order;return basis_mask;
        }
        if(phase!=LEARNING)return cover[cover_pos];
        if(ell%2==0)return basis_mask;
        double f=std::log(double(t)+1)+6*std::log(1+std::log(double(t)+1));
        for(int i=0;i<d;++i)U[i]=kl_index(S[i],N[i],f,mode,U[i]);
        int winner=-1;double gain=0;
        for(int i:outside){double g=U[i]-U[partner[i]];if(g>gain){gain=g;winner=i;}}
        return winner<0?basis_mask:(basis_mask^bit(partner[winner]))|bit(winner);
    }
    void test(int64_t t){
        double c=std::log(32.*d)+6*std::log(double(age));
        Values radii{},means{};
        for(int i=0;i<d;++i){radii[i]=std::sqrt(c/(2*n[i]));means[i]=double(s[i])/n[i];}
        for(auto [a,b]:edges)if(means[a]-means[b]>2*(radii[a]+radii[b])){
            phase=ORDERING;cover_pos=0;cycles=0;ordering_s.fill(0);++started;ordering_start=t;
            if(event)event("ordering_start",t);return;
        }
    }
    void observe(Mask action,Mask reward,int64_t t){
        for(Mask m=action;m;m&=m-1){int i=__builtin_ctzll(m);++N[i];S[i]+=bool(reward&bit(i));}
        if(!full)return;
        if(phase==ORDERING){
            if(cover_pos==0){for(int i:basis)ordering_s[i]+=bool(reward&bit(i));}
            else{int i=outside[cover_pos-1];ordering_s[i]+=bool(reward&bit(i));}
            ++cover_pos;
            if(cover_pos==int(cover.size())){
                cover_pos=0;++cycles;
                std::vector<int> order(d);std::iota(order.begin(),order.end(),0);
                std::sort(order.begin(),order.end(),[&](int a,int b){return ordering_s[a]==ordering_s[b]?a<b:ordering_s[a]>ordering_s[b];});
                // All intervals have the same radius. Adjacent sorted centers
                // suffice to check pairwise disjointness, at EVERY completed cycle.
                double twice_b=2*std::sqrt((std::log(32.*d)+2*std::log(double(cycles)))/(2*cycles));
                bool disjoint=true;for(int k=1;k<d;++k)if(double(ordering_s[order[k-1]]-ordering_s[order[k]])/cycles<=twice_b){disjoint=false;break;}
                if(disjoint){sigma=order;++completed;if(first_completion<0)first_completion=t;
                    if(event)event("ordering_complete",t);build(t);}
            }
            return;
        }
        for(Mask m=action;m;m&=m-1){int i=__builtin_ctzll(m);++n[i];s[i]+=bool(reward&bit(i));}
        ++age;
        if(phase==COVER){++cover_pos;if(cover_pos==int(cover.size())){phase=LEARNING;cover_pos=0;test(t);}}
        else{++ell;test(t);}
    }
};
template<class T>void json_array(std::ostream&out,const T &a,int n){out<<'[';for(int i=0;i<n;++i){if(i)out<<',';out<<a[i];}out<<']';}
void snapshot(std::ostream&out,const Learner&l,const Environment&e){
    out<<std::setprecision(17)<<"{\"t\":"<<e.round()<<",\"regret\":"<<e.regret()<<",\"queries\":"<<e.queries()
    <<",\"builds\":"<<l.builds<<",\"ordering_started\":"<<l.started<<",\"ordering_completed\":"<<l.completed
    <<",\"phase\":\""<<(l.phase==Learner::ORDERING?"ordering":"learning")<<"\",\"cover_pending\":"<<(l.phase==Learner::COVER)
    <<",\"basis_mask\":"<<l.basis_mask<<",\"basis\":";json_array(out,l.basis,l.basis.size());
    out<<",\"partner\":";json_array(out,l.partner,l.d);out<<",\"sigma\":";json_array(out,l.sigma,l.d);
    out<<",\"N\":";json_array(out,l.N,l.d);out<<",\"S\":";json_array(out,l.S,l.d);
    out<<",\"n\":";json_array(out,l.n,l.d);out<<",\"s\":";json_array(out,l.s,l.d);
    out<<",\"ordering_s\":";json_array(out,l.ordering_s,l.d);
    out<<",\"age\":"<<l.age<<",\"ell\":"<<l.ell<<",\"cover_pos\":"<<l.cover_pos<<",\"ordering_cycles\":"<<l.cycles
    <<",\"ordering_start\":"<<l.ordering_start<<",\"first_completion\":"<<l.first_completion
    <<",\"last_query\":"<<e.last_query()<<",\"last_rebuild\":"<<l.last_rebuild
    <<",\"certificate_correct\":"<<(l.full?int(e.cert_correct(l.edges)):-1)
    <<",\"basis_optimal\":"<<(l.basis_mask==e.optimum_mask())<<",\"order_correct\":"<<e.order_correct(l.sigma)
    <<",\"all_actions_feasible\":true,\"action_reward_hash\":\""<<e.hash()<<"\"}\n";
}
int main(int argc,char**argv){try{
    if(argc<6){std::cerr<<"usage: simulator spec output_prefix full|greedy horizon rootmode [trace_path]\n";return 2;}
    Specification spec(argv[1]);std::string prefix=argv[2],policy=argv[3];int64_t T=std::stoll(argv[4]);int mode=std::stoi(argv[5]);
    Environment env(spec,argc>6?argv[6]:"-");std::ofstream records(prefix+".jsonl"),events(prefix+".events.jsonl");
    if(!records||!events)throw std::runtime_error("Output open failed");
    // Log every Full-Order oracle invocation; no structural-answer cache.
    if(policy=="full")env.query_log=[&](Mask m,bool yes,int64_t t){events<<"{\"event\":\"oracle\",\"t\":"<<t<<",\"mask\":"<<m<<",\"answer\":"<<yes<<"}\n";};
    Learner learner(spec.d,spec.r,mode,policy=="full",[&](Mask m){return env.ask(m);});
    const int c=spec.d+(spec.d-spec.r)*int(std::ceil(std::log2(spec.r)));
    int64_t previous_query_count=env.queries();if(policy=="full"&&previous_query_count>c)throw std::runtime_error("Initial build cost exceeded");
    learner.event=[&](const std::string&event,int64_t t){
        if(event=="build"){auto cost=env.queries()-previous_query_count;if(cost>c)throw std::runtime_error("Build cost exceeded");previous_query_count=env.queries();}
        events<<"{\"event\":\""<<event<<"\",\"t\":"<<t<<",\"queries\":"<<env.queries()<<",\"builds\":"<<learner.builds<<",\"cycles\":"<<learner.cycles<<",\"ordering_start\":"<<learner.ordering_start<<",\"basis_mask\":"<<learner.basis_mask<<"}\n";
    };
    if(policy=="full")learner.event("initial_build",0);
    size_t cp=0;
    for(int64_t t=1;t<=T;++t){Mask a=learner.decide(t),z=env.play(a);learner.observe(a,z,t);
        if(cp<spec.checkpoints.size() && t==spec.checkpoints[cp]){env.check_counts(learner.N,learner.S);snapshot(records,learner,env);++cp;}
    }
    if(spec.checkpoints.empty() || !std::binary_search(spec.checkpoints.begin(),spec.checkpoints.end(),T))snapshot(records,learner,env);
    env.check_counts(learner.N,learner.S);
    std::cout<<policy<<" T="<<T<<" R="<<env.regret()<<" Q="<<env.queries()<<" completed="<<learner.completed<<" last="<<learner.last_rebuild<<" hash="<<env.hash()<<"\n";
    return 0;
}catch(const std::exception&e){std::cerr<<"ERROR "<<e.what()<<'\n';return 1;}}
