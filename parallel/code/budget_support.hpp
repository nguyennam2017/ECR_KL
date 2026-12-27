// Research extension: bounded cut-based repair and inference-aware oracle audit.
// No true means or evaluator values enter the learner or the caches.
#include "revision_base.hpp"
#include <random>
#include <unordered_set>
#include <list>

struct DominanceCache {
    struct Entry { Mask set; bool independent; };
    int capacity, rank; int64_t calls=0, hits=0;
    std::list<Entry> entries;
    DominanceCache(int k,int r):capacity(k),rank(r){}
    void request(Mask set,bool answer) {
        bool inferred=false, value=false;
        auto match=entries.end();
        if(pop(set)<=1){inferred=true;value=true;} // known looplessness
        else if(pop(set)>rank){inferred=true;value=false;}
        else for(auto it=entries.begin();it!=entries.end();++it){
            if((it->independent && ((set & ~it->set)==0)) ||
               (!it->independent && ((it->set & ~set)==0))){
                inferred=true;value=it->independent;match=it;break;
            }
        }
        if(inferred){
            if(value!=answer)throw std::runtime_error("Unsound cache inference");
            ++hits;if(match!=entries.end())entries.splice(entries.begin(),entries,match);
            return;
        }
        ++calls;
        // A stronger answer subsumes weaker entries of the same polarity.
        for(auto it=entries.begin();it!=entries.end();){
            bool subsumed=(answer==it->independent) && (answer ?
                ((it->set & ~set)==0):((set & ~it->set)==0));
            if(subsumed)it=entries.erase(it);else ++it;
        }
        entries.push_front({set,answer});
        while(int(entries.size())>capacity)entries.pop_back();
    }
};
struct OracleAudit {
    std::unordered_set<Mask> distinct;
    DominanceCache four,sixteen;
    int64_t requests=0;
    OracleAudit(int r):four(4,r),sixteen(16,r){}
    void record(Mask m,bool answer){++requests;distinct.insert(m);four.request(m,answer);sixteen.request(m,answer);}
};

struct EnhancedLearner : RevisionLearner {
    bool cut_policy=false, seq_policy=false, own_repair=false, uniform_fallback=false;
    Counts seq_N{},seq_S{}; int64_t seq_cap=0,seq_total=0,seq_target=1; int seq_level=0;
    std::mt19937_64 rng;
    std::vector<std::vector<int>> parents;
    std::vector<int> parent,active,classified;
    std::vector<Mask> schedule;
    std::vector<int> designated; // -1 designates all active basis coordinates
    int parent_index=0,schedule_pos=0,attempt=0,max_attempts=0,level=0,max_level=0;
    int64_t batch_size=0,batch_progress=0;
    double lo_cut=0,hi_cut=0,pivot=0,radius=0,log_budget=0;
    int64_t cut_attempts=0,cut_acceptances=0,cut_fallbacks=0,cut_rounds=0;
    static std::string base_name(const std::string&p){
        if(p=="boot_cut"||p=="boot_seq")return "boot";
        if(p=="warm_cut"||p=="warm_seq")return "warm";
        if(p=="cut"||p=="seq")return "cold";
        return p;
    }
    EnhancedLearner(int d,int r,int mode,const std::string&p,int64_t h,int k,
                    std::function<bool(Mask)> ask,uint64_t seed)
      :RevisionLearner(d,r,mode,base_name(p),h,k,ask),cut_policy(p=="cut"||p=="boot_cut"||p=="warm_cut"),rng(seed){policy=p;seq_policy=(p=="seq"||p=="boot_seq"||p=="warm_seq");}
    void setup_schedule(const std::vector<int>&members,int64_t count){
        schedule.clear();designated.clear();batch_N.fill(0);batch_S.fill(0);
        bool has_basis=false;for(int i:members)if(basis_mask&bit(i))has_basis=true;
        if(has_basis){schedule.push_back(basis_mask);designated.push_back(-1);}
        for(int i:members)if(!(basis_mask&bit(i))){
            schedule.push_back((basis_mask^bit(partner[i]))|bit(i));designated.push_back(i);
        }
        batch_size=count;batch_progress=0;schedule_pos=0;
        if(schedule.empty())throw std::runtime_error("Empty repair sampling schedule");
    }
    void start_level(){
        radius=std::ldexp(g/4.,-level);
        auto count=int64_t(std::ceil(log_budget/(2*radius*radius)));
        setup_schedule(active,count);
    }
    void start_attempt(){
        ++attempt;++cut_attempts;
        int s=int(parent.size());
        int index=std::uniform_int_distribution<int>(0,16*s-1)(rng);
        pivot=lo_cut+(index+.5)*(hi_cut-lo_cut)/(16*s);
        classified.assign(d,0);classified[wa]=1;classified[wb]=-1;
        active.clear();for(int i:parent)if(i!=wa&&i!=wb)active.push_back(i);
        level=0;
        if(!active.empty())start_level();
    }
    void apply_partition(const std::vector<std::vector<int>>&children,int64_t t){
        std::vector<std::vector<int>> updated;
        for(int j=0;j<int(parents.size());++j){
            if(j==parent_index)for(const auto&c:children)updated.push_back(c);
            else updated.push_back(parents[j]);
        }
        blocks=updated;sigma.clear();for(const auto&c:blocks)for(int i:c)sigma.push_back(i);
        ++repairs_completed;own_repair=false;emit("repair_complete",t);cert_build(t);
    }
    void accept_cut(int64_t t){
        std::vector<int>high,low;
        for(int i:parent){if(classified[i]>0)high.push_back(i);else if(classified[i]<0)low.push_back(i);else throw std::runtime_error("Unclassified coordinate");}
        if(high.empty()||low.empty())throw std::runtime_error("Empty cut component");
        ++cut_acceptances;apply_partition({high,low},t);
    }
    void start_fallback(){
        uniform_fallback=true;++cut_fallbacks;++fallbacks;
        active=parent;int sz=int(parent.size());radius=g/(4*sz);
        double eta=1./(8*d);
        auto count=int64_t(std::ceil(std::log(4.*sz/eta)/(2*radius*radius)));
        setup_schedule(active,count);
    }
    std::vector<std::vector<int>> equal_radius_components(double rad){
        std::vector<int>order=parent;
        std::sort(order.begin(),order.end(),[&](int i,int j){return batch_x[i]==batch_x[j]?i<j:batch_x[i]<batch_x[j];});
        std::vector<std::vector<int>> children;double high=-1e300;
        for(int i:order){double lower=batch_x[i]-rad,upper=batch_x[i]+rad;
            if(children.empty()||lower>high){children.push_back({i});high=upper;}
            else{children.back().push_back(i);high=std::max(high,upper);}}
        std::reverse(children.begin(),children.end());
        for(auto&c:children){std::vector<int>stable;for(int i:parent)if(std::find(c.begin(),c.end(),i)!=c.end())stable.push_back(i);c=stable;}
        return children;
    }
    void finish_batch(int64_t t){
        if(seq_policy){
            for(int i:parent){seq_N[i]+=batch_N[i];seq_S[i]+=batch_S[i];batch_x[i]=double(seq_S[i])/seq_N[i];}
            seq_total=seq_target;
            double eta=1./(8*d);int sz=int(parent.size());
            double rad=(seq_total==seq_cap)?g/(4*sz):std::sqrt(std::log(8.*sz*(seq_level+1)*(seq_level+1)/eta)/(2*seq_total));
            auto children=equal_radius_components(rad);bool separated=true;
            for(const auto&c:children)if(std::find(c.begin(),c.end(),wa)!=c.end()&&std::find(c.begin(),c.end(),wb)!=c.end())separated=false;
            if(separated||seq_total==seq_cap){apply_partition(children,t);return;}
            ++seq_level;seq_target=std::min(seq_cap,2*seq_total);setup_schedule(parent,seq_target-seq_total);return;
        }
        if(uniform_fallback){
            std::vector<int>order=parent;
            for(int i:parent)batch_x[i]=double(batch_S[i])/batch_N[i];
            std::sort(order.begin(),order.end(),[&](int i,int j){return batch_x[i]==batch_x[j]?i<j:batch_x[i]<batch_x[j];});
            std::vector<std::vector<int>>children;double high=-1e300;
            for(int i:order){double lower=batch_x[i]-radius,upper=batch_x[i]+radius;
                if(children.empty()||lower>high){children.push_back({i});high=upper;}
                else{children.back().push_back(i);high=std::max(high,upper);}}
            std::reverse(children.begin(),children.end());
            for(auto&c:children){std::vector<int>stable;for(int i:parent)if(std::find(c.begin(),c.end(),i)!=c.end())stable.push_back(i);c=stable;}
            apply_partition(children,t);return;
        }
        std::vector<int>remaining_active;
        for(int i:active){
            if(batch_N[i]!=batch_size)throw std::runtime_error("Designated sample mismatch");
            double x=double(batch_S[i])/batch_N[i];
            if(x-radius>pivot)classified[i]=1;
            else if(x+radius<pivot)classified[i]=-1;
            else remaining_active.push_back(i);
        }
        active=remaining_active;
        if(active.empty()){accept_cut(t);return;}
        if(level<max_level){++level;start_level();return;}
        if(attempt<max_attempts){start_attempt();if(active.empty())accept_cut(t);return;}
        start_fallback();
    }
    void trigger(int64_t t) override {
        if(!cut_policy&&!seq_policy){RevisionLearner::trigger(t);return;}
        const double c=std::log(32.*d*d)+6*std::log(double(age));
        Values means{},radii{};
        for(int i=0;i<d;++i){if(n[i]<=0)throw std::runtime_error("Undefined mean");means[i]=double(s[i])/n[i];radii[i]=std::sqrt(c/(2*n[i]));}
        for(auto [a,b]:edges)if(means[a]-means[b]>2*(radii[a]+radii[b])){
            wa=a;wb=b;g=(means[a]-means[b])/2;repair_start=t;++repairs_started;phase_rounds=0;
            lo_cut=means[b]+radii[b];hi_cut=means[a]-radii[a];
            if(!(hi_cut-lo_cut>g))throw std::runtime_error("Witness interval too short");
            int pa=-1,pb=-1;parents=blocks;
            for(int j=0;j<int(parents.size());++j)for(int i:parents[j]){if(i==a)pa=j;if(i==b)pb=j;}
            if(pa!=pb){parents={sigma};parent_index=0;}else parent_index=pa;
            parent=parents[parent_index];int sz=int(parent.size());
            max_attempts=int(std::ceil(std::log2(sz+1)));max_level=int(std::ceil(std::log2(4*sz)));
            log_budget=std::log(4.*sz*max_attempts*(max_level+1)/(1./(8*d)));
            own_repair=true;uniform_fallback=false;attempt=0;stage=UNIFORM;
            emit("repair_start",t);
            if(seq_policy){
                double rad=g/(4*sz),eta=1./(8*d);
                seq_cap=int64_t(std::ceil(std::log(4.*sz/eta)/(2*rad*rad)));
                seq_total=0;seq_target=1;seq_level=0;seq_N.fill(0);seq_S.fill(0);active=parent;setup_schedule(parent,1);return;
            }
            start_attempt();
            if(active.empty())accept_cut(t);
            return;
        }
    }
    Mask decide_v(int64_t t){
        if(own_repair)return schedule[schedule_pos];
        return RevisionLearner::decide_v(t);
    }
    void observe_v(Mask a,Mask z,int64_t t){
        if(!own_repair){RevisionLearner::observe_v(a,z,t);return;}
        for(Mask m=a;m;m&=m-1){int i=__builtin_ctzll(m);++N[i];S[i]+=bool(z&bit(i));}
        int target=designated[schedule_pos];
        if(target<0){for(int i:active)if(basis_mask&bit(i)){++batch_N[i];batch_S[i]+=bool(z&bit(i));}}
        else{++batch_N[target];batch_S[target]+=bool(z&bit(target));}
        ++cut_rounds;++phase_rounds;++batch_progress;
        if(batch_progress==batch_size){batch_progress=0;++schedule_pos;
            if(schedule_pos==int(schedule.size()))finish_batch(t);}
    }
};

// Spend a deterministic number of rebuild credits instead of taking a repair batch.
// Priorities may be inaccurate: the bounded budget, not a confidence claim about
// the empirical order, controls this extra structural access.
struct BudgetLearner : EnhancedLearner {
    using EnhancedLearner::EnhancedLearner;
    int credits=0, direct_rebuilds=0;
    void trigger(int64_t t) override {
        if(credits<=0){EnhancedLearner::trigger(t);return;}
        const double c=std::log(32.*d*d)+6*std::log(double(age));
        Values means{},radii{};
        for(int i=0;i<d;++i){
            if(n[i]<=0)throw std::runtime_error("Undefined local mean");
            means[i]=double(s[i])/n[i];radii[i]=std::sqrt(c/(2*n[i]));
        }
        for(auto [a,b]:edges)if(means[a]-means[b]>2*(radii[a]+radii[b])){
            --credits;++direct_rebuilds;
            means_order();blocks={sigma};emit("direct_rebuild",t);cert_build(t);return;
        }
    }
};

