// Three fixed-time empirical-order refreshes; all other decisions use the
// archived parallel policy. The simulation truth is confined to main/audit.
#include "product_support.hpp"

struct RefreshLearner : ProductLearner {
    using ProductLearner::ProductLearner;
    bool refresh_enabled=false;
    int refresh_count=0, interrupted_repairs=0;
    const std::array<int64_t,3> refresh_times{{8192,32768,131072}};
    Mask decide_refresh(int64_t t){
        if(refresh_enabled && !recognized && refresh_count<3 &&
           t-1==refresh_times[refresh_count]){
            if(stage==UNIFORM||stage==TARGET||stage==FALLBACK)++interrupted_repairs;
            means_order(); blocks={sigma}; cert_build(t-1); ++refresh_count;
            // A discarded batch never enters a later certificate test. Its
            // observations remain in N,S; the new build has fresh local counts.
            batch_N.fill(0); batch_S.fill(0); phase_rounds=0;
        }
        return decide_p(t);
    }
};

int main(int argc,char**argv){try{
    if(argc!=6){std::cerr<<"usage: refresh_engine spec output {parallel|refresh|greedy|flag} T mode\n";return 2;}
    Specification spec(argv[1]); std::string label=argv[3];
    if(label!="parallel"&&label!="refresh"&&label!="greedy"&&label!="flag")
        throw std::runtime_error("Unknown policy");
    const int64_t T=std::stoll(argv[4]); const int mode=std::stoi(argv[5]);
    const bool baseline=(label=="greedy"||label=="flag"), flag=(label=="flag");
    Environment env(spec,"-"); OracleAudit audit(spec.r);
    RefreshLearner l(spec.d,spec.r,mode,baseline?"greedy":"boot_target",
        baseline?0:2048,baseline?0:8,
        [&](Mask m){bool a=env.ask(m);audit.record(m,a);return a;},1234,
        baseline?0:1,baseline?0:1,baseline?0:1,false,false);
    l.exploration_c=6.; l.credits=baseline?0:spec.d; l.refresh_enabled=(label=="refresh");
    bool exact_partition=false,recognition_attempted=false;
    int64_t cache_hits=0,checked=-1,checked_certificates=0,multi_actions=0;
    std::array<int64_t,8>phase_rounds{}; std::array<long double,8>phase_regret{};
    // Independent evaluator: neither these means nor these answers enter l.
    auto validate=[&](){
        if(baseline||checked==l.builds)return;
        checked=l.builds; if(!l.builds)return;
        Mask b=0;std::vector<int>B;
        for(int i:l.sigma){if(spec.independent(b|bit(i))){b|=bit(i);B.push_back(i);if(pop(b)==spec.r)break;}}
        if(b!=l.basis_mask||B!=l.basis)throw std::runtime_error("Incorrect greedy build");
        for(int i:l.outside){int j=-1;for(int h:l.basis)if(spec.independent((b^bit(h))|bit(i)))j=h;
            if(j!=l.partner[i])throw std::runtime_error("Incorrect canonical partner");}
        for(Mask a:l.cover)if(pop(a)!=spec.r||!spec.independent(a))throw std::runtime_error("Invalid cover");
        ++checked_certificates;
    };
    auto flag_action=[&](int64_t t){
        const double f=std::log(double(t)+1)+6*std::log(1+std::log(double(t)+1));
        for(int i=0;i<spec.d;++i)l.U[i]=kl_index(l.S[i],l.N[i],f,mode,l.U[i]);
        std::vector<int>order(spec.d);std::iota(order.begin(),order.end(),0);
        std::sort(order.begin(),order.end(),[&](int a,int b){return l.U[a]==l.U[b]?a<b:l.U[a]>l.U[b];});
        Mask action=0,seen=0;bool valid=!l.flag_groups.empty();
        if(valid)for(int i:order){int k=l.group_of[i];
            if(!(seen&bit(k))){seen|=bit(k);action|=bit(i);}
            else if(!exact_partition&&(seen&((bit(k+1))-1))!=((bit(k+1))-1)){valid=false;break;}
            if(pop(action)==spec.r)break;
        }
        if(valid)++cache_hits;else{l.sigma=order;l.build(t-1);action=l.basis_mask;}
        if(!recognition_attempted){recognition_attempted=true;exact_partition=true;
            for(int i:l.outside){bool p=spec.r==1||!l.oracle(bit(i)|bit(l.partner[i]));exact_partition=exact_partition&&p;}}
        return action;
    };
    validate();
    std::ofstream out(argv[2]);if(!out)throw std::runtime_error("Cannot open output");
    out<<std::setprecision(17)<<"{\"label\":\""<<label<<"\",\"T\":"<<T<<",\"snapshots\":[";
    bool first=true;
    auto snapshot=[&](int64_t t){
        if(!first)out<<',';first=false;
        bool active=!l.recognized&&(l.stage==RevisionLearner::UNIFORM||l.stage==RevisionLearner::TARGET||l.stage==RevisionLearner::FALLBACK);
        bool optimal=std::abs(spec.reward(l.basis_mask)-spec.reward(env.optimum_mask()))<1e-12;
        bool certificate=true;double violation=0,threshold_error=0;
        if(!baseline&&!l.recognized){
            for(auto [a,b]:l.edges){violation=std::max(violation,spec.mu[a]-spec.mu[b]);if(spec.mu[a]>spec.mu[b])certificate=false;}
            for(int i:l.outside){double mn=1;for(int j:l.basis)if(spec.independent((l.basis_mask^bit(j))|bit(i)))mn=std::min(mn,spec.mu[j]);
                threshold_error=std::max(threshold_error,spec.mu[l.partner[i]]-mn);}
        }
        out<<"{\"t\":"<<t<<",\"regret\":"<<env.regret()<<",\"queries\":"<<env.queries()
           <<",\"dominance16_queries\":"<<audit.sixteen.calls<<",\"builds\":"<<l.builds
           <<",\"refreshes\":"<<l.refresh_count<<",\"interrupted_repairs\":"<<l.interrupted_repairs
           <<",\"repairs_started\":"<<l.repairs_started<<",\"repairs_completed\":"<<l.repairs_completed
           <<",\"active_repair\":"<<active<<",\"basis_optimal\":"<<optimal
           <<",\"mean_certificate_correct\":";
        if(baseline||l.recognized)out<<"null";else out<<certificate;
        out<<",\"certificate_max_violation\":"<<violation<<",\"partner_max_error\":"<<threshold_error
           <<",\"recognized\":"<<(flag?exact_partition:l.recognized)<<",\"direct_rebuilds\":"<<l.direct_rebuilds
           <<",\"last_query\":"<<env.last_query()<<",\"hash\":\""<<env.hash()<<"\",\"N\":";
        json_array(out,l.N,spec.d);out<<",\"S\":";json_array(out,l.S,spec.d);
        out<<",\"sigma\":";json_array(out,l.sigma,spec.d);
        out<<",\"partner\":";json_array(out,l.partner,spec.d);
        out<<",\"basis_mask\":"<<l.basis_mask<<",\"phase_rounds\":";json_array(out,phase_rounds,8);
        out<<",\"phase_regret\":";json_array(out,phase_regret,8);out<<'}';
    };
    for(int64_t t=1;t<=T;++t){
        Mask a=flag?flag_action(t):l.decide_refresh(t);validate();
        int stage=baseline?RevisionLearner::BASELINE:l.stage;double before=env.regret();
        multi_actions+=(pop(a&~l.basis_mask)>=2);
        Mask z=env.play(a);
        if(flag){for(Mask m=a;m;m&=m-1){int i=__builtin_ctzll(m);++l.N[i];l.S[i]+=bool(z&bit(i));}}
        else l.observe_p(a,z,t);
        validate();++phase_rounds[stage];phase_regret[stage]+=env.regret()-before;
        if(t==T||std::binary_search(spec.checkpoints.begin(),spec.checkpoints.end(),t))snapshot(t);
    }
    env.check_counts(l.N,l.S);
    out<<"],\"checked_certificates\":"<<checked_certificates<<",\"multi_actions\":"<<multi_actions
       <<",\"cache_hits\":"<<cache_hits<<",\"all_actions_feasible\":true}\n";
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
