// Certified partition reduction. All decisions use only counted oracle answers
// and selected observations. Ground-truth checks appear only in main().
#include "structure_support.hpp"
struct ProductLearner : StructureLearner {
    int product_mode=0;
    bool packing=false, reuse_flag=false;
    std::vector<std::vector<int>> flag_groups;
    std::vector<int> group_of;
    std::vector<int64_t> representative_observations;
    int64_t reused_builds=0, packed_target_length=0;
    ProductLearner(int d_,int r_,int mode_,const std::string&p,int64_t h,int k,
                   std::function<bool(Mask)> ask,uint64_t seed,int mix,int recog,
                   int product_,bool packing_,bool reuse_)
       :StructureLearner(d_,r_,mode_,p,h,k,ask,seed,0,mix,recog),
        product_mode(product_),packing(packing_),reuse_flag(reuse_) {
        if(builds>0)form_groups();
    }
    void form_groups(){
        flag_groups.clear();group_of.assign(d,-1);
        for(int j:basis){
            const int k=int(flag_groups.size());flag_groups.push_back({j});group_of[j]=k;
            for(int i:outside)if(partner[i]==j){flag_groups.back().push_back(i);group_of[i]=k;}
        }
        for(int i=0;i<d;++i)if(group_of[i]<0)throw std::runtime_error("Incomplete partition");
        representative_observations.assign(r,0);
        if(!packing)return;
        size_t h=1;for(const auto&g:flag_groups)h=std::max(h,g.size());
        cover.clear();
        for(size_t p=0;p<h;++p){Mask a=0;for(const auto&g:flag_groups)a|=bit(p<g.size()?g[p]:g[0]);cover.push_back(a);}
        if(cover[0]!=basis_mask)throw std::runtime_error("Packed cover must start with B");
    }
    bool reuse(int64_t t){
        if(!reuse_flag||flag_groups.size()!=size_t(r))return false;
        std::vector<int>first(r,-1);int next=0;
        for(int i:sigma){int k=group_of[i];if(first[k]<0){if(k!=next)return false;first[k]=i;++next;}}
        if(next!=r)throw std::runtime_error("Missing first occurrence");
        basis=first;basis_mask=0;outside.clear();edges.clear();cover.clear();partner.assign(d,-1);
        for(int j:basis)basis_mask|=bit(j);
        for(int k=1;k<r;++k)edges.emplace_back(basis[k],basis[k-1]);
        cover.push_back(basis_mask);
        for(int i=0;i<d;++i)if(!(basis_mask&bit(i))){outside.push_back(i);partner[i]=basis[group_of[i]];edges.emplace_back(i,partner[i]);cover.push_back((basis_mask^bit(partner[i]))|bit(i));}
        ++builds;++reused_builds;last_rebuild=t;n.fill(0);s.fill(0);age=ell=0;cover_pos=0;phase=COVER;
        if(event)event("reused_build",t);
        return true;
    }
    void build(int64_t t) override {
        if(!reuse(t))StructureLearner::build(t);
        form_groups();
    }
    Mask optimistic(int64_t t,bool forced=true) override {
        if(product_mode==0)return StructureLearner::optimistic(t,forced);
        if(product_mode==1&&forced&&ell%2==0)return basis_mask;
        double f=std::log(double(t)+1)+exploration_c*std::log(1+std::log(double(t)+1));
        for(int i=0;i<d;++i)U[i]=kl_index(S[i],N[i],f,mode,U[i]);
        Mask a=0;
        for(int k=0;k<r;++k){const auto&g=flag_groups[k];int best=g[0];
            bool quota=(product_mode==2&&forced&&representative_observations[k]<(ell+2)/2);
            if(!quota)for(int i:g)if(U[i]>U[best]||(U[i]==U[best]&&i<best))best=i;
            a|=bit(best);
        }
        return a;
    }
    Mask decide_p(int64_t t){
        if(recognized)return StructureLearner::decide_s(t);
        if(packing&&stage==TARGET){
            Mask a=0;packed_target_length=0;
            for(const auto&g:flag_groups){int chosen=g[0];int64_t sum=0;
                for(size_t j=1;j<g.size();++j){int i=g[j];if(phase_rounds>=sum&&phase_rounds<sum+required[i])chosen=i;sum+=required[i];}
                packed_target_length=std::max(packed_target_length,sum+required[g[0]]);a|=bit(chosen);
            }
            if(phase_rounds>=packed_target_length)throw std::runtime_error("Packed target exhausted");
            return a;
        }
        return StructureLearner::decide_s(t);
    }
    void observe_p(Mask a,Mask z,int64_t t){
        if(recognized){StructureLearner::observe_s(a,z,t);return;}
        if((stage==LEARN)||(stage==PREFIX&&bootstrap&&cover_pos>=int(cover.size())))
            for(int k=0;k<r;++k)representative_observations[k]+=bool(a&bit(flag_groups[k][0]));
        if(!packing||(stage!=TARGET&&stage!=UNIFORM&&stage!=FALLBACK)){
            StructureLearner::observe_s(a,z,t);return;
        }
        for(Mask m=a;m;m&=m-1){int i=__builtin_ctzll(m);long double successes=(z&bit(i))?S[i]:N[i]-S[i];logmix[i]+=std::log((successes+.5L)/(N[i]+1.L));++N[i];S[i]+=bool(z&bit(i));}
        ++phase_rounds;
        if(stage==TARGET){
            for(Mask m=a;m;m&=m-1){int i=__builtin_ctzll(m);if(batch_N[i]<required[i]){++batch_N[i];batch_S[i]+=bool(z&bit(i));}}
            if(phase_rounds==packed_target_length){for(int i=0;i<d;++i)if(batch_N[i]!=required[i])throw std::runtime_error("Packed target count mismatch");finish_repair(t);}return;
        }
        // In a uniform packed cycle, designate representatives at its first
        // action and every outside element at its unique occurrence.
        for(Mask m=a;m;m&=m-1){int i=__builtin_ctzll(m);if(!(basis_mask&bit(i))||cover_pos==0){++batch_N[i];batch_S[i]+=bool(z&bit(i));}}
        ++cover_pos;if(cover_pos==int(cover.size())){cover_pos=0;++cycles;if(cycles==cap){for(int i=0;i<d;++i)if(batch_N[i]!=cap)throw std::runtime_error("Packed uniform count mismatch");finish_repair(t);}}
    }
};
int main(int argc,char**argv){try{
    if(argc<17){std::cerr<<"usage: product_engine spec output policy T mode h0 K seed audit c credits mix recognize product pack reuse [trace]\n";return 2;}
    Specification spec(argv[1]);std::string path=argv[2],p=argv[3];int64_t T=std::stoll(argv[4]);int mode=std::stoi(argv[5]);int64_t h0=std::stoll(argv[6]);int K=std::stoi(argv[7]);uint64_t seed=std::stoull(argv[8]);bool audit_on=std::stoi(argv[9]);
    Environment env(spec,argc>17?argv[17]:"-");OracleAudit audit(spec.r);
    ProductLearner l(spec.d,spec.r,mode,p,h0,K,[&](Mask m){bool ans=env.ask(m);if(audit_on)audit.record(m,ans);return ans;},seed,std::stoi(argv[12]),std::stoi(argv[13]),std::stoi(argv[14]),std::stoi(argv[15]),std::stoi(argv[16]));
    l.exploration_c=std::stod(argv[10]);l.credits=std::stoi(argv[11]);
    int64_t checked=-1,checked_certificates=0,multi_actions=0,outside_observations=0;
    auto validate=[&](){
        if(checked==l.builds)return;checked=l.builds;if(l.builds==0)return;
        Mask b=0;std::vector<int>B;
        for(int i:l.sigma){if(spec.independent(b|bit(i))){b|=bit(i);B.push_back(i);if(pop(b)==spec.r)break;}}
        if(b!=l.basis_mask||B!=l.basis)throw std::runtime_error("Cached build differs from exact greedy");
        for(int i:l.outside){int j=-1;for(int h:l.basis)if(spec.independent((b^bit(h))|bit(i)))j=h;if(j!=l.partner[i])throw std::runtime_error("Wrong canonical partner");}
        for(Mask a:l.cover)if(pop(a)!=spec.r||!spec.independent(a))throw std::runtime_error("Invalid cover");
        ++checked_certificates;
    };
    validate();std::vector<std::pair<int64_t,double>>checkpoints;
    std::array<int64_t,8>phase_rounds{};std::array<long double,8>phase_regret{};
    for(int64_t t=1;t<=T;++t){Mask a=l.decide_p(t);validate();int stage=l.stage;double before=env.regret();int outs=pop(a&~l.basis_mask);multi_actions+=(outs>=2);outside_observations+=outs;
        Mask z=env.play(a);l.observe_p(a,z,t);validate();++phase_rounds[stage];phase_regret[stage]+=env.regret()-before;
        if(std::binary_search(spec.checkpoints.begin(),spec.checkpoints.end(),t))checkpoints.push_back({t,env.regret()});
    }
    env.check_counts(l.N,l.S);
    std::ofstream out(path);if(!out)throw std::runtime_error("Cannot open output");
    out<<std::setprecision(17)<<"{\"policy\":\""<<p<<"\",\"T\":"<<T<<",\"regret\":"<<env.regret()<<",\"queries\":"<<env.queries()<<",\"dominance16_queries\":"<<audit.sixteen.calls<<",\"builds\":"<<l.builds<<",\"reused_builds\":"<<l.reused_builds<<",\"checked_certificates\":"<<checked_certificates<<",\"repairs_started\":"<<l.repairs_started<<",\"repairs_completed\":"<<l.repairs_completed<<",\"active_repair\":"<<(!l.recognized&&(l.stage==RevisionLearner::UNIFORM||l.stage==RevisionLearner::TARGET||l.stage==RevisionLearner::FALLBACK))<<",\"certificate_correct\":"<<l.cert_correct_eval(spec.mu)<<",\"basis_optimal\":"<<(std::abs(spec.reward(l.basis_mask)-spec.reward(env.optimum_mask()))<1e-12)<<",\"last_query\":"<<env.last_query()<<",\"recognized\":"<<l.recognized<<",\"direct_rebuilds\":"<<l.direct_rebuilds<<",\"mixture_rebuilds\":"<<l.mixture_rebuilds<<",\"credits_remaining\":"<<l.credits<<",\"multi_actions\":"<<multi_actions<<",\"outside_observations\":"<<outside_observations<<",\"N\":";
    json_array(out,l.N,spec.d);out<<",\"S\":";json_array(out,l.S,spec.d);out<<",\"phase_rounds\":";json_array(out,phase_rounds,8);out<<",\"phase_regret\":";json_array(out,phase_regret,8);out<<",\"group_sizes\":[";
    for(size_t k=0;k<l.flag_groups.size();++k){if(k)out<<',';out<<l.flag_groups[k].size();}out<<"],\"checkpoints\":[";
    for(size_t k=0;k<checkpoints.size();++k){if(k)out<<',';out<<'['<<checkpoints[k].first<<','<<checkpoints[k].second<<']';}out<<"],\"hash\":\""<<env.hash()<<"\"}\n";
    std::cout<<"R="<<env.regret()<<" Q="<<env.queries()<<" cache="<<audit.sixteen.calls<<" reuse="<<l.reused_builds<<" multi="<<multi_actions<<"\n";
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
