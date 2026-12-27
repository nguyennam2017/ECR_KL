// Finite-prefix and targeted variants; frozen V147 engine supplies only shared
// numerical/oracle primitives. No evaluator values are passed to the policy.
#define main frozen_simulator_main
#include "simulator.cpp"
#undef main
#include <map>
#include <sstream>

struct RevisionLearner : Learner {
    enum Stage { PREFIX=0, INITIAL_COVER=1, LEARN=2, UNIFORM=3, TARGET=4, FALLBACK=5, BASELINE=6, MAUB_INIT=7 };
    Stage stage=LEARN;
    std::string policy; bool targeted=false, bootstrap=false, osm=false, maub=false, greedy_baseline=false;
    int64_t h0=0; int K=0; std::vector<int64_t> prefix_starts;
    std::vector<std::vector<int>> blocks;
    Values widths{},batch_x{};
    Counts required{},batch_N{},batch_S{};
    int wa=-1,wb=-1;double g=0,w=0;int64_t cap=0,remaining=0,phase_rounds=0,repair_start=-1;
    int64_t repairs_started=0,repairs_completed=0,fallbacks=0,candidate_accepted=0;
    int64_t prefix_queries=0;int prefix_builds=0;
    int action_pos=0;std::vector<int64_t> action_counts; std::vector<int> stored_basis_order;
    std::map<Mask,int64_t> leader_visits;
    int64_t leader_changes=0,neighbor_updates=0;
    std::function<void(const std::string&,int64_t)> log_event;
    RevisionLearner(int d_,int r_,int mode_,std::string p,int64_t h,int k,std::function<bool(Mask)> ask)
      : Learner(d_,r_,mode_,false,ask),policy(p),h0(h),K(k) {
        targeted=(p=="target"||p=="warm_target"||p=="boot_target");
        bootstrap=(p=="boot"||p=="boot_target");osm=(p=="klosm");maub=(p=="maub");greedy_baseline=(p=="greedy");
        blocks={sigma};
        if(osm||greedy_baseline)stage=BASELINE;
        else if(maub){build(0);stage=MAUB_INIT;}
        else if(h0>0){stage=PREFIX;
            if(bootstrap){if(K<1||h0<K*int(cover_size()))throw std::runtime_error("Invalid bootstrap");
                // Fixed equally spaced starts, including time 0; no gap or final horizon.
                prefix_starts.push_back(0);
                for(int j=1;j<K;++j)prefix_starts.push_back(j*h0/K);
                for(int j=1;j<K;++j)if(prefix_starts[j]-prefix_starts[j-1]<int64_t(cover_size()))throw std::runtime_error("Bootstrap segments too short");
                build(0);prefix_builds=1;}
        }else {build(0);stage=INITIAL_COVER;}
    }
    size_t cover_size()const{return size_t(d-r+1);}
    void emit(const std::string&name,int64_t t){if(log_event)log_event(name,t);}
    void means_order(){
        std::iota(sigma.begin(),sigma.end(),0);
        std::sort(sigma.begin(),sigma.end(),[&](int a,int b){double x=N[a]?double(S[a])/N[a]:0.,y=N[b]?double(S[b])/N[b]:0.;return x==y?a<b:x>y;});
    }
    void cert_build(int64_t t){build(t);stage=INITIAL_COVER;emit("certificate_build",t);}
    Mask optimistic(int64_t t,bool forced=true){
        if(forced&&ell%2==0)return basis_mask;
        double f=std::log(double(t)+1)+6*std::log(1+std::log(double(t)+1));
        for(int i=0;i<d;++i)U[i]=kl_index(S[i],N[i],f,mode,U[i]);
        if(t==1595){std::cerr<<std::setprecision(20)<<"NUMERICS t="<<t<<" ell="<<ell<<"\n";for(int i:outside)std::cerr<<i<<" j="<<partner[i]<<" N="<<N[i]<<" S="<<S[i]<<" Ui="<<U[i]<<" Uj="<<U[partner[i]]<<" gain="<<(U[i]-U[partner[i]])<<"\n";}
        int winner=-1;double gain=0;
        for(int i:outside){double a=U[i]-U[partner[i]];if(a>gain){gain=a;winner=i;}}
        return winner<0?basis_mask:(basis_mask^bit(partner[winner]))|bit(winner);
    }
    Mask index_greedy(int64_t t,bool original=false){
        double f=original?(t<3?0.:std::log(double(t))+3*std::log(std::log(double(t)))):
            std::log(double(t)+1)+6*std::log(1+std::log(double(t)+1));
        for(int i=0;i<d;++i)U[i]=kl_index(S[i],N[i],f,mode,U[i]);
        std::vector<int> order(d);std::iota(order.begin(),order.end(),0);
        std::sort(order.begin(),order.end(),[&](int a,int b){return U[a]==U[b]?a<b:U[a]>U[b];});
        basis_mask=greedy(order,&basis);return basis_mask;
    }
    std::vector<int> empirical_basis_order(){auto v=basis;
        std::sort(v.begin(),v.end(),[&](int a,int b){double x=double(S[a])/N[a],y=double(S[b])/N[b];return x==y?a<b:x<y;});return v;}
    void neighbors(int64_t t){
        outside.clear();partner.assign(d,-1);stored_basis_order=empirical_basis_order();
        for(int i=0;i<d;++i)if(!(basis_mask&bit(i)))outside.push_back(i);
        for(int j:stored_basis_order)for(int i:outside)if(partner[i]<0&&oracle((basis_mask^bit(j))|bit(i)))partner[i]=j;
        for(int i:outside)if(partner[i]<0)throw std::runtime_error("Missing MAUB neighbor");
        ++neighbor_updates;emit("neighbor_update",t);
    }
    void maub_leader(int64_t t){means_order();basis_mask=greedy(sigma,&basis);++leader_changes;neighbors(t);}
    Mask decide_v(int64_t t){
        if(stage==BASELINE){
            if(!maub)return index_greedy(t,osm);
            bool higher=false;for(int i:outside)if(double(S[i])/N[i]>double(S[partner[i]])/N[partner[i]]){higher=true;break;}
            if(higher)maub_leader(t-1);else if(empirical_basis_order()!=stored_basis_order)neighbors(t-1);
            int64_t l=++leader_visits[basis_mask];
            if((l-1)%(d-r+1)==0)return basis_mask;
            for(int i=0;i<d;++i)U[i]=double(S[i])/N[i]+std::sqrt(2*std::log(double(l))/N[i]);
            int winner=-1;double gain=0.;for(int i:outside){double x=U[i]-U[partner[i]];if(x>gain){gain=x;winner=i;}}
            return winner<0?basis_mask:(basis_mask^bit(partner[winner]))|bit(winner);
        }
        if(stage==PREFIX){
            if(!bootstrap)return index_greedy(t);
            if(std::find(prefix_starts.begin(),prefix_starts.end(),t-1)!=prefix_starts.end()&&t>1){
                means_order();build(t-1);++prefix_builds;emit("prefix_build",t-1);}
            if(cover_pos<int(cover.size()))return cover[cover_pos];
            return optimistic(t);
        }
        if(stage==INITIAL_COVER||stage==MAUB_INIT||stage==UNIFORM||stage==FALLBACK)return cover[cover_pos];
        if(stage==TARGET){while(action_pos<int(action_counts.size())&&remaining==0){++action_pos;if(action_pos<int(action_counts.size()))remaining=action_counts[action_pos];}
            if(action_pos>int(outside.size()))throw std::runtime_error("Target schedule exhausted");
            return action_pos<int(outside.size())?cover[action_pos+1]:cover[0];}
        return optimistic(t);
    }
    std::vector<std::vector<int>> partition_from_intervals()const {
        auto parents=blocks;int pa=-1,pb=-1;
        for(size_t j=0;j<parents.size();++j)for(int i:parents[j]){if(i==wa)pa=j;if(i==wb)pb=j;}
        if(pa!=pb)parents={sigma};
        std::vector<std::vector<int>> next;
        for(const auto &parent:parents){
            auto v=parent;std::sort(v.begin(),v.end(),[&](int a,int b){double x=batch_x[a]-widths[a],y=batch_x[b]-widths[b];return x==y?a<b:x<y;});
            std::vector<std::vector<int>> components;double high=-1e300;
            for(int i:v){double low=batch_x[i]-widths[i],hi=batch_x[i]+widths[i];
                if(components.empty()||low>high){components.push_back({i});high=hi;}else {components.back().push_back(i);high=std::max(high,hi);}}
            std::reverse(components.begin(),components.end());
            for(auto &c:components){std::vector<int> stable;for(int i:sigma)if(std::find(c.begin(),c.end(),i)!=c.end())stable.push_back(i);next.push_back(stable);}
        }
        return next;
    }
    void finish_repair(int64_t t){
        for(int i=0;i<d;++i)batch_x[i]=double(batch_S[i])/batch_N[i];
        auto next=partition_from_intervals();bool sep=true;
        for(const auto &c:next)if(std::find(c.begin(),c.end(),wa)!=c.end()&&std::find(c.begin(),c.end(),wb)!=c.end())sep=false;
        if(stage==TARGET&&!sep){
            ++fallbacks;stage=FALLBACK;cycles=0;cover_pos=0;batch_N.fill(0);batch_S.fill(0);widths.fill(w);emit("fallback_start",t);return;
        }
        if(stage==TARGET)++candidate_accepted;
        blocks=next;sigma.clear();for(const auto &c:blocks)for(int i:c)sigma.push_back(i);
        ++repairs_completed;emit("repair_complete",t);cert_build(t);
    }
    void trigger(int64_t t){
        const double c=std::log(32.*d*d)+6*std::log(double(age));Values means{},radii{};
        for(int i=0;i<d;++i){if(n[i]<=0)throw std::runtime_error("Undefined local mean");means[i]=double(s[i])/n[i];radii[i]=std::sqrt(c/(2*n[i]));}
        for(auto [a,b]:edges)if(means[a]-means[b]>2*(radii[a]+radii[b])){
            wa=a;wb=b;g=(means[a]-means[b])/2;w=g/(4*d);repair_start=t;++repairs_started;phase_rounds=0;
            cap=int64_t(std::ceil(std::log((targeted?32.:16.)*d*d)/(2*w*w)));
            if(cap<=0)throw std::runtime_error("Invalid repair cap");
            batch_N.fill(0);batch_S.fill(0);cycles=0;cover_pos=0;widths.fill(w);
            if(!targeted){stage=UNIFORM;emit("repair_start",t);return;}
            stage=TARGET;double ma=double(S[a])/N[a],mb=double(S[b])/N[b],low=std::min(ma,mb),high=std::max(ma,mb);
            for(int i=0;i<d;++i){double x=double(S[i])/N[i],dist=std::max({0.,low-x,x-high});widths[i]=std::max(w,dist/4.);
                required[i]=int64_t(std::ceil(std::log(32.*d*d)/(2*widths[i]*widths[i])));}
            action_counts.clear();Counts incidental{};
            for(int i:outside){action_counts.push_back(required[i]);for(int j:basis)if(j!=partner[i])incidental[j]+=required[i];}
            int64_t mbasis=0;for(int j:basis)mbasis=std::max(mbasis,required[j]-incidental[j]);action_counts.push_back(mbasis);
            action_pos=0;remaining=action_counts[0];emit("repair_start",t);return;
        }
    }
    void observe_v(Mask a,Mask z,int64_t t){
        for(Mask m=a;m;m&=m-1){int i=__builtin_ctzll(m);++N[i];S[i]+=bool(z&bit(i));}
        if(stage==BASELINE)return;
        if(stage==PREFIX){
            if(bootstrap){if(cover_pos<int(cover.size()))++cover_pos;else ++ell;}
            if(t==h0){means_order();blocks={sigma};emit("prefix_complete",t);cert_build(t);}return;
        }
        if(stage==MAUB_INIT){++cover_pos;if(cover_pos==int(cover.size())){for(int i=0;i<d;++i)if(!N[i])throw std::runtime_error("Unobserved MAUB coordinate");maub_leader(t);stage=BASELINE;}return;}
        if(stage==TARGET){
            ++phase_rounds;for(Mask m=a;m;m&=m-1){int i=__builtin_ctzll(m);if(batch_N[i]<required[i]){++batch_N[i];batch_S[i]+=bool(z&bit(i));}}
            --remaining;bool done=true;for(int i=0;i<d;++i)if(batch_N[i]<required[i]){done=false;break;}
            if(done)finish_repair(t);return;
        }
        if(stage==UNIFORM||stage==FALLBACK){
            ++phase_rounds;if(cover_pos==0){for(int i:basis){++batch_N[i];batch_S[i]+=bool(z&bit(i));}}
            else{int i=outside[cover_pos-1];++batch_N[i];batch_S[i]+=bool(z&bit(i));}
            ++cover_pos;if(cover_pos==int(cover.size())){cover_pos=0;++cycles;if(cycles==cap)finish_repair(t);}return;
        }
        for(Mask m=a;m;m&=m-1){int i=__builtin_ctzll(m);++n[i];s[i]+=bool(z&bit(i));}++age;
        if(stage==INITIAL_COVER){++cover_pos;if(cover_pos==int(cover.size())){stage=LEARN;trigger(t);}}
        else{++ell;trigger(t);}
    }
};
const char* stage_name(int s){const char* n[]={"prefix","cover","learning","uniform","target","fallback","baseline","maub_init"};return n[s];}
void revision_snapshot(std::ostream&out,const RevisionLearner&l,const Environment&e,const std::array<int64_t,8>&rounds,const std::array<long double,8>&regrets,const std::map<Mask,int64_t>&actions){
    out<<std::setprecision(17)<<"{\"t\":"<<e.round()<<",\"regret\":"<<e.regret()<<",\"queries\":"<<e.queries()<<",\"phase\":\""<<stage_name(l.stage)<<"\",\"builds\":"<<l.builds
      <<",\"repairs_started\":"<<l.repairs_started<<",\"repairs_completed\":"<<l.repairs_completed<<",\"fallbacks\":"<<l.fallbacks<<",\"candidate_accepted\":"<<l.candidate_accepted
      <<",\"prefix_queries\":"<<l.prefix_queries<<",\"prefix_builds\":"<<l.prefix_builds<<",\"last_query\":"<<e.last_query()<<",\"last_rebuild\":"<<l.last_rebuild
      <<",\"certificate_correct\":"<<((l.osm||l.maub||l.greedy_baseline||l.stage==RevisionLearner::PREFIX)?-1:int(e.cert_correct(l.edges)))
      <<",\"basis_optimal\":"<<(l.basis_mask==e.optimum_mask())<<",\"order_correct\":"<<e.order_correct(l.sigma)<<",\"basis_mask\":"<<l.basis_mask
      <<",\"all_actions_feasible\":true,\"action_reward_hash\":\""<<e.hash()<<"\",\"leader_changes\":"<<l.leader_changes<<",\"neighbor_updates\":"<<l.neighbor_updates;
    out<<",\"N\":";json_array(out,l.N,l.d);out<<",\"S\":";json_array(out,l.S,l.d);out<<",\"n\":";json_array(out,l.n,l.d);out<<",\"s\":";json_array(out,l.s,l.d);
    out<<",\"sigma\":";json_array(out,l.sigma,l.d);out<<",\"partner\":";json_array(out,l.partner,l.d);out<<",\"batch_N\":";json_array(out,l.batch_N,l.d);out<<",\"batch_S\":";json_array(out,l.batch_S,l.d);
    out<<",\"cap\":"<<l.cap<<",\"g\":"<<l.g<<",\"repair_start\":"<<l.repair_start<<",\"stage_rounds\":";json_array(out,rounds,8);out<<",\"stage_regret\":";json_array(out,regrets,8);
    out<<",\"action_counts\":[";bool first=true;for(auto [mask,n]:actions){if(!first)out<<',';first=false;out<<'['<<mask<<','<<n<<']';}out<<"]}\n";
}
int main(int argc,char**argv){try{
    if(argc<8){std::cerr<<"usage: simulator_v148 spec output policy T rootmode h0 K [trace]\n";return 2;}
    Specification spec(argv[1]);std::string prefix=argv[2],p=argv[3];int64_t T=std::stoll(argv[4]),h=std::stoll(argv[6]);int mode=std::stoi(argv[5]),K=std::stoi(argv[7]);
    Environment env(spec,argc>8?argv[8]:"-");std::ofstream out(prefix+".jsonl"),ev(prefix+".events.jsonl");
    if(!out||!ev)throw std::runtime_error("Output creation failed");
    bool log_oracles=p!="klosm"&&p!="greedy";
    if(log_oracles)env.query_log=[&](Mask m,bool yes,int64_t t){if((p=="warm"||p=="warm_target")&&t<h)return;ev<<"{\"event\":\"oracle\",\"t\":"<<t<<",\"mask\":"<<m<<",\"answer\":"<<yes<<"}\n";};
    RevisionLearner l(spec.d,spec.r,mode,p,h,K,[&](Mask m){return env.ask(m);});
    l.log_event=[&](const std::string&name,int64_t t){
        if(name=="prefix_complete")l.prefix_queries=env.queries();
        ev<<std::setprecision(17)<<"{\"event\":\""<<name<<"\",\"t\":"<<t<<",\"queries\":"<<env.queries()<<",\"regret\":"<<env.regret()<<",\"basis_mask\":"<<l.basis_mask
          <<",\"wa\":"<<l.wa<<",\"wb\":"<<l.wb<<",\"g\":"<<l.g<<",\"cap\":"<<l.cap<<",\"stage\":\""<<stage_name(l.stage)<<"\",\"action_counts\":";
        json_array(ev,l.action_counts,l.action_counts.size());ev<<",\"required\":";json_array(ev,l.required,l.d);ev<<",\"widths\":";json_array(ev,l.widths,l.d);ev<<"}\n";
    };
    l.emit("initial",0);std::array<int64_t,8> rounds{};std::array<long double,8> regrets{};std::map<Mask,int64_t> actions;
    size_t cp=0;for(int64_t t=1;t<=T;++t){Mask a=l.decide_v(t);int stage=int(l.stage);double old=env.regret();Mask z=env.play(a);++rounds[stage];regrets[stage]+=env.regret()-old;++actions[a];l.observe_v(a,z,t);
        if(cp<spec.checkpoints.size()&&t==spec.checkpoints[cp]){env.check_counts(l.N,l.S);revision_snapshot(out,l,env,rounds,regrets,actions);++cp;}}
    std::cout<<p<<" T="<<T<<" R="<<env.regret()<<" Q="<<env.queries()<<" repair="<<l.repairs_completed<<"/"<<l.repairs_started<<" hash="<<env.hash()<<'\n';
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
