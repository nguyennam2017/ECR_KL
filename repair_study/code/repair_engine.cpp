// Repair-timing diagnostic for the unmodified core policy (Algorithm 1,
// parallel groupwise actions, uniform repair), with optional packed repair.
// The learner class is the archived ProductLearner; this driver only records
// event times and stops a run a fixed number of rounds after the last build.
#include "product_support.hpp"
int main(int argc,char**argv){try{
    if(argc<8){std::cerr<<"usage: repair_engine spec output Tmax seed pack tail product\n";return 2;}
    Specification spec(argv[1]);std::string path=argv[2];int64_t Tmax=std::stoll(argv[3]);
    uint64_t seed=std::stoull(argv[4]);bool pack=std::stoi(argv[5]);int64_t tail=std::stoll(argv[6]);int product=std::stoi(argv[7]);
    Environment env(spec,"-");
    ProductLearner l(spec.d,spec.r,0,"cold",0,0,[&](Mask m){return env.ask(m);},seed,0,0,product,pack,false);
    l.exploration_c=6.;l.credits=0;
    std::ostringstream ev;bool first=true;int64_t last_event=0;
    auto rec=[&](const std::string&name,int64_t t){
        if(!first)ev<<',';first=false;last_event=t;
        ev<<std::setprecision(10)<<"{\"event\":\""<<name<<"\",\"t\":"<<t<<",\"queries\":"<<env.queries()<<",\"builds\":"<<l.builds
          <<",\"g\":"<<l.g<<",\"cap\":"<<l.cap<<",\"a\":"<<l.wa<<",\"b\":"<<l.wb<<"}";};
    l.log_event=rec;l.event=[&](const std::string&n,int64_t t){if(n=="build")rec("build",t);};
    int64_t t=1;
    for(;t<=Tmax;++t){Mask a=l.decide_p(t);if(pop(a)!=spec.r||!spec.independent(a))throw std::runtime_error("Infeasible action");
        Mask z=env.play(a);l.observe_p(a,z,t);
        bool repairing=(l.stage==RevisionLearner::UNIFORM||l.stage==RevisionLearner::TARGET||l.stage==RevisionLearner::FALLBACK);
        if(!repairing&&l.repairs_completed>0&&t-l.last_rebuild>=tail){++t;break;}
    }
    const int64_t T=t-1;env.check_counts(l.N,l.S);
    bool repairing=(l.stage==RevisionLearner::UNIFORM||l.stage==RevisionLearner::TARGET||l.stage==RevisionLearner::FALLBACK);
    std::ofstream out(path);out<<std::setprecision(17)<<"{\"T\":"<<T<<",\"Tmax\":"<<Tmax<<",\"tail\":"<<tail<<",\"pack\":"<<pack
      <<",\"regret\":"<<env.regret()<<",\"queries\":"<<env.queries()<<",\"builds\":"<<l.builds<<",\"repairs_started\":"<<l.repairs_started
      <<",\"repairs_completed\":"<<l.repairs_completed<<",\"active_repair\":"<<repairing<<",\"certificate_correct\":"<<l.cert_correct_eval(spec.mu)
      <<",\"basis_optimal\":"<<(std::abs(spec.reward(l.basis_mask)-spec.reward(env.optimum_mask()))<1e-12)
      <<",\"last_query\":"<<env.last_query()<<",\"last_rebuild\":"<<l.last_rebuild<<",\"events\":["<<ev.str()<<"],\"hash\":\""<<env.hash()<<"\"}\n";
    std::cout<<"T="<<T<<" R="<<env.regret()<<" Q="<<env.queries()<<" rep="<<l.repairs_completed<<" active="<<repairing<<"\n";
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
