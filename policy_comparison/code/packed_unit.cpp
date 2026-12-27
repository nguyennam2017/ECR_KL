// Deterministic schedule tests, not stochastic performance experiments.
#include "product_support.hpp"
int main(){try{
    std::mt19937_64 rng(202609185903ULL);int accepted=0,fallback=0;int64_t reward_rounds=0;
    for(int test=0;test<1000;++test){
        auto oracle=[](Mask a){int c[2]={0,0};for(int i=0;i<8;++i)if(a&bit(i))++c[i/4];return c[0]<=2&&c[1]<=2;};
        ProductLearner l(8,4,0,"target",0,0,oracle,1,0,0,2,true,true);l.credits=0;
        l.stage=RevisionLearner::TARGET;l.phase_rounds=0;l.batch_N.fill(0);l.batch_S.fill(0);
        l.wa=0;l.wb=1;l.w=.01;l.widths.fill(test%2?.01:1.);l.cap=7;l.cycles=0;l.cover_pos=0;
        int64_t H=0;for(int i=0;i<8;++i)l.required[i]=1+rng()%10;
        for(const auto&g:l.flag_groups){int64_t h=0;for(int i:g)h+=l.required[i];H=std::max(H,h);}
        auto sizes=l.flag_groups;int64_t fallH=7*l.cover.size();int64_t expected=H+(test%2?0:fallH),t=0;
        while(l.repairs_completed==0){++t;Mask a=l.decide_p(t);if(pop(a)!=4||!oracle(a))throw std::runtime_error("Unit schedule feasibility");
            Mask z=(test%2)?(a&bit(0)):0;l.observe_p(a,z,t);if(t>expected)throw std::runtime_error("Excess schedule duration");}
        if(t!=expected)throw std::runtime_error("Wrong exact duration");
        if(test%2){if(l.candidate_accepted!=1||l.fallbacks!=0)throw std::runtime_error("Candidate not accepted");++accepted;}
        else{if(l.candidate_accepted!=0||l.fallbacks!=1)throw std::runtime_error("Fallback not exercised");++fallback;}
        int64_t nsum=0;for(int i=0;i<8;++i)nsum+=l.N[i];if(nsum!=4*t)throw std::runtime_error("Unit global counts");reward_rounds+=t;
    }
    std::cout<<"{\"status\":\"passed\",\"deterministic_mock_reward_tests\":1000,\"accepted_candidates\":"<<accepted<<",\"completed_false_tie_fallbacks\":"<<fallback<<",\"schedule_rounds\":"<<reward_rounds<<"}\n";
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
