// Exact KL-greedy with an O(d)-word structural certificate cache.
// The verifier certifies the SAME greedy action; it is not an approximate policy.
#include "product_support.hpp"
int main(int argc,char**argv){try{
    if(argc<6){std::cerr<<"usage: flag_greedy spec output T mode c\n";return 2;}
    Specification spec(argv[1]);int64_t T=std::stoll(argv[3]);int mode=std::stoi(argv[4]);double c=std::stod(argv[5]);
    Environment env(spec,"-");OracleAudit audit(spec.r);
    ProductLearner l(spec.d,spec.r,mode,"greedy",0,0,[&](Mask m){bool a=env.ask(m);audit.record(m,a);return a;},1234,0,0,0,false,false);
    bool exact_partition=false,recognition_attempted=false;int64_t cache_hits=0;
    for(int64_t t=1;t<=T;++t){
        const double f=std::log(double(t)+1)+c*std::log(1+std::log(double(t)+1));
        for(int i=0;i<spec.d;++i)l.U[i]=kl_index(l.S[i],l.N[i],f,mode,l.U[i]);
        std::vector<int>order(spec.d);std::iota(order.begin(),order.end(),0);
        std::sort(order.begin(),order.end(),[&](int a,int b){return l.U[a]==l.U[b]?a<b:l.U[a]>l.U[b];});
        Mask action=0,seen=0;bool valid=!l.flag_groups.empty();
        if(valid)for(int i:order){int k=l.group_of[i];
            if(!(seen&bit(k))){seen|=bit(k);action|=bit(i);}
            else if(!exact_partition&&(seen&((bit(k+1))-1))!=((bit(k+1))-1)){valid=false;break;}
            if(pop(action)==spec.r)break;
        }
        if(valid)++cache_hits;
        else{l.sigma=order;l.build(t-1);action=l.basis_mask;}
        if(!recognition_attempted){
            recognition_attempted=true;exact_partition=true;
            for(int i:l.outside){bool parallel=spec.r==1||!l.oracle(bit(i)|bit(l.partner[i]));exact_partition=exact_partition&&parallel;}
        }
        Mask z=env.play(action);
        for(Mask m=action;m;m&=m-1){int i=__builtin_ctzll(m);++l.N[i];l.S[i]+=bool(z&bit(i));}
    }
    env.check_counts(l.N,l.S);std::ofstream out(argv[2]);if(!out)throw std::runtime_error("Cannot open output");
    out<<std::setprecision(17)<<"{\"T\":"<<T<<",\"regret\":"<<env.regret()<<",\"queries\":"<<env.queries()<<",\"dominance16_queries\":"<<audit.sixteen.calls<<",\"builds\":"<<l.builds<<",\"cache_hits\":"<<cache_hits<<",\"recognized\":"<<exact_partition<<",\"last_query\":"<<env.last_query()<<",\"hash\":\""<<env.hash()<<"\",\"N\":";json_array(out,l.N,spec.d);out<<",\"S\":";json_array(out,l.S,spec.d);out<<"}\n";
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
