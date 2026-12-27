// New research variants: global mixture warnings, shortlists, and exact
// recognition of capacity-one partition matroids. No evaluator information
// enters these policy classes. See README and the accompanying proof note.
#include "budget_support.hpp"

struct StructureLearner : BudgetLearner {
    int shortlist_size=0;
    bool mixture_warning=false, recognition_enabled=false, recognized=false;
    std::vector<std::vector<int>> lists, groups;
    std::vector<int> cutoff;
    std::vector<bool> complete;
    std::array<long double,DMAX> logmix{};
    int group_cover=0,group_cover_length=0;
    int64_t mixture_rebuilds=0, local_rebuilds=0;
    bool diagnostic=false;
    StructureLearner(int d_,int r_,int mode_,const std::string&p,int64_t h,int k,
                    std::function<bool(Mask)> ask,uint64_t seed,int listk,bool mix,bool recog)
      :BudgetLearner(d_,r_,mode_,p,h,k,ask,seed),shortlist_size(listk),mixture_warning(mix),recognition_enabled(recog){
        lists.resize(d);cutoff.assign(d,0);complete.assign(d,false);logmix.fill(0);
        if(shortlist_size>0 && builds>0)augment();
        if(recognition_enabled && builds>0)recognize();
    }
    void augment(){
        std::vector<Mask>prefix(r+1,0);std::vector<int>pos(d,-1);
        for(int k=0;k<r;++k){prefix[k+1]=prefix[k]|bit(basis[k]);pos[basis[k]]=k;}
        lists.assign(d,{});complete.assign(d,false);cutoff.assign(d,0);
        for(int i:outside){
            lists[i].push_back(partner[i]);Mask chosen=bit(partner[i]);int bound=pos[partner[i]];
            while(true){
                // Dependence of J+i proves that all feasible removals are in J.
                bool exhausted=bound==0 || int(lists[i].size())==r;
                if(!exhausted)exhausted=!oracle(chosen|bit(i));
                if(exhausted){complete[i]=true;cutoff[i]=0;break;}
                if(int(lists[i].size())>=shortlist_size){cutoff[i]=bound;break;}
                // J+i is independent and J+P_bound+i is dependent. Find the
                // largest remaining circuit position, without testing actions.
                int lo=1,hi=bound;
                while(lo<hi){int mid=(lo+hi)/2;if(oracle(chosen|prefix[mid]|bit(i)))lo=mid+1;else hi=mid;}
                int j=basis[lo-1];if(chosen&bit(j))throw std::runtime_error("Duplicate shortlist entry");
                lists[i].push_back(j);chosen|=bit(j);bound=lo-1;
            }
        }
    }
    void recognize(){
        // This success condition identifies the whole matroid, not merely
        // a representation promised by the experiment's family label.
        bool all=true;
        for(int i:outside){
            bool singleton;
            if(shortlist_size>0)singleton=complete[i]&&lists[i].size()==1;
            else singleton=(r==1)||!oracle(bit(i)|bit(partner[i]));
            all=all&&singleton;
        }
        if(!all)return;
        recognized=true;groups.clear();
        for(int j:basis){std::vector<int>g{j};for(int i:outside)if(partner[i]==j)g.push_back(i);std::sort(g.begin(),g.end());groups.push_back(g);group_cover_length=std::max(group_cover_length,int(g.size()));}
        if(groups.size()!=size_t(r))throw std::runtime_error("Wrong number of recognized groups");
    }
    void build(int64_t t) override {
        Learner::build(t);
        if(shortlist_size>0)augment();
    }
    Mask optimistic(int64_t t,bool forced=true) override {
        if(shortlist_size==0)return RevisionLearner::optimistic(t,forced);
        if(forced&&ell%2==0)return basis_mask;
        double f=std::log(double(t)+1)+exploration_c*std::log(1+std::log(double(t)+1));
        for(int i=0;i<d;++i)U[i]=kl_index(S[i],N[i],f,mode,U[i]);
        int win=-1,remove=-1;double gain=0;
        for(int i:outside){int j=lists[i][0];for(int h:lists[i])if(U[h]<U[j]||(U[h]==U[j]&&h<j))j=h;
            double value=U[i]-U[j];if(value>gain){gain=value;win=i;remove=j;}}
        return win<0?basis_mask:(basis_mask^bit(remove))|bit(win);
    }
    std::pair<int,int> local_witness(){
        if(n[0]<=0)return {-1,-1};
        double c=std::log(32.*d*d)+6*std::log(double(age));Values mean{},rad{};
        for(int i=0;i<d;++i){if(!n[i])throw std::runtime_error("Undefined local statistics");mean[i]=double(s[i])/n[i];rad[i]=std::sqrt(c/(2*n[i]));}
        if(shortlist_size==0){for(auto [a,b]:edges)if(mean[a]-mean[b]>2*(rad[a]+rad[b]))return {a,b};return {-1,-1};}
        // A prefix condition is disjunctive. Every shortlist member must be
        // confidently above one earlier basis element before it is violated.
        std::vector<int>prefixmin(r+1,-1);
        for(int k=0;k<r;++k){int j=basis[k],old=prefixmin[k];prefixmin[k+1]=(old<0||mean[j]+2*rad[j]<mean[old]+2*rad[old])?j:old;}
        for(int i:outside)if(!complete[i]&&cutoff[i]>0){int h=prefixmin[cutoff[i]],j=lists[i][0];
            for(int v:lists[i])if(mean[v]-2*rad[v]<mean[j]-2*rad[j])j=v;
            if(mean[j]-2*rad[j]>mean[h]+2*rad[h])return {j,h};}
        for(int i:outside)for(int j:lists[i])if(mean[i]-mean[j]>2*(rad[i]+rad[j]))return {i,j};
        return {-1,-1};
    }
    long double pair_evidence(int a,int b) const {
        if(N[a]<=0||N[b]<=0||((long double)S[a])*N[b]<=((long double)S[b])*N[a])return -INFINITY;
        int64_t nn=N[a]+N[b],ss=S[a]+S[b];long double ll=0;
        if(ss)ll+=ss*std::log((long double)ss/nn);
        if(ss<nn)ll+=(nn-ss)*std::log((long double)(nn-ss)/nn);
        return logmix[a]+logmix[b]-ll;
    }
    std::pair<int,int> global_witness(int64_t t){
        long double threshold=std::log(8.L*d*(d-1))+3*std::log((long double)t+1);
        if(shortlist_size==0){for(auto [a,b]:edges)if(pair_evidence(a,b)>threshold)return {a,b};return {-1,-1};}
        std::vector<int>prefixmin(r+1,-1);
        for(int k=0;k<r;++k){int j=basis[k],old=prefixmin[k];prefixmin[k+1]=(old<0||((long double)S[j])*N[old]<((long double)S[old])*N[j])?j:old;}
        for(int i:outside)if(!complete[i]&&cutoff[i]>0){int h=prefixmin[cutoff[i]],wit=lists[i][0];bool all=true;
            for(int j:lists[i])if(pair_evidence(j,h)<=threshold){all=false;break;}
            if(all)return {wit,h};}
        for(int i:outside)for(int j:lists[i])if(pair_evidence(i,j)>threshold)return {i,j};
        return {-1,-1};
    }
    void trigger(int64_t t) override {
        if(recognized)return;
        std::pair<int,int>wit{-1,-1};bool global=false;
        if(credits>0&&mixture_warning){wit=global_witness(t);global=wit.first>=0;}
        if(wit.first<0)wit=local_witness();
        if(wit.first<0)return;
        if(credits>0){
            --credits;++direct_rebuilds;if(global)++mixture_rebuilds;else ++local_rebuilds;
            if(diagnostic)std::cerr<<"direct "<<t<<" "<<wit.first<<" "<<wit.second<<" "<<global<<"\n";
            means_order();blocks={sigma};emit(global?"mixture_rebuild":"local_rebuild",t);cert_build(t);return;
        }
        // Use the unchanged, finite targeted/uniform fallback at the detected
        // pair. The local criterion is exactly the original 2-radius test.
        auto saved=edges;edges={wit};RevisionLearner::trigger(t);edges=saved;
    }
    Mask decide_s(int64_t t){
        if(!recognized)return EnhancedLearner::decide_v(t);
        Mask action=0;
        if(group_cover<group_cover_length){for(const auto&g:groups)action|=bit(g[std::min(group_cover,int(g.size())-1)]);return action;}
        double f=std::log(double(t)+1)+exploration_c*std::log(1+std::log(double(t)+1));
        for(int i=0;i<d;++i)U[i]=kl_index(S[i],N[i],f,mode,U[i]);
        for(const auto&g:groups){int best=g[0];for(int i:g)if(U[i]>U[best]||(U[i]==U[best]&&i<best))best=i;action|=bit(best);}
        return action;
    }
    void observe_s(Mask a,Mask z,int64_t t){
        for(Mask m=a;m;m&=m-1){int i=__builtin_ctzll(m);long double successes=(z&bit(i))?S[i]:N[i]-S[i];logmix[i]+=std::log((successes+.5L)/(N[i]+1.L));}
        if(!recognized){EnhancedLearner::observe_v(a,z,t);return;}
        for(Mask m=a;m;m&=m-1){int i=__builtin_ctzll(m);++N[i];S[i]+=bool(z&bit(i));}
        if(group_cover<group_cover_length)++group_cover;
    }
    bool cert_correct_eval(const Values&mu)const{
        if(recognized)return true;
        if(shortlist_size==0){for(auto [a,b]:edges)if(mu[a]>mu[b])return false;return true;}
        for(int i:outside){double mn=1;for(int j:lists[i])mn=std::min(mn,mu[j]);if(mu[i]>mn)return false;
            if(!complete[i])for(int k=0;k<cutoff[i];++k)if(mu[basis[k]]<mn)return false;}
        return true;
    }
};
