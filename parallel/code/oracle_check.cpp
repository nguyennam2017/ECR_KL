#include "product_support.hpp"
int main(int argc,char**argv){try{if(argc!=2)return 2;Specification s(argv[1]);uint64_t m;while(std::cin>>m)std::cout<<int(s.independent(m))<<'\n';}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
