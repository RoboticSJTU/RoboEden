// Exact ordered greedy cover and two-for-one exchanges over sparse incidence lists.
#include <algorithm>
#include <vector>
#include <cstdint>
#include <immintrin.h>

using List=std::vector<int>;
struct Cover {
    int n,m;
    const uint8_t* a;
    const int* order;
    std::vector<List> rows,cols;
    List initial;
    Cover(int n_,int m_,const uint8_t* a_,const int* o):n(n_),m(m_),a(a_),order(o),
        rows(n),cols(m),initial(m){
        for(int r=0;r<n;++r){
            auto insert=[&](int c){rows[r].push_back(c);cols[c].push_back(r);++initial[c];};
            auto line=a+size_t(r)*m;
            int j=0;
            for(;j+32<=m;j+=32){
                auto x=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(line+j));
                unsigned mask=~unsigned(_mm256_movemask_epi8(_mm256_cmpeq_epi8(x,_mm256_setzero_si256())));
                while(mask){insert(j+__builtin_ctz(mask));mask&=mask-1;}
            }
            for(;j<m;++j)if(line[j])insert(j);
        }
    }
    List greedy(int first){
        List score=initial, selected;
        std::vector<uint8_t> seen(n);
        for(int left=n;left>0;){
            int c=selected.empty()?first:int(std::max_element(score.begin(),score.end())-score.begin());
            if(!score[c] && !selected.empty())return {};
            selected.push_back(c);
            for(int r:cols[c])if(!seen[r]){
                seen[r]=1;--left;for(int k:rows[r])--score[k];
            }
        }
        return selected;
    }
    void improve(List &s){
        List rank(m);
        for(int i=0;i<m;i++)rank[order[i]]=i;
        for(;;){
            List cnt(n);
            for(int c:s)for(int r:cols[c])++cnt[r];
            for(int i=int(s.size())-1;i>=0;i--){
                int c=s[i];
                if(std::none_of(cols[c].begin(),cols[c].end(),[&](int r){return cnt[r]==1;})){
                    for(int r:cols[c])--cnt[r];
                    s.erase(s.begin()+i);
                }
            }
            if(s.size()<=2)return;
            // Each irredundant item owns a unique witness. A replacement for
            // (i,j) has to cover both, plus every row only covered by this pair.
            List owner(n,-1), witness(s.size(),-1);
            for(int i=0;i<int(s.size());++i){
                for(int r:cols[s[i]])if(cnt[r]==1){owner[r]=i;witness[i]=r;break;}
            }
            bool changed=false;
            for(int i=0;i<int(s.size())-1;i++){
                int best=int(s.size()),replacement=-1;
                for(int c:rows[witness[i]])for(int r:cols[c]){
                    int j=owner[r];
                    if(j<=i || j>best || (j==best && rank[c]>=rank[replacement]))continue;
                    auto fails=[&](int u,int v){
                        for(int w:cols[u]){
                            auto row=a+size_t(w)*m;
                            if(!row[c] && cnt[w]==1+row[v])return true;
                        }
                        return false;
                    };
                    if(fails(s[i],s[j])||fails(s[j],s[i]))continue;
                    best=j;replacement=c;
                }
                if(replacement!=-1){
                    s.erase(s.begin()+best);s.erase(s.begin()+i);
                    s.push_back(replacement);changed=true;break;
                }
            }
            if(!changed)return;
        }
    }
};
extern "C" int solve(int n,int m,const uint8_t* data,const int* order,int* out) noexcept {
    try{
        Cover ctx(n,m,data,order);
        for(auto& r:ctx.rows)if(r.empty())return 0;
        int first=std::max_element(ctx.initial.begin(),ctx.initial.end())-ctx.initial.begin();
        int count=(first==order[0]?1:2);
        for(int k=0;k<count;k++){
            auto s=ctx.greedy(k?order[0]:first);
            if(s.empty())return -1;
            ctx.improve(s);
            *out++=int(s.size());out=std::copy(s.begin(),s.end(),out);
        }
        return count;
    }catch(...){return -1;}
}
