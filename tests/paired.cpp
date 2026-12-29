// 枚举奇偶行块数，验证调度与归并共用的分段数、无重叠覆盖和尾部范围。
#include "../src/flashattention/versions/v2_causal_sched_gqa_d256/schedule.cuh"
#include <cassert>
#include <vector>
#include <cstdio>
using namespace fa_v2;
template<int P,bool KV>
void check() {
    for (int n=FwdParts;n<=512;++n) {
        std::vector<int> next(n), idx(n);
        if (KV) for (int i=0;i<n;++i) next[i]=i;
        for (int t=0;t<n*P/2;++t) {
            auto s=map<P,KV>(n,t);
            assert(s.block>=0 && s.block<n && s.index==idx[s.block]++);
            assert(s.first==next[s.block] && s.last>s.first);
            next[s.block]=s.last;
        }
        for (int i=0;i<n;++i) {
            assert(next[i]==(KV?n:i+1));
            assert(idx[i]==parts<P>(n,KV?n-i:i+1) && idx[i]<P);
        }
    }
}
int main() {
    check<FwdParts,false>();
    check<BwdParts,true>();
    check<BwdParts,false>();
    puts("PASS paired coverage, 6..512 tiles, Q and KV");
}
