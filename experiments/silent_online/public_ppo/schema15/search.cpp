// Exact bounded BFS for fixed-cost, single-target attacks and block.
// Caller verifies semantic eligibility. Fixed sizes are checked again here.
#include <algorithm>
#include <array>
#include <vector>

namespace {
constexpr int N = 5, K = 9, H = 10;
struct State {
    int used, block, dealt, energy;
    std::array<int, N> hp, shield, weak;
    bool operator==(const State&) const = default;
};
struct Node {
    State state;
    int depth;
    std::array<int,H> path;
};
}

// Input: cap, energy, hp, block, enemy count, variant count,
// enemies [hp, block, weak, incoming, incoming if weakened, hits],
// variants [physical index, equivalence class, cost, block, target, damage, weak, stop].
// Output: expanded, cap hit, draw, discard, then K x [value, depth, path...].
extern "C" __declspec(dllexport) int search(const int* in, int len, int* out) {
    if (len < 6) return 0;
    int cap=in[0], hp=in[2], block=in[3], n=in[4], m=in[5];
    if (n<1 || n>N || cap<1 || cap>256 || m<0 || m>50 || len!=6+6*n+8*m) return 0;
    for (int i=0;i<len;++i) if (in[i]<-1 || in[i]>1000000) return 0;
    Node initial{};
    initial.state.energy=in[1];
    const int* enemies=in+6;
    const int* moves=enemies+6*n;
    int allHits=0;
    for (int j=0;j<n;++j) {
        auto e=enemies+6*j;
        initial.state.hp[j]=e[0];
        initial.state.shield[j]=e[1];
        initial.state.weak[j]=e[2];
        allHits+=e[5];
    }
    std::vector<Node> queue;
    queue.reserve(cap+1);
    queue.push_back(initial);
    for (int i=0;i<K;++i) out[4+i*(H+2)]=-1;
    for (size_t cursor=0;cursor<queue.size() && int(cursor)<cap;++cursor) {
        Node node=queue[cursor];
        const State& s=node.state;
        int incoming=0, hits=0, dead=0;
        for (int j=0;j<n;++j) {
            if (!s.hp[j]) {++dead; continue;}
            auto e=enemies+6*j;
            incoming+=e[s.weak[j]?4:3];
            hits+=e[5];
        }
        int loss=std::min(hp,std::max(0,incoming-block-s.block));
        bool alive=loss<hp, kill=dead==n, full=alive && !loss && hits==allHits;
        int scores[K]={s.block,s.dealt,dead,loss,full,kill,alive,kill&&alive,full&&kill};
        for (int i=0;i<K;++i) {
            auto slot=out+4+i*(H+2);
            if (slot[0]<0 || (i==3 ? scores[i]<slot[0] : scores[i]>slot[0])) {
                slot[0]=scores[i];
                slot[1]=node.depth;
                std::copy_n(node.path.begin(),node.depth,slot+2);
            }
        }
        ++out[0];
        if (kill || node.depth==H) continue;
        int lastClass=-1,lastIndex=-1;
        for (int i=0;i<m;++i) {
            auto v=moves+8*i;
            int idx=v[0], j=v[4];
            if (idx<0 || idx>=H || j>=n) return 0;
            if (s.used & (1<<idx)) continue;
            if (lastClass==v[1] && lastIndex!=idx) continue;
            lastClass=v[1]; lastIndex=idx;
            if (v[2]>s.energy || (j>=0 && !s.hp[j])) continue;
            if (v[7]) {out[v[7]==1?2:3]=1; continue;}
            if (int(queue.size())>cap) continue;
            Node next=node;
            auto& t=next.state;
            t.used|=1<<idx;
            t.energy-=v[2];
            t.block+=v[3];
            t.dealt+=v[5];
            if (j>=0) {
                int absorb=std::min(t.shield[j],v[5]);
                t.shield[j]-=absorb;
                t.hp[j]=std::max(0,t.hp[j]-v[5]+absorb);
                if (t.hp[j]) t.weak[j]+=v[6];
            }
            next.path[next.depth++]=i;
            if (std::none_of(queue.begin(),queue.end(),[&](const Node& q){return q.state==t;}))
                queue.push_back(next);
        }
    }
    out[1]=int(queue.size())>cap;
    return 1;
}
