// Caller excludes secondary enemies and Nunchaku (see simple_fight).
// Exact bounded BFS for fixed-cost, single-target attacks and block.
// Caller verifies semantic eligibility. Fixed sizes are checked again here.
#include <algorithm>
#include <array>
#include <vector>

namespace {
constexpr int N = 5, K = 9, H = 10;
struct State {
    int used, block, dealt, energy, life, guard, shiv;
    std::array<int, N> hp, shield, weak;
    bool operator==(const State&) const = default;
};
struct Node {
    State state;
    int depth;
    std::array<int,H> path;
};
}

// Input: cap, energy, hp, block, enemy count, variant count, generated Shiv damage,
// enemies [hp, block, weak, incoming, incoming if weakened, hits, thorns, revives],
// variants [physical index, equivalence class, cost, block, target, damage, weak, stop, shivs].
// Output: expanded, cap hit, draw, discard, then K x [value, depth, path...].
extern "C" __declspec(dllexport) int search_v2(const int* in, int len, int* out) {
    if (len < 7) return 0;
    int cap=in[0], hp=in[2], block=in[3], n=in[4], m=in[5];
    if (n<1 || n>N || cap<1 || cap>256 || m<0 || m>50 || len!=7+8*n+9*m) return 0;
    for (int i=0;i<len;++i) if (in[i]<-1 || in[i]>1000000) return 0;
    Node initial{};
    initial.state.energy=in[1];
    initial.state.life=hp;
    initial.state.guard=block;
    const int* enemies=in+7;
    const int* moves=enemies+8*n;
    int allHits=0;
    for (int j=0;j<n;++j) {
        auto e=enemies+8*j;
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
            auto e=enemies+8*j;
            incoming+=e[s.weak[j]?4:3];
            hits+=e[5];
        }
        int unblocked=std::max(0,incoming-s.guard);
        int loss=hp-std::max(0,s.life-unblocked);
        bool alive=loss<hp, kill=dead==n, full=alive && !unblocked && hits==allHits;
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
        if (kill || !s.life || node.depth==H) continue;
        int lastClass=-1,lastIndex=-1;
        // A single generated zero-cost Shiv sorts before all positive-cost
        // groups. Its original target set remains part of the state key.
        for (int i=s.shiv ? -n : 0;i<m;++i) {
            int shiv[]={H,0,0,0,i+n,in[6],0,0,0};
            const int* v=i<0 ? shiv : moves+9*i;
            int idx=v[0], j=v[4];
            if (idx<0 || (i>=0 && idx>=H) || j>=n) return 0;
            if (i<0 && !(s.shiv & (1<<j))) continue;
            if (s.used & (1<<idx)) continue;
            if (lastClass==v[1] && lastIndex!=idx) continue;
            lastClass=v[1]; lastIndex=idx;
            if (v[2]>s.energy || (j>=0 && !s.hp[j])) continue;
            // Even when the queue is full, play() may mask a lethal hit
            // before a draw or discard. Preserve those reasons at the cap.
            if (j>=0 && enemies[8*j+7] && v[5]>=s.hp[j]+s.shield[j]) return 0;
            if (v[7]) {out[v[7]==1?2:3]=1; continue;}
            if (int(queue.size())>cap) continue;
            Node next=node;
            auto& t=next.state;
            if (i<0) t.shiv=0;
            else t.used|=1<<idx;
            t.energy-=v[2];
            t.block+=v[3];
            t.guard+=v[3];
            t.dealt+=v[5];
            if (j>=0) {
                auto e=enemies+8*j;
                t.life=std::max(0,t.life-std::max(0,e[6]-t.guard));
                t.guard=std::max(0,t.guard-e[6]);
                int absorb=std::min(t.shield[j],v[5]);
                t.shield[j]-=absorb;
                t.hp[j]=std::max(0,t.hp[j]-v[5]+absorb);
                if (t.hp[j]) t.weak[j]+=v[6];
            }
            if (v[8])
                for (int k=0;k<n;++k) if (t.hp[k]) t.shiv|=1<<k;
            next.path[next.depth++]=i<0 ? m+j : i;
            if (std::none_of(queue.begin(),queue.end(),[&](const Node& q){return q.state==t;}))
                queue.push_back(next);
        }
    }
    out[1]=int(queue.size())>cap;
    return 1;
}
