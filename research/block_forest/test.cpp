// SPDX-License-Identifier: MIT
#include "forest_blocks.hpp"
#include <array>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>

using namespace block_forest;
using std::vector;
static void require(bool ok) {
    if(!ok) throw std::runtime_error("test failure");
}
template<class F> void rejects(F f) {
    try { f(); } catch(const std::logic_error&) { return; }
    throw std::runtime_error("bad input accepted");
}
struct Problem {
    vector<I> h;
    vector<Edge> e;
    I offset;
    Goal goal;

    I eval(const Spins& s) const {
        require(h.size()==s.size());
        I v=offset;
        for(std::size_t i=0;i<h.size();++i) {
            require(s[i]==-1 || s[i]==1);
            v+=h[i]*s[i];
        }
        for(auto a:e) v+=a.weight*s[a.u]*s[a.v];
        return v;
    }
    I brute() const {
        Spins s(h.size(),-1);
        I best=eval(s);
        for(unsigned m=1;m<(1u<<s.size());++m) {
            for(unsigned i=0;i<s.size();++i) s[i]=2*int((m>>i)&1)-1;
            best=goal==Goal::max?std::max(best,eval(s)):std::min(best,eval(s));
        }
        return best;
    }
    // Independent two-state recurrence with aggregation during traversal.
    Spins reference() const {
        int n=int(h.size()), sign=goal==Goal::max?1:-1;
        vector<vector<std::pair<int,I>>> g(n);
        for(auto a:e) if(a.u!=a.v) {
            g[a.u].emplace_back(a.v,a.weight*sign);
            g[a.v].emplace_back(a.u,a.weight*sign);
        }
        vector<int> p(n,-2),list;
        vector<I> w(n);
        for(int x=0;x<n;++x) if(p[x]==-2) {
            p[x]=-1;
            auto k=list.size();
            list.push_back(x);
            for(;k<list.size();++k) {
                int a=list[k];
                for(auto [b,c]:g[a]) if(b!=p[a]) {
                    if(p[b]==-2) {list.push_back(b);p[b]=a;}
                    require(p[b]==a);
                    w[b]+=c;
                }
            }
        }
        vector<std::array<I,2>> dp(n);
        for(int i=0;i<n;++i) dp[i]={-sign*h[i],sign*h[i]};
        for(auto it=list.rbegin();it!=list.rend();++it) {
            int i=*it;
            if(p[i]>=0) for(int j=0;j<2;++j) {
                I f=(2*j-1)*w[i];
                dp[p[i]][j]+=std::max(dp[i][0]-f,dp[i][1]+f);
            }
        }
        Spins z(n);
        for(int i:list) {
            I f=p[i]<0?0:z[p[i]]*w[i];
            z[i]=dp[i][1]+f>dp[i][0]-f?1:-1;
        }
        return z;
    }
    void apply(const vector<Set>& d) {
        for(auto x:d) {
            if(x.kind==Kind::edge) e[x.id].weight=x.value;
            else if(x.kind==Kind::field) h[x.id]=x.value;
            else offset=x.value;
        }
    }
};
constexpr I limit=I(1)<<38;
void boundaries() {
    rejects([]{Model m({},{});});
    rejects([]{Model m({0,1,2},{{0,1,0},{2,1,0},{0,2,0}});});
    rejects([]{Model m({1},{{0,-1,0}});});
    rejects([]{Model m({1,2},{{0,2,0}});});
    rejects([]{Model m({std::numeric_limits<I>::min()},{});});
    rejects([]{Model m({0,0},{{1,0,limit+1}});});
    rejects([]{Model m({0},{},-limit-1);});
    rejects([]{Model m({0},{},0,Goal(19));});
    rejects([]{Model m(vector<I>(1000001),{});});
    rejects([]{Model m({1},vector<Edge>(2000001));});
    vector<Edge> edges;
    for(int i=1;i<192;++i) edges.push_back({i,i-1,limit});
    Model m(vector<I>(192,limit),edges,limit);
    auto before=m.solution();
    require(m.value()==384*limit);
    rejects([&]{m.spin(-1);}); rejects([&]{m.spin(192);});
    rejects([&]{m.update(vector<Set>(4097));});
    for(Set bad:vector<Set>{{Kind::field,192,0},{Kind::edge,191,1},
             {Kind::offset,1,0},{Kind::edge,-1,1},{Kind::field,9,limit+1},
             {Kind::offset,0,std::numeric_limits<I>::min()},{Kind(55),1,0}}) {
        rejects([&]{m.update({{Kind::field,0,-limit},{Kind::edge,62,-limit},bad});});
        require(m.value()==384*limit && m.solution()==before);
    }
    require(m.update({{Kind::field,0,0},{Kind::field,0,limit}})==384*limit);
    Model max_size(vector<I>(1000000,-limit),vector<Edge>(2000000,{0,0,limit}),limit);
    require(max_size.value()==3000001*limit);
}
int main() {
    boundaries();
    std::mt19937 gen(14823);
    auto draw=[&](int n){return int(gen()%n);};
    auto small=[&]()->I{return draw(7)-3;};
    int exhaustive=0,large=0;
    for(int k=0;k<1000;++k) {
        bool tiny=k<600;
        int n=tiny?1+draw(10):63+draw(500);
        Problem r{vector<I>(n),{},small(),k%2?Goal::min:Goal::max};
        vector<int> ids(n);
        std::iota(ids.begin(),ids.end(),0);
        if(k%3==1) std::shuffle(ids.begin(),ids.end(),gen);
        for(int i=0;i<n;++i) {
            r.h[i]=tiny?small():0;
            if(i==0 || (tiny && !draw(5)) || (!tiny && i==203 && k%7==0)) continue;
            int j=(tiny || i>n*4/5)?draw(i):i-1;
            I w=tiny?small():(draw(2)?limit:-limit);
            r.e.push_back({ids[i],ids[j],w});
            if(k%3==2 && !draw(7)) r.e.push_back({ids[j],ids[i],small()});
        }
        if(k%3==2) r.e.push_back({0,0,small()});
        if(k%3==1) std::shuffle(r.e.begin(),r.e.end(),gen);
        Model m(r.h,r.e,r.offset,r.goal);
        for(int j=0;j<=25;++j) {
            vector<Set> d;
            if(j) for(int a=0;a<1+j%6;++a) {
                Kind kind=Kind(draw(3));
                if(kind==Kind::edge && r.e.empty()) kind=Kind::field;
                int id=kind==Kind::offset?0:draw(kind==Kind::field?n:int(r.e.size()));
                I value=tiny || draw(3)?small():(draw(2)?limit:-limit);
                d.push_back({kind,id,value});
            }
            r.apply(d);
            auto expected=r.reference();
            auto score=m.update(d);
            require(score==m.value() && score==r.eval(expected));
            if(tiny) {require(score==r.brute()); ++exhaustive;}
            else ++large;
            for(int x=0;x<n;++x) require(m.spin(x)==expected[x]);
            if(!j || j%4==1 || j==25) {
                auto z=m.solution();
                require(z==expected);
                z[0]*=-1;
                require(m.solution()==expected);
            }
        }
    }
    std::cout<<exhaustive<<" enumerated, "<<large<<" larger DP checks passed\n";
}
