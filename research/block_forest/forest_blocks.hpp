// SPDX-License-Identifier: MIT
// Copyright (c) 2026 TorchIsing contributors
#pragma once
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>
#include <utility>

namespace block_forest {
using I = std::int64_t;
using Spins = std::vector<std::int8_t>;
struct Edge { int u,v; I weight; };
enum class Kind { field, edge, offset };
struct Set { Kind kind; int id; I value; };
enum class Goal { max, min };

// Fixed simple support must be a forest. Edge IDs index the original rows.
class Model {
    using Bits = std::uint64_t;
    static constexpr int K=64;
    struct Node {
        I H,J; // H omits internal child messages in a contracted path
        int parent,slot; // slot = block*K + distance from lower endpoint
    };
    struct Block {
        I score[2][2]; // [outside parent][bottom spin], excludes bottom H
        Bits path[2][2]; // bottom at bit 0, top at bit 63
        Bits answer[2];
        I constant,field;
        int base,above,stride;
        bool indexed;
    };
    std::vector<Node> nodes;
    std::vector<Block> blocks;
    std::vector<I> fields,weights;
    std::vector<int> child,units;
    I total,offset;
    int sign;
    bool direct=false;

    // Allocated on the first request for a complete witness. Unit numbers
    // increase down the quotient forest. Changes can only dirty later units.
    struct Witness {
        Spins z;
        std::vector<int> head,next,id;
        std::vector<Bits> dirty;
        void mark(int i) {dirty[i/64]|=Bits(1)<<(i%64);}
        void write(int x,int s) {
            if(z[x]==s) return;
            z[x]=std::int8_t(s);
            for(int i=head[x];i>=0;i=next[i]) mark(i);
        }
    } cache;
    int key(int unit) const {return unit<0?blocks[~unit].base:unit;}
    void prepare_witness() {
        Witness w;
        w.z.resize(nodes.size());
        w.head.resize(nodes.size(),-1);
        w.next.resize(units.size(),-1);
        w.id.resize(nodes.size());
        w.dirty.resize((units.size()+63)/64);
        for(int i=0;i<int(units.size());++i) {
            int u=units[i],p=u<0?blocks[~u].above:nodes[u].parent;
            w.id[key(u)]=i;
            w.mark(i);
            if(p>=0) {w.next[i]=w.head[p]; w.head[p]=i;}
        }
        cache=std::move(w);
    }
    void materialize(int u) {
        if(u>=0) {
            const Node& a=nodes[u];
            bool p=a.parent>=0 && cache.z[a.parent]>0;
            cache.write(u,a.H+(p?a.J:-a.J)>0?1:-1);
        } else {
            const Block& b=blocks[~u];
            Bits bits=b.answer[b.above>=0 && cache.z[b.above]>0];
            int y=b.base;
            for(int j=0;j<K;++j) {
                cache.write(y,(bits&1)?1:-1);
                bits>>=1;
                y=b.stride?y+b.stride:nodes[y].parent;
            }
        }
    }

    static I absval(I x) {return x<0?-x:x;}
    static I constant(const Node& a) {return std::max(absval(a.H),absval(a.J));}
    static I message(const Node& a) {
        I m=std::min(absval(a.H),absval(a.J));
        return (a.H<0)!=(a.J<0)?-m:m;
    }
    static void check(I x) {
        constexpr I limit=I(1)<<38;
        if(x < -limit || x>limit) throw std::out_of_range("coefficient");
    }
    void vertex(int x) const {
        if(x<0 || std::size_t(x)>=nodes.size()) throw std::out_of_range("vertex");
    }
    // Try increasing parent-before-child order. Empty order means identity.
    std::vector<int> orient(const std::vector<Edge>& edges) {
        int n=int(nodes.size());
        // A row keyed by its child already supplies orientation and IDs.
        if(edges.size()==nodes.size()-1) {
            int x=1;
            for(auto e:edges) {
                int y=std::min(e.u,e.v);
                if(std::max(e.u,e.v)!=x || y<0 || y==x) break;
                check(e.weight);
                nodes[x].parent=y;
                nodes[x++].J=sign*e.weight;
            }
            if(x==n) { direct=true; return {}; }
            for(auto& a:nodes) {a.parent=-1; a.J=0;}
        }
        bool ordered=true;
        for(auto e:edges) {
            vertex(e.u); vertex(e.v); check(e.weight);
            if(e.u==e.v) continue;
            auto& p=nodes[std::max(e.u,e.v)].parent;
            int q=std::min(e.u,e.v);
            if(p>=0 && p!=q) ordered=false;
            p=q;
        }
        std::vector<int> order;
        if(!ordered) {
            for(auto& a:nodes) a.parent=-2;
            std::vector<int> ptr(n+1);
            for(auto e:edges) if(e.u!=e.v) {++ptr[e.u+1];++ptr[e.v+1];}
            for(int i=1;i<=n;++i) ptr[i]+=ptr[i-1];
            std::vector<int> adj(ptr.back()),pos=ptr;
            for(auto e:edges) if(e.u!=e.v) {
                adj[pos[e.u]++]=e.v; adj[pos[e.v]++]=e.u;
            }
            order.reserve(n);
            for(int i=0;i<n;++i) if(nodes[i].parent==-2) {
                nodes[i].parent=-1;
                auto k=order.size();
                order.push_back(i);
                for(;k<order.size();++k) {
                    int x=order[k];
                    for(int j=ptr[x];j<ptr[x+1];++j) {
                        int y=adj[j];
                        if(nodes[y].parent==-2) {
                            nodes[y].parent=x;
                            order.push_back(y);
                        }
                    }
                }
            }
        }
        weights.reserve(edges.size()); child.reserve(edges.size());
        for(auto e:edges) {
            I w=sign*e.weight;
            weights.push_back(w);
            if(e.u==e.v) {total+=w; child.push_back(-1); continue;}
            int x=nodes[e.u].parent==e.v?e.u:e.v;
            if(nodes[x].parent!=(x==e.u?e.v:e.u)) throw std::invalid_argument("cycle");
            nodes[x].J+=w;
            child.push_back(x);
        }
        return order;
    }
    // Build just the current two responses. A second endpoint is
    // necessary only if a change enters through the bottom field.
    void refresh(Block& b) {
        Bits lo=0,hi=0;
        I shift=0,field=0;
        int x=b.base;
        for(int j=0;j<K;++j) {
            const auto& a=nodes[x];
            Node t{a.H+field,a.J,0,0};
            Bits next_lo=t.H>t.J ? hi|(Bits(1)<<j) : lo;
            hi=t.H>-t.J ? hi|(Bits(1)<<j) : lo;
            lo=next_lo;
            shift+=constant(t);
            field=message(t);
            x=a.parent;
        }
        b.answer[0]=lo; b.answer[1]=hi;
        b.constant=shift; b.field=field;
        b.indexed=false;
    }
    // Fix the bottom spin and propagate both choices up the path.
    void compile(Block& b) {
        b.indexed=true;
        const auto& bottom=nodes[b.base];
        I field[2]={-bottom.J,bottom.J}, shift[2]={};
        Bits lo[2]={0,1},hi[2]={0,1};
        int x=bottom.parent;
        for(int j=1;j<K;++j) {
            const Node& a=nodes[x];
            for(int s=0;s<2;++s) {
                Node t{a.H+field[s],a.J,0,0};
                Bits next_lo=t.H>t.J ? hi[s]|(Bits(1)<<j) : lo[s];
                hi[s]=t.H>-t.J ? hi[s]|(Bits(1)<<j) : lo[s];
                lo[s]=next_lo;
                shift[s]+=constant(t);
                field[s]=message(t);
            }
            x=a.parent;
        }
        for(int s=0;s<2;++s) {
            b.score[0][s]=shift[s]-field[s]; b.score[1][s]=shift[s]+field[s];
            b.path[0][s]=lo[s]; b.path[1][s]=hi[s];
        }
    }
    void select(Block& b) {
        I h=nodes[b.base].H, best[2];
        for(int p=0;p<2;++p) {
            I m=b.score[p][0]-h, a=b.score[p][1]+h;
            best[p]=std::max(m,a);
            bool plus=a>m || (a==m && b.path[p][1]<b.path[p][0]);
            b.answer[p]=b.path[p][plus];
        }
        b.constant=(best[1]+best[0])/2;
        b.field=(best[1]-best[0])/2;
    }
    void build(const std::vector<int>& order) {
        int n=int(nodes.size());
        constexpr int width=1<<20; // enough for every permitted vertex ID
        blocks.reserve(n/K);
        // Before a node is visited, -1 means no suffix, 0 prefers joining
        // an existing block over a leaf, and -1-length*width-base stores
        // the best unfinished child suffix. Only processed nodes have
        // final slots. Their parent is necessarily still pending.
        for(int k=n-1;k>=0;--k) {
            int x=order.empty()?k:order[k];
            int r=-1-nodes[x].slot;
            int length=r<0?1:r/width+1, base=r>0? r%width:x;
            int p=nodes[x].parent;
            nodes[x].slot=-1;
            if(length==K) {
                int first=int(blocks.size())*K;
                int stride=nodes[base].parent-base;
                for(int i=0,y=base;i<K;++i,y=nodes[y].parent) {
                    nodes[y].slot=first+i;
                    if(y!=base+i*stride) stride=0;
                }
                // Prefer a direct junction over a single pending leaf.
                if(p>=0 && (-1-nodes[p].slot)/width<=1) nodes[p].slot=0;
                blocks.emplace_back();
                blocks.back().base=base;
                blocks.back().stride=stride;
                blocks.back().above=p;
            } else if(p>=0 && (nodes[p].slot!=0 || length>1) && (-1-nodes[p].slot)/width<=length) {
                nodes[p].slot=-1-(length*width+base);
            }
        }
        units.reserve(n-(K-1)*blocks.size());
        for(int k=n-1;k>=0;--k) {
            int x=order.empty()?k:order[k];
            const Node& a=nodes[x];
            int p=a.parent;
            if(a.slot<0) {
                units.push_back(x);
                total+=constant(a);
                if(p>=0) nodes[p].H+=message(a);
            } else if(a.slot%K==K-1) {
                auto& b=blocks[a.slot/K];
                units.push_back(~(a.slot/K));
                compile(b);
                select(b);
                total+=b.constant;
                if(p>=0) nodes[p].H+=b.field;
            }
        }
        std::reverse(units.begin(),units.end());
    }
    void change(int x,I dh,I dj) {
        do {
            auto& a=nodes[x];
            if(a.slot<0) {
                const I oldH=a.H,oldJ=a.J;
                I c=constant(a), f=message(a);
                a.H+=dh; a.J+=dj;
                if(!cache.z.empty() &&
                   ((oldH>oldJ)!=(a.H>a.J) || (oldH>-oldJ)!=(a.H>-a.J)))
                    cache.mark(cache.id[x]);
                total+=constant(a)-c;
                dh=message(a)-f;
                x=a.parent;
            } else {
                auto& b=blocks[a.slot/K];
                Bits lo=b.answer[0],hi=b.answer[1];
                I c=b.constant, f=b.field;
                a.H+=dh; a.J+=dj;
                if(dj || x!=b.base) refresh(b);
                else {
                    if(!b.indexed) compile(b);
                    select(b);
                }
                if(!cache.z.empty() && (lo!=b.answer[0] || hi!=b.answer[1]))
                    cache.mark(cache.id[b.base]);
                total+=b.constant-c;
                dh=b.field-f;
                x=b.above;
            }
            dj=0;
        } while(x>=0 && dh);
    }
public:
    Model(const std::vector<I>& h,const std::vector<Edge>& edges,
          I bias=0,Goal goal=Goal::max):sign(goal==Goal::max?1:-1) {
        if(h.empty() || h.size()>1000000 || edges.size()>2000000)
            throw std::length_error("forest size");
        if(goal!=Goal::max && goal!=Goal::min) throw std::invalid_argument("goal");
        check(bias); total=offset=sign*bias;
        fields.reserve(h.size()); nodes.reserve(h.size());
        for(I f:h) {
            check(f);
            fields.push_back(sign*f);
            nodes.push_back({sign*f,0,-1,-1});
        }
        build(orient(edges));
    }
    I value() const {return sign*total;}
    I update(const std::vector<Set>& edits) {
        if(nodes.empty()) throw std::logic_error("empty model");
        if(edits.size()>4096) throw std::length_error("batch");
        for(auto e:edits) {
            check(e.value);
            switch(e.kind) {
                case Kind::field: vertex(e.id); break;
                case Kind::edge:
                    if(e.id<0 || std::size_t(e.id)>=(direct?nodes.size()-1:weights.size())) throw std::out_of_range("edge");
                    break;
                case Kind::offset:
                    if(e.id) throw std::out_of_range("offset id");
                    break;
                default: throw std::invalid_argument("kind");
            }
        }
        for(auto e:edits) {
            I y=sign*e.value;
            if(direct && e.kind==Kind::edge) {
                I d=y-nodes[e.id+1].J;
                if(d) change(e.id+1,0,d);
                continue;
            }
            I& old=e.kind==Kind::field?fields[e.id]:(e.kind==Kind::edge?weights[e.id]:offset);
            I d=y-old;
            if(!d) continue;
            old=y;
            int x=e.kind==Kind::field?e.id:(e.kind==Kind::edge?child[e.id]:-1);
            if(x<0) total+=d;
            else if(e.kind==Kind::edge) change(x,0,d);
            else change(x,d,0);
        }
        return value();
    }
    int spin(int x) const {
        vertex(x);
        int lo=-1,hi=1;
        while(x>=0 && lo!=hi) {
            const auto& a=nodes[x];
            bool u,v;
            if(a.slot<0) {
                u=a.H>a.J; v=a.H>-a.J;
                x=a.parent;
            } else {
                const auto& b=blocks[a.slot/K];
                u=(b.answer[0]>>(a.slot%K))&1;
                v=(b.answer[1]>>(a.slot%K))&1;
                x=b.above;
            }
            int temp=u?hi:lo;
            hi=v?hi:lo; lo=temp;
        }
        return lo;
    }
    // Owned snapshot. The internal cache is independent of returned copies.
    Spins solution() {
        if(nodes.empty()) throw std::logic_error("empty model");
        if(cache.z.empty()) prepare_witness();
        for(std::size_t k=0;k<cache.dirty.size();++k) {
            auto& word=cache.dirty[k];
            while(word) {
#if defined(__GNUC__) || defined(__clang__)
                int j=__builtin_ctzll(word);
#else
                int j=0;
                Bits bits=word;
                while(!(bits&1)) {++j; bits>>=1;}
#endif
                word&=word-1;
                materialize(units[k*64+j]);
            }
        }
        return cache.z;
    }
};
} // namespace block_forest
