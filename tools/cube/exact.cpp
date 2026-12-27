// Signed integer cut. Vertex 0 is the symmetry anchor. Caller validates matrix.
#include <algorithm>
#include <cstdint>
#include <cstdlib>
using I = int64_t;
using B = uint8_t;
constexpr int N=30, K=6;
struct Limit {};
struct Solver {
    int n, cap, used=0;
    const I *w;
    B *tree;
    I best=0, field[N]={}, favorable[N+1]={}, radius[N]={}, inside[1<<K]={};
    unsigned answer=0;
    int &fuel;
    I edge(int i,int j) const {return w[i*n+j];}
    void emit(B b) {
        if(used==cap || --fuel<0) throw Limit{};
        tree[used++]=b;
    }
    void save(I score,unsigned bits) {
        if(score>best){best=score;answer=bits;}
    }
    void visit(int k,I base,unsigned bits) {
        // base = value at zero completion. field is the change from
        // crossing fixed vertices alone. Positive residual edges are free.
        I bound=base+favorable[k];
        for(int i=k;i<n;i++) bound+=std::max<I>(0,field[i]);
        if(bound<=best){emit(0);return;}
        if(n-k<=K) {
            emit(1);
            int count=1<<(n-k);
            if((fuel-=count)<0) throw Limit{};
            I sum=base;
            unsigned mask=0;
            for(int a=0;a<count;a++){
                if(a){
                    int j=__builtin_ctz(unsigned(a));
                    mask^=1u<<j;
                    sum+=(mask>>j&1)?field[k+j]:-field[k+j];
                }
                save(sum+inside[mask],bits|(mask<<k));
            }
            return;
        }
        int first=field[k]>0;
        bool force=std::abs(field[k])>radius[k];
        emit(B(2+first+2*force));
        for(int pass=0;pass<(force?1:2);pass++){
            int b=first^pass;
            I shift=b*field[k];
            for(int j=k+1;j<n;j++){
                I c=edge(k,j);
                field[j]+=b?-c:c;
                shift+=b*c;
            }
            visit(k+1,base+shift,bits|(unsigned(b)<<k));
            for(int j=k+1;j<n;j++) field[j]-=b?-edge(k,j):edge(k,j);
        }
    }
    void run() {
        for(int i=n-1;i>=1;i--){
            favorable[i]=favorable[i+1];
            field[i]=edge(0,i);
            for(int j=i+1;j<n;j++){
                favorable[i]+=std::max<I>(0,edge(i,j));
                radius[i]+=std::abs(edge(i,j));
            }
        }
        int start=std::max(1,n-K);
        for(int a=0;a<(1<<(n-start));a++)
            for(int i=start;i<n;i++) for(int j=i+1;j<n;j++)
                if(((a>>(i-start))^(a>>(j-start)))&1) inside[a]+=edge(i,j);
        visit(1,0,0);
    }
};

// Replay does not use the solver's incremental state, order decisions,
// Gray counters or leaf tables. Reconstruct each prefix directly.
struct Check {
    int n,len,pos=0;
    const I *w;
    const B *tree;
    I target;
    int &fuel;
    bool visit(int k,unsigned bits) {
        if(pos>=len || --fuel<0) return false;
        int op=tree[pos++];
        I value=0, unary[N][2]={}, free=0, influence=0;
        for(int i=0;i<n;i++) for(int j=0;j<i;j++){
            I c=w[i*n+j];
            if(i<k) value+=c*(((bits>>i)^(bits>>j))&1);
            else if(j<k) unary[i][1-((bits>>j)&1)]+=c;
            else {
                free+=std::max<I>(0,c);
                if(j==k) influence+=std::abs(c);
            }
        }
        if(op==0){
            for(int i=k;i<n;i++) value+=std::max(unary[i][0],unary[i][1]);
            return value+free<=target;
        }
        if(n-k<=K){
            int count=1<<(n-k);
            if(op!=1 || (fuel-=count)<0) return false;
            for(int a=0;a<count;a++){
                I score=value;
                for(int i=k;i<n;i++){
                    int b=(a>>(i-k))&1;
                    score+=unary[i][b];
                    for(int j=k;j<i;j++) score+=w[i*n+j]*(b^((a>>(j-k))&1));
                }
                if(score>target)return false;
            }
            return true;
        }
        if(op<2 || op>5)return false;
        int b=op&1;
        if(op>=4 && unary[k][b]-unary[k][1-b]<=influence)return false;
        return visit(k+1,bits|(unsigned(b)<<k)) &&
            (op>=4 || visit(k+1,bits|(unsigned(1-b)<<k)));
    }
};

extern "C" int produce(int n,const I*w,B*tree,int cap,int*fuel,unsigned*answer){
    if(n<2 || n>N || cap<1)return -1;
    Solver s{n,cap,0,w,tree,0,{},{},{},{},0,*fuel};
    try{s.run();}catch(Limit&){return -1;}
    *answer=s.answer;
    return s.used;
}
extern "C" int check(int n,const I*w,const B*tree,int len,int*fuel,I target){
    if(n<2 || n>N || len<1)return 0;
    Check c{n,len,0,w,tree,target,*fuel};
    return c.visit(1,0) && c.pos==len;
}
