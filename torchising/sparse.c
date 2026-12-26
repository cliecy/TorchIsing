#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

// SplitMix64 for independent, reproducible proposal streams.
static inline uint64_t draw(uint64_t *state) {
    uint64_t z = (*state += UINT64_C(0x9e3779b97f4a7c15));
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    return z ^ (z >> 31);
}
typedef struct { int to; double weight; } Edge;
static inline void flip(int i, uint8_t *x, double *h, const int *ptr, const Edge *adj) {
    double change = 1 - 2*x[i];
    x[i] ^= 1;
    for (int p=ptr[i]; p<ptr[i+1]; p++)
        h[adj[p].to] += change * adj[p].weight;
}


// For zero-field Ising objectives, a consistent parity assignment optimizes
// every bond at once. Only certify exactly representable bounded integers.
static int consistent(int n,int m,const double *b,const int *ptr,const Edge *adj,
                      int sign,int *queue,uint8_t *x) {
    for(int i=0;i<n;i++){
        if(fabs(b[i])>1e9 || trunc(b[i])!=b[i])return 0;
        double field=2*sign*b[i],bound=fabs(field);
        for(int k=ptr[i];k<ptr[i+1];k++){
            double w=adj[k].weight;
            if(trunc(w)!=w || (bound+=fabs(w))>0x1p52)return 0;
            field+=w;
        }
        if(field!=0)return 0;
    }
    memset(x,2,n);
    for(int root=0;root<n;root++){
        if(x[root]!=2)continue;
        int head=0,tail=0;
        queue[tail++]=root;x[root]=0;
        while(head<tail){
            int u=queue[head++];
            for(int k=ptr[u];k<ptr[u+1];k++){
                if(!adj[k].weight)continue;
                int j=adj[k].to,bit=x[u]^(adj[k].weight<0);
                if(x[j]==2){x[j]=bit;queue[tail++]=j;}
                else if(x[j]!=bit)return 0;
            }
        }
    }
    return 1;
}

#if defined(_WIN32)
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

// Fill zeroed ptr[n+1] and adj[2m] with the signed adjacency lists.
EXPORT void sparse_csr(int n,int m,int sign,const int *from,const int *to,
                       const double *v,int *ptr,Edge *adj) {
    for(int p=0;p<m;p++){ptr[from[p]+1]++;ptr[to[p]+1]++;}
    for(int i=0;i<n;i++)ptr[i+1]+=ptr[i];
    // Filling advances each start to the next one. Shift them back afterwards.
    for(int p=0;p<m;p++){
        int i=from[p],j=to[p];
        adj[ptr[i]++]=(Edge){j,sign*v[p]};
        adj[ptr[j]++]=(Edge){i,sign*v[p]};
    }
    memmove(ptr+1,ptr,(size_t)n*sizeof(int));
    ptr[0]=0;
}

// The problem arrays are read only, so concurrent calls may share them.
EXPORT int sparse_sa(int n,int m,int replicas,int sweeps,int sign,int pairs,uint64_t seed,
              const int *from,const int *to,const double *v,const double *b,
              const int *ptr,const Edge *adj,uint8_t *answers,double *energies,
              int64_t *stats) {
    int *cursor=malloc((size_t)n*sizeof(int));
    double *h=malloc((size_t)n*sizeof(double));
    uint8_t *x=malloc((size_t)n);
    int status=-1;
    if(!cursor || !h || !x) goto cleanup;
    double sumsq=0;
    for(int p=0;p<m;p++)sumsq+=v[p]*v[p];
    int hybrid=pairs==3;
    if(hybrid && consistent(n,m,b,ptr,adj,sign,cursor,x)){
        double val=0;
        for(int i=0;i<n;i++)val+=x[i]*b[i];
        for(int p=0;p<m;p++)val+=x[from[p]]*x[to[p]]*v[p];
        for(int r=0;r<replicas;r++){
            memcpy(answers+(size_t)n*r,x,n);energies[r]=val;
        }
        stats[2]=1;status=0;goto cleanup;
    }
    if(hybrid)pairs=2;
    double scale=sqrt(0.5*sumsq/n);
    for(int r=0;r<replicas;r++){
        uint64_t rng=draw(&seed);
        uint8_t *best=answers+(size_t)n*r;
        double score=0;
        for(int i=0;i<n;i++){
            x[i]=draw(&rng)>>63;
            h[i]=sign*b[i];
            score+=x[i]*h[i];
        }
        for(int p=0;p<m;p++){
            int i=from[p],j=to[p];
            double w=sign*v[p];
            h[i]+=x[j]*w; h[j]+=x[i]*w;
            score+=x[i]*x[j]*w;
        }
        if(pairs==2){
            for(int i=0;i<n;i++)cursor[i]=i;
            for(int i=n-1;i>0;i--){
                int j=draw(&rng)%(i+1),tmp=cursor[i];
                cursor[i]=cursor[j];cursor[j]=tmp;
            }
        }
        double high=score;
        memcpy(best,x,n);
        for(int t=0;t<sweeps;t++){
            double f=(double)t/sweeps;
            double temp=scale*fmax(0.,0.72-f);
            if(pairs==2)temp=scale*fmax(0.,0.48-0.54*f);
            if(pairs && t>=sweeps-2)temp=0;
            double cache[33];
            unsigned int seen=0;
            int i=draw(&rng)%n;
            for(int k=0;k<n;k++){
                if(pairs==2)i=cursor[k];
                double gain=(1-2*x[i])*h[i];
                int accept=gain>0;
                if(!accept && temp>0){
                    if(gain==0)accept=1;
                    else {
                        double u=(draw(&rng)>>11)*0x1.0p-53;
                        if(hybrid && n>=512 && gain>=-32 && gain<=-1 && gain==trunc(gain)){
                            int g=(int)(-gain);
                            unsigned int mask=1u<<(g-1);
                            if(!(seen&mask)){cache[g]=exp(gain/temp);seen|=mask;}
                            accept=u<cache[g];
                        }else accept=u<exp(gain/temp);
                    }
                }
                if(accept){
                    flip(i,x,h,ptr,adj);
                    score+=gain;
                    stats[0]++;
                }
                if(++i==n)i=0;
            }
            if(pairs && t>=sweeps-4 && t+1<sweeps){
                // Evaluate a neighboring pair with the interaction counted once.
                for(int p=0;p<m;p++){
                    int a=from[p],c=to[p];
                    int da=1-2*x[a],dc=1-2*x[c];
                    double gain=da*h[a]+dc*h[c]+da*dc*sign*v[p];
                    if(gain>0){
                        flip(a,x,h,ptr,adj);flip(c,x,h,ptr,adj);
                        score+=gain;
                        stats[1]++;
                    }
                }
            }
            if(score>high){ high=score; memcpy(best,x,n); }
        }
        double exact=0;
        for(int i=0;i<n;i++)exact+=best[i]*b[i];
        for(int p=0;p<m;p++)exact+=best[from[p]]*best[to[p]]*v[p];
        energies[r]=exact;
    }
    if(hybrid && n<=512 && n>=4){
        // Intensify only the best restart. Tabu forbids immediate reversals
        // except for a move that sets a new incumbent.
        int r=0;
        for(int k=1;k<replicas;k++)if(sign*energies[k]>sign*energies[r])r=k;
        uint8_t *best=answers+(size_t)n*r;
        memcpy(x,best,n);
        for(int i=0;i<n;i++){
            cursor[i]=0;
            h[i]=sign*b[i];
            for(int p=ptr[i];p<ptr[i+1];p++)h[i]+=adj[p].weight*x[adj[p].to];
        }
        double high=sign*energies[r],score=high;
        int tenure=1+(int)sqrt(n);
        for(int t=0;t<n;t++){
            int k=-1;double delta=-INFINITY;
            for(int i=0;i<n;i++){
                double d=(1-2*x[i])*h[i];
                if(d>delta && (cursor[i]<=t || score+d>high)){delta=d;k=i;}
            }
            if(k<0)break;
            cursor[k]=t+tenure;
            flip(k,x,h,ptr,adj);score+=delta;stats[3]++;
            if(score>high){
                double exact=0;
                for(int i=0;i<n;i++)exact+=x[i]*b[i];
                for(int p=0;p<m;p++)exact+=x[from[p]]*x[to[p]]*v[p];
                score=sign*exact;
                if(score>high){high=score;energies[r]=exact;memcpy(best,x,n);}
            }
        }
    }
    status=0;
cleanup:
    free(cursor);free(h);free(x);
    return status;
}
