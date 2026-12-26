// Build a small conditioning set and linearize the residual paths.
// Each disconnected chain starts with a zero link, so a single scan suffices.
#include <Python.h>
#include <algorithm>
#include <cstdint>
#include <vector>
using namespace std;

struct Row {
  int to[2], weight[2], count = 0;
};
extern "C" Py_EXPORTED_SYMBOL int sprint_plan(
    int n, int m, const int *i, const int *j, const double *w, int *centers,
    int *order, int *adj, double *field, double *links, int *ends,
    double *inside, int *sizes) try {
  vector<int> degree(n), id(n, -1);
  for (int e=0; e<m; ++e) {
    if (i[e]==j[e] || !w[e]) continue;
    ++degree[i[e]];
    ++degree[j[e]];
  }
  int h=0;
  for (int u=0; u<n; ++u) if (degree[u]>4) {
    if (h==30) return 0;
    centers[h++]=u;
  }
  // A hub-free degree-three forest can also be conditioned cheaply.
  if (!h) {
    for (int u=0; u<n; ++u) if (degree[u]>2) {
      if (h==30) return 0;
      centers[h++]=u;
    }
  }
  sort(centers, centers+h, [&](int a,int b){
    return degree[a]!=degree[b] ? degree[a]>degree[b] : a<b;
  });
  for (int k=0;k<h;++k) id[centers[k]]=k;
  vector<Row> row(n);
  for (int e=0;e<m;++e) {
    int a=i[e], b=j[e];
    if (a==b || !w[e] || id[a]>=0 || id[b]>=0) continue;
    for (int u : {a,b}) {
      auto &r=row[u];
      if (r.count==2) return 0;
      r.to[r.count]=u==a ? b : a;
      r.weight[r.count++]=int(w[e]);
    }
  }
  vector<int> pos(n,-1);
  int len=0;
  auto walk=[&](int u) {
    int z=0;
    while (true) {
      pos[u]=len; order[len]=u; links[len++]=z;
      const auto &r=row[u];
      int k=0;
      while (k<r.count && (pos[r.to[k]]>=0 || id[r.to[k]]>=0)) ++k;
      if (k==r.count) break;
      z=r.weight[k]; u=r.to[k];
    }
  };
  for(int a=0;a<n;++a)
    if(id[a]<0 && pos[a]<0 && row[a].count<2) walk(a);
  // Remaining components are cycles. Pin one vertex per cycle.
  for(int a=0;a<n;++a) if(id[a]<0 && pos[a]<0) {
    if(h==30) return 0;
    id[a]=h; centers[h++]=a;
    walk(row[a].to[0]);
  }
  int internal=0;
  fill(degree.begin(),degree.end(),0);
  for(int e=0;e<m;++e) {
    int a=i[e], b=j[e];
    if(a==b || !w[e]) continue;
    if(id[a]<0) swap(a,b);
    if(id[a]<0) continue;
    if(id[b]>=0) {
      ends[2*internal]=id[a]; ends[2*internal+1]=id[b];
      inside[internal++]=w[e];
    } else {
      if(degree[b]==4) return 0;
      int k=4*pos[b]+degree[b]++;
      adj[k]=id[a]; field[k]=w[e];
    }
  }
  sizes[0]=h; sizes[1]=len; sizes[2]=internal;
  return 1;
} catch (...) { return -1; }

// The caller bounds total absolute integer weight below 2^29.
// Scan multiple assignments in lockstep, then backtrack just the winner.
extern "C" Py_EXPORTED_SYMBOL int sprint_scan(
    int n, int m, int count, const int *adj,const double *field,
    const double *links,const int *ends,const double *inside,
    const int *code,int *scores, unsigned char *bits) try {
  vector<int> zero(count), one(count), bias(count);
  for(int v=0;v<n;++v) {
    int sum=0;
    fill(bias.begin(),bias.end(),0);
    for(int e=4*v;e<4*v+4;++e) if(field[e]) {
      int w=int(field[e]), shift=adj[e];
      sum+=w;
      for(int k=0;k<count;++k) bias[k]+=((code[k]>>shift)&1)*w;
    }
    int z=int(links[v]);
    for(int k=0;k<count;++k) {
      int a=zero[k], b=one[k];
      zero[k]=max(a,b+z)+bias[k];
      one[k]=max(b,a+z)+sum-bias[k];
    }
  }
  for(int k=0;k<count;++k) scores[k]=max(zero[k],one[k]);
  for(int e=0;e<m;++e) {
    int a=ends[2*e],b=ends[2*e+1],w=int(inside[e]);
    for(int k=0;k<count;++k) scores[k]+=(((code[k]>>a)^(code[k]>>b))&1)*w;
  }
  int pick=int(max_element(scores,scores+count)-scores);
  int a=0,b=0;
  for(int v=0;v<n;++v) {
    int z=int(links[v]);
    bits[v]=(b+z>a) | ((b>a+z)<<1);
    int x=max(a,b+z), y=max(b,a+z);
    for(int e=4*v;e<4*v+4;++e) {
      if((code[pick]>>adj[e])&1) x+=int(field[e]); else y+=int(field[e]);
    }
    a=x; b=y;
  }
  int bit=b>a;
  for(int v=n-1;v>=0;--v) {
    int prev=(bits[v]>>bit)&1;
    bits[v]=bit; bit=prev;
  }
  return pick;
} catch (...) { return -1; }

static PyModuleDef module={PyModuleDef_HEAD_INIT,"_sprint",nullptr,-1,nullptr};
PyMODINIT_FUNC PyInit__sprint(){return PyModule_Create(&module);}
