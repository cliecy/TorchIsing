// Shared by the CPU and Metal kernels. Each worker owns one replica.
const int batch=p/R;
x+=p*N;
z+=p*K;
ids+=p*S;
u+=p*S;
REAL score=0, best=0;
int end=0, accepted=0;
for(int t=0;t<S;++t){
    const int i=ids[t], h=batch*N+i;
    const REAL bit=x[i], d=1-2*bit;
    const GLOBAL REAL *v=a+h*K;
    REAL field=w[h];
    if(low){
        REAL dot=0;
        for(int j=0;j<K;++j) dot+=v[j]*(z[j]-bit*v[j]);
        field+=dot;
    }else{
        field=2*z[i]+field*d;
    }
    const REAL gain=sign*d*field;
    if(gain>=0 || u[t]<EXP(gain/temp[t])){
        x[i]=1-bit;
        for(int j=0;j<K;++j) z[j]+=d*v[j];
        ++accepted;
        score+=gain;
        if(score>best){best=score;end=t+1;}
    }else ids[t]=-1;
}
counts[p]=accepted;
for(int t=S-1;t>=end;--t){
    int i=ids[t];
    if(i>=0) x[i]=1-x[i];
}
