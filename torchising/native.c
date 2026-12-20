#define REAL float
#include <Python.h>
#include <math.h>
#define GLOBAL
#define EXP expf
#if defined(_WIN32)
__declspec(dllexport)
#endif
void anneal(float *X,float *Z,const float *a,const float *w,int *I,
            const float *U,const float *temp,int *counts,
            int N,int K,int R,int S,int sign,int low,int workers){
    for(int p=0;p<workers;++p){
        float *x=X,*z=Z;
        int *ids=I;
        const float *u=U;
        #include "loop.h"
    }
}
#undef REAL
#undef EXP
#define REAL double
#define EXP exp
#if defined(_WIN32)
__declspec(dllexport)
#endif
void anneal64(double *X,double *Z,const double *a,const double *w,int *I,
            const double *U,const double *temp,int *counts,
            int N,int K,int R,int S,int sign,int low,int workers){
    for(int p=0;p<workers;++p){
        double *x=X,*z=Z;
        int *ids=I;
        const double *u=U;
        #include "loop.h"
    }
}
static struct PyModuleDef mod={PyModuleDef_HEAD_INIT,"_native",NULL,-1,NULL};
PyMODINIT_FUNC PyInit__native(void){return PyModule_Create(&mod);}
