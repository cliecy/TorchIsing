// SPDX-License-Identifier: MIT
#pragma once
#include <cstdint>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <limits>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

namespace coldfm {
inline void require(bool b,const char* msg) {if(!b) throw std::runtime_error(msg);}
// Binary32 magnitude M * 2^(max(E,1)-150). Squares in units of 2^-298.
// At most 64 terms, sum <= 2^324.
inline bool exact_norm_ok(const float* v,int k) {
    std::uint64_t words[6]{};
    auto accumulate=[&](int i,std::uint64_t a) {
        while(a) {
            require(i<6,"norm overflow");
            words[i]+=a;
            a=words[i++]<a;
        }
    };
    for(int j=0;j<k;++j) {
        std::uint32_t u;
        std::memcpy(&u,v+j,4);
        u&=0x7fffffff;
        if(u>0x44800000) return false; // also NaN and infinity
        unsigned e=u>>23;
        std::uint64_t m=(u&0x7fffff)|(e?0x800000:0);
        unsigned bit=e?2*(e-1):0, shift=bit%64;
        accumulate(bit/64,(m*m)<<shift);
        if(shift) accumulate(bit/64+1,(m*m)>>(64-shift));
    }
    constexpr std::uint64_t cap=std::uint64_t(1)<<62; // bit 318
    if(words[4]!=cap) return words[4]<cap && !words[5];
    return !(words[0]|words[1]|words[2]|words[3]|words[5]);
}
inline double checked_norm(const float* v,int k) {
    double d=0;
    #pragma omp simd reduction(+:d)
    for(int j=0;j<k;j++) d+=double(v[j])*v[j];
    // Products exact in binary64. At most 64 nonnegative additions,
    // relative error < 8e-15. The fast acceptance margin exceeds 9e-13.
    require(d<1048576.-1e-6 || exact_norm_ok(v,k),"invalid vector norm");
    return d;
}
struct File {
    const char *base;
    size_t size;
    File(const File&)=delete;
    File& operator=(const File&)=delete;
    explicit File(const char *path) {
        static_assert(sizeof(float)==4 && sizeof(double)==8 &&
                      std::numeric_limits<float>::is_iec559 && std::numeric_limits<double>::is_iec559);
        std::uint32_t one=1;
        require(*reinterpret_cast<char*>(&one)==1,"need little endian");
        int f=open(path,O_RDONLY|O_NONBLOCK);
        require(f>=0,"open input");
        struct stat s{};
        if(fstat(f,&s) || !S_ISREG(s.st_mode) || s.st_size<16 || s.st_size>600000000) {
            close(f); throw std::runtime_error("file size or type");
        }
        size=s.st_size;
        base=static_cast<const char*>(mmap(nullptr,size,PROT_READ,MAP_PRIVATE,f,0));
        close(f); require(base!=MAP_FAILED,"map input");
    }
    ~File(){munmap(const_cast<char*>(base),size);}
};
struct Data:File {
    int b,n,k;
    const double* offset;
    const float *w,*v;
    explicit Data(const char* path):File(path) {
        std::uint32_t dims[3]; std::memcpy(dims,base+4,12);
        require(!std::memcmp(base,"FMB1",4) && dims[0] && dims[0]<=32 && dims[1] &&
                dims[1]<=1048576 && dims[2] && dims[2]<=64,"invalid header");
        b=dims[0]; n=dims[1]; k=dims[2];
        require(size_t(b)*n*k<=67108864 && size==16+8*b+size_t(4)*b*n*(k+1),"invalid size");
        offset=reinterpret_cast<const double*>(base+16);
        w=reinterpret_cast<const float*>(base+16+8*b);
        v=w+b*n;
    }
};
}
