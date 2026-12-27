// SPDX-License-Identifier: MIT
// Little-endian example. One row, three variables, two factors.
#include <cstdint>
#include <cstdio>
int main(){
    const std::uint32_t dims[]={1,3,2};
    const double bias=1.25;
    const float w[]={-2,1,-1};
    const float v[]={1,0, 1,1, -1,1};
    FILE* f=std::fopen("example.fmb","wbx");
    if(!f) return 1;
    bool ok=std::fwrite("FMB1",1,4,f)==4 && std::fwrite(dims,4,3,f)==3 &&
            std::fwrite(&bias,8,1,f)==1 && std::fwrite(w,4,3,f)==3 &&
            std::fwrite(v,4,6,f)==6;
    return std::fclose(f) || !ok;
}
