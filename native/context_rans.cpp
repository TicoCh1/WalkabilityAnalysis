// Experimental static first-order byte rANS. Each origin resets its probability
// context, while one ANS state spans a complete independently decodable frame.
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>
#include <new>

constexpr uint32_t PREC = 15, TOTAL = 1u << PREC, LOWER = 1u << 23;
struct Model {
    std::vector<uint32_t> freq, start;
    std::vector<uint64_t> reciprocal;
    std::vector<uint8_t> symbol;
    explicit Model(const uint16_t* f,bool decoder=true) : freq(257*256), start(257*256), reciprocal(257*256), symbol(decoder?257*TOTAL:0) {
        for (uint32_t c=0;c<257;++c) {
            uint32_t sum=0;
            for (uint32_t s=0;s<256;++s) {
                uint32_t v=f[c*256+s];
                if (!v || sum+v>TOTAL) throw 1;
                freq[c*256+s]=v;start[c*256+s]=sum;
                reciprocal[c*256+s]=((uint64_t(1)<<32)+v-1)/v;
                if(decoder)std::fill(symbol.begin()+c*TOTAL+sum,symbol.begin()+c*TOTAL+sum+v,uint8_t(s));sum+=v;
            }
            if(sum!=TOTAL)throw 1;
        }
    }
};
#define API extern "C" __declspec(dllexport)
API void* context_create(const uint16_t* f) {try{return new Model(f);}catch(...){return nullptr;}}
API void context_destroy(void* p) {delete static_cast<Model*>(p);}
API int64_t context_encode(void* p,const uint8_t* src,uint64_t n,const uint32_t* lens,
                          uint32_t count,uint8_t* dst,uint64_t capacity) {
    try {
        if(!p||capacity<4)return -1;auto& m=*static_cast<Model*>(p);
        uint64_t total=0;for(uint32_t k=0;k<count;++k)total+=lens[k];if(total!=n)return -2;
        uint64_t cursor=capacity;uint32_t x=LOWER;uint64_t end=n;
        for(uint32_t k=count;k>0;--k) {
            uint64_t begin=end-lens[k-1];
            for(uint64_t j=end;j>begin;--j) {
                uint32_t s=src[j-1],c=j-1==begin?256:src[j-2],idx=c*256+s;
                uint32_t f=m.freq[idx],start=m.start[idx],limit=((LOWER>>PREC)<<8)*f;
                while(x>=limit){if(cursor<=4)return -3;dst[--cursor]=uint8_t(x);x>>=8;}
                // ceil(2^32/f) gives floor(x/f) or one above it; correction is exact.
                uint32_t q=uint32_t((uint64_t(x)*m.reciprocal[idx])>>32);
                if(uint64_t(q)*f>x)--q;
                x=(q<<PREC)+(x-q*f)+start;
            }end=begin;
        }
        uint64_t bytes=capacity-cursor;
        std::memmove(dst+4,dst+cursor,size_t(bytes));
        for(unsigned j=0;j<4;++j)dst[j]=uint8_t(x>>(8*j));
        return int64_t(bytes+4);
    } catch(...) {return -4;}
}
API int64_t context_decode(void* p,const uint8_t* src,uint64_t size,const uint32_t* lens,
                          uint32_t count,uint8_t* dst,uint64_t capacity) {
    if(!p||size<4)return -1;auto& m=*static_cast<Model*>(p);
    uint64_t total=0;for(uint32_t k=0;k<count;++k)total+=lens[k];if(total>capacity)return -2;
    uint32_t x=uint32_t(src[0])|(uint32_t(src[1])<<8)|(uint32_t(src[2])<<16)|(uint32_t(src[3])<<24);
    if(x<LOWER)return -3;
    uint64_t pos=4,out=0;
    for(uint32_t k=0;k<count;++k) {
        uint32_t c=256;
        for(uint32_t j=0;j<lens[k];++j) {
            uint32_t slot=x&(TOTAL-1),s=m.symbol[c*TOTAL+slot],idx=c*256+s;
            dst[out++]=uint8_t(s);x=m.freq[idx]*(x>>PREC)+slot-m.start[idx];
            while(x<LOWER){if(pos==size)return -4;x=(x<<8)|src[pos++];}c=s;
        }
    }
    return pos==size&&x==LOWER?int64_t(out):-5;
}
