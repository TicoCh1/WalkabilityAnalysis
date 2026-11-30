// Same format-2 residual symbols, row-major extras and independent block-ordered rANS.
#include "context_rans.cpp"
#include <array>
#include <memory>
struct ContextPackScratch {
    std::vector<uint8_t> ordered,encoded;
    std::vector<uint32_t> extras;
};
struct ContextFieldPacker {
    std::vector<double> radius,prediction,edges;
    std::unique_ptr<Model> model;
    explicit ContextFieldPacker(const char* path) {
        std::ifstream f(path,std::ios::binary);uint32_t h[2];read(f,h,2);
        if(h[0]!=0x31464352||h[1]<2||h[1]>1024)throw std::runtime_error("Codec config");
        radius.resize(h[1]);prediction.resize(h[1]);edges.resize(255);
        read(f,radius.data(),radius.size());read(f,prediction.data(),prediction.size());read(f,edges.data(),edges.size());
        std::vector<uint16_t> freq(257*256);read(f,freq.data(),freq.size());model=std::make_unique<Model>(freq.data(),false);
    }
    double predict(double r) const {
        auto it=std::upper_bound(radius.begin(),radius.end(),r);
        if(it==radius.begin())return prediction.front();if(it==radius.end())return prediction.back();
        size_t k=it-radius.begin();return prediction[k-1]+(r-radius[k-1])*(prediction[k]-prediction[k-1])/(radius[k]-radius[k-1]);
    }
    static void put(std::vector<uint8_t>& out,uint32_t v){for(int j=0;j<4;++j)out.push_back(uint8_t(v>>(j*8)));}
    std::vector<uint8_t> pack(const std::vector<double>& values,const std::vector<U>& local,
                             const Origin& o,ContextPackScratch& scratch) const {
        int left=int(std::floor(o.x/10))-150,bottom=int(std::floor(o.y/10))-150;
        std::array<uint32_t,361> counts{},cursor{};uint32_t finite=0;
        for(U pos:local)counts[((pos/300)/16)*19+(pos%300)/16]++;
        for(int j=1;j<361;++j)cursor[j]=cursor[j-1]+counts[j-1];
        auto& ordered=scratch.ordered;auto& encoded=scratch.encoded;auto& extras=scratch.extras;
        ordered.resize(local.size());encoded.resize(local.size()*2+16);extras.clear();
        for(size_t j=0;j<local.size();++j){
            int y=int(local[j]/300),x=int(local[j]%300);U b=U((y/16)*19+x/16);double t=values[local[j]];uint8_t code=255;
            if(std::isfinite(t)){
                finite++;double p=predict(std::hypot((left+x+.5)*10-o.x,(bottom+y+.5)*10-o.y)),delta=t-p;
                if(std::abs(delta)>3600+1e-9){
                    if(t<0||t>double(UINT32_MAX)-1)throw std::runtime_error("Time overflow");
                    code=254;extras.push_back(uint32_t(std::nearbyint(t)));
                }else code=uint8_t(std::clamp(int(std::upper_bound(edges.begin(),edges.end(),delta)-edges.begin())-1,0,253));
            }
            ordered[cursor[b]++]=code;
        }
        uint32_t n=uint32_t(local.size());int64_t len=context_encode(model.get(),ordered.data(),n,&n,1,encoded.data(),encoded.size());
        if(len<0)throw std::runtime_error("ANS encode failed");
        std::vector<uint8_t> result;result.reserve(28+extras.size()*4+size_t(len));
        put(result,o.pad);put(result,uint32_t(left));put(result,uint32_t(bottom));put(result,n);put(result,finite);
        put(result,uint32_t(extras.size()));put(result,uint32_t(len));for(auto v:extras)put(result,v);
        result.insert(result.end(),encoded.begin(),encoded.begin()+len);return result;
    }
};
