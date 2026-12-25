// Local byte codecs for trusted encoder output. No external input parser.
#include <array>
#include <algorithm>
#include <cstdint>
#include <queue>
#include <vector>
#include <stdexcept>
#include <utility>
using byte = uint8_t;
using U = uint32_t;
using Bytes = std::vector<byte>;
struct Output {
    Bytes out;
    int pos=0;
    void put(int b) {
        if(pos==0) out.push_back(0);
        out.back()|=byte((b&1)<<(7-pos));
        pos=(pos+1)&7;
    }
};
struct Input {
    const byte* p;
    int n;
    int bit=0;
    int get() {
        int i=bit++;
        return i<8*n ? (p[i/8]>>(7-i%8))&1 : 0;
    }
};

// Adaptive arithmetic coding. Context is the prefix within the current byte.
template<bool read> Bytes arithmetic(const byte* src, int n, int symbols) {
    U lo=0,hi=~U(0),val=0;
    const U half=1u<<31,quarter=1u<<30;
    U a[256]={},b[256]={};
    Output out;
    Input in{src,n};
    if(read) for(int i=0;i<32;i++) val=2*val+in.get();
    int pending=0;
    auto emit=[&](int v) {
        out.put(v);
        for(;pending>0;pending--) out.put(1-v);
    };
    for(int i=0;i<symbols;i++) {
        int ctx=1;
        for(int j=7;j>=0;j--) {
            U cut=lo+((uint64_t(hi)-lo+1)*(a[ctx]+1))/(a[ctx]+b[ctx]+2)-1;
            int v = read ? int(val>cut) : int((src[i]>>j)&1);
            if(v) {lo=cut+1;b[ctx]++;} else {hi=cut;a[ctx]++;}
            ctx=2*ctx+v;
            for(;;) {
                if((hi^lo)<half) {
                    if(!read) emit(lo>>31);
                } else if(lo>=quarter && hi<3*quarter) {
                    if(!read) ++pending;
                    lo-=quarter;hi-=quarter;val-=quarter;
                } else break;
                lo=2*lo; hi=2*hi+1;
                if(read) val=2*val+in.get();
            }
        }
        if(read) out.out.push_back(byte(ctx));
    }
    if(!read) { ++pending;emit(lo>=quarter); }
    return out.out;
}

struct Huff {
    int left[512]={},right[512]={},used=256;
    U code[256]={},bits[256]={};
    Output out;
    void write(int id,U path=0,U depth=0) {
        if(depth>31) throw std::runtime_error("tree depth");
        out.put(id<256);
        if(id<256) {
            for(int i=7;i>=0;--i) out.put(id>>i);
            code[id]=path;bits[id]=depth;
        } else {
            write(left[id],2*path,depth+1);
            write(right[id],2*path+1,depth+1);
        }
    }
    int parse(Input &in,int depth=0) {
        if(depth>31) throw std::runtime_error("tree depth");
        if(in.get()) {
            int v=0;
            for(int i=0;i<8;++i) v=2*v+in.get();
            return v;
        }
        if(used>=512) throw std::runtime_error("tree size");
        int id=used++;
        left[id]=parse(in,depth+1);
        right[id]=parse(in,depth+1);
        return id;
    }
    Bytes encode(const byte* src,int n) {
        int freq[256]={};
        for(int i=0;i<n;i++) freq[src[i]]++;
        using Item=std::pair<int,int>;
        std::priority_queue<Item,std::vector<Item>,std::greater<Item>> heap;
        for(int i=0;i<256;i++) if(freq[i]) heap.emplace(freq[i],i);
        while(heap.size()>1) {
            Item a=heap.top();heap.pop();
            Item b=heap.top();heap.pop();
            left[used]=a.second;right[used]=b.second;
            heap.emplace(a.first+b.first,used++);
        }
        write(heap.top().second);
        for(int i=0;i<n;i++) {
            int id=src[i];
            for(int j=int(bits[id])-1;j>=0;j--) out.put(code[id]>>j);
        }
        return out.out;
    }
    Bytes decode(const byte* src,int n,int size) {
        Input in{src,n};
        int root=parse(in);
        for(int i=0;i<size;++i) {
            int v=root;
            while(v>=256) v=in.get()?right[v]:left[v];
            out.out.push_back(byte(v));
        }
        return out.out;
    }
};

Bytes runs(const byte* p,int n,int size) {
    Bytes a;
    for(int i=0;i<n;) {
        if(size) {
            byte v=p[i++];
            int count=(v&127)+1;
            if(i+((v&128)?1:count)>n || int(a.size())+count>size) throw std::runtime_error("run");
            if(v&128) a.insert(a.end(),count,p[i++]);
            else {a.insert(a.end(),p+i,p+i+count); i+=count;}
        } else {
            int j=i+1;
            while(j<n && j<i+128 && p[j]==p[i]) ++j;
            if(j-i>=3) {
                a.push_back(128+j-i-1); a.push_back(p[i]);
            } else {
                j=i+1;
                while(j<n && j<i+128 && !(j+2<n && p[j]==p[j+1] && p[j]==p[j+2])) ++j;
                a.push_back(j-i-1);a.insert(a.end(),p+i,p+j);
            }
            i=j;
        }
    }
    return a;
}

extern "C" int convert(int mode,const byte* src,int n,byte* dst,int capacity,int size) {
    try {
        if(n<=0 || size<0 || n>65535 || size>65535) return -1;
        Bytes a;
        if(mode==0) a=runs(src,n,size);
        else if(mode==1) a=size?Huff().decode(src,n,size):Huff().encode(src,n);
        else a=size?arithmetic<true>(src,n,size):arithmetic<false>(src,n,n);
        if((int)a.size()>capacity || (size && (int)a.size()!=size)) return -1;
        std::copy(a.begin(),a.end(),dst);
        return int(a.size());
    } catch(...) {return -1;}
}
