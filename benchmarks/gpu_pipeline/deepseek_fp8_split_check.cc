// Host-only AArch64 driver for an existing sm_121a AOT artifact.
// No runtime compiler, service or model files required.
#include <cuda.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cstdint>
#include <initializer_list>
using H = uint16_t;
template<class T> using V = std::vector<T>;
#define CUDA(expr) do { CUresult r=(expr); if(r!=CUDA_SUCCESS){ std::fprintf(stderr,"%s: %d\n",#expr,(int)r);std::exit(1); } } while(0)
static H bf(float x){uint32_t u;std::memcpy(&u,&x,4);return (u+0x7fff+((u>>16)&1))>>16;}
static float fp(H x){uint32_t u=uint32_t(x)<<16;float y;std::memcpy(&y,&u,4);return y;}
struct Buffer {
  CUdeviceptr p;
  explicit Buffer(size_t bytes){CUDA(cuMemAlloc(&p,bytes));CUDA(cuMemsetD8(p,0,bytes));}
  template<class T> explicit Buffer(const V<T>& v):Buffer(v.size()*sizeof(T)){put(v);}
  template<class T> void put(const V<T>& v){CUDA(cuMemcpyHtoD(p,v.data(),v.size()*sizeof(T)));}
  template<class T> void get(V<T>& v){CUDA(cuMemcpyDtoH(v.data(),p,v.size()*sizeof(T)));}
  Buffer(const Buffer&)=delete;
  Buffer& operator=(const Buffer&)=delete;
  ~Buffer(){CUDA(cuMemFree(p));}
};
static void launch(CUmodule m,const char* name,int x,int y,int z,int block,std::initializer_list<Buffer*> args){
  CUfunction f;CUDA(cuModuleGetFunction(&f,m,name));
  V<void*> av;for(auto a:args)av.push_back(&a->p);
  CUDA(cuLaunchKernel(f,x,y,z,block,1,1,0,0,av.data(),nullptr));
  CUDA(cuCtxSynchronize());
}
// Power-of-two scales make every reference logit exactly representable.
static int markov(CUmodule m){
  constexpr int words=64640,shortlist=4040;
  V<int> ids{2,4,1,3,0}, sel(4*shortlist);
  V<H> w2(words*256), emb(5*256), expected(5*words), got(5*words);
  auto coeff=[](int w,int i){return (i==((w*37+1)&255))?((w&1)?-1:1):0;};
  for(int w=0;w<words;++w)for(int i=0;i<256;++i){
    int s=coeff(w,i);
    int p=(w>>5)*8192+((i>>3)*32+(w&31))*8+(i&7);
    w2[p]=s?H((s<0?0x8000:0)|((12+(w%7))<<10)):0;
  }
  for(int i=0;i<5*256;++i)emb[i]=bf(float((i*71)%251-125)/128);
  for(int r=0;r<5;++r)for(int j=0;j<(r?shortlist:words);++j){
    int w=r?((j*17+r*137)%words):j;
    if(r)sel[(r-1)*shortlist+j]=w;
    int i=(w*37+1)&255;
    expected[r*words+w]=bf(std::ldexp(fp(emb[256*ids[r]+i])*coeff(w,i),w%7-3));
  }
  Buffer a(w2), b(words*256), c(words*4), d(ids), e(emb), f(got), h(sel);
  launch(m,"pack_markov_fp8",words,1,1,256,{&a,&b,&c});
  for(int r=0;r<5;++r){
    char name[]="markov_bias_fp8_0";name[sizeof(name)-2]+=(char)r;
    launch(m,name,r?64:253,1,1,r?64:256,{&d,&e,&b,&c,&f,&h});
  }
  f.get(got);
  int errors=0;
  for(size_t i=0;i<got.size();++i)errors+=fp(got[i])!=fp(expected[i]);
  std::printf("Markov entries=%zu mismatches=%d\n",got.size(),errors);
  return errors!=0;
}
static int attention(CUmodule m){
  constexpr int rows=6;
  // Empty splits, the window boundary, pooled and indexed keys, both TP halves.
  V<int> desc{1<<20,0,0,0, 2<<20,127,0,0, 1<<20,128,4,0, 2<<20,1023,2,0,
              1<<20,4095,2,0, 2<<20,524287,4,0};
  V<int> sel(rows*512); for(size_t j=0;j<sel.size();++j)sel[j]=(j*41+1)%512;
  V<H> q(rows*32768),w(1024*512),p(512*512),ref(q.size()),got(q.size());
  uint32_t seed=1009;
  for(auto v:{&q,&w,&p})for(auto& x:*v){
    seed=seed*1664525u+1013904223u; x=bf((int(seed>>16)-32768)/32768.f);
  }
  V<float> sink(64);for(int j=0;j<64;++j)sink[j]=j*0.05f-1.5f;
  Buffer t(desc),x(q),a(w),b(p),s(sink),i(sel),r(ref),z(rows*4*32*514*4),y(got);
  launch(m,"attend_decode_quad",8,rows,1,256,{&t,&x,&a,&b,&s,&i,&r});
  r.get(ref);
  for(int parts:{2,4}){
    x.put(q);
    launch(m,"attend_decode_splitkv",8*parts,rows,1,256,{&t,&x,&a,&b,&i,&z});
    launch(m,"attend_decode_splitkv_merge",8,rows,parts,256,{&t,&s,&z,&y});
    y.get(got);
    int diff=0;float worst=0;double err=0,mag=0;
    for(size_t j=0;j<ref.size();++j){
      float d=std::abs(fp(ref[j])-fp(got[j]));
      if(!std::isfinite(d))return 1;
      diff+=d!=0;worst=std::fmax(worst,d);err+=d*d;mag+=fp(ref[j])*fp(ref[j]);
    }
    std::printf("split=%d diff=%d max_abs=%g rel_L2=%g\n",parts,diff,worst,std::sqrt(err/mag));
    if(mag==0 || worst>0.0078125f || err>0.000025*mag)return 1;
  }
  return 0;
}
// One six-row target attention pass per mode at long positions. One rank,
// 2 local, 18 ratio-two and 20 ratio-one layers, with a compact pool of
// preselected keys. Excludes the indexer and the rest of the transformer.
static int long_positions(CUmodule m){
  constexpr int rows=6, stride=32768;
  V<int> sel(rows*512);
  V<H> q(rows*stride),w(1024*512),p(16384*512),o(q.size());
  V<float> sink(64,0.1f);
  uint32_t seed=1337;
  for(auto v:{&q,&w,&p})for(auto& value:*v){
    seed=seed*1664525u+1013904223u; value=bf((int(seed>>16)-32768)/32768.f);
  }
  Buffer x(q),a(w),b(p),s(sink),i(sel),z(rows*4*32*514*4),y(o);
  Buffer local(rows*16),two(rows*16),one(rows*16);
  CUevent begin,end;CUDA(cuEventCreate(&begin,0));CUDA(cuEventCreate(&end,0));
  CUfunction plain,part,merge;
  CUDA(cuModuleGetFunction(&plain,m,"attend_decode_quad"));
  CUDA(cuModuleGetFunction(&part,m,"attend_decode_splitkv"));
  CUDA(cuModuleGetFunction(&merge,m,"attend_decode_splitkv_merge"));
  const int order[3][3]={{1,2,4},{2,4,1},{4,1,2}};
  int ix=0;
  for(int len:{32768,131072,524288}){
    for(int ratio=0;ratio<=2;++ratio){
      V<int> desc;
      for(int j=0;j<rows;++j)desc.insert(desc.end(),{1<<20,len-rows+j,ratio,0});
      (ratio==2?two:ratio==1?one:local).put(desc);
    }
    for(size_t j=0;j<sel.size();++j)sel[j]=(j*251+len/32)%16384;
    i.put(sel);
    for(int parts:order[ix]){
      float elapsed=0;
      for(int l=0;l<40;++l){
        Buffer& t=l<2?local:l<20?two:one;
        void* args[]={&t.p,&x.p,&a.p,&b.p,&s.p,&i.p,&y.p};
        void* split_args[]={&t.p,&x.p,&a.p,&b.p,&i.p,&z.p};
        void* merge_args[]={&t.p,&s.p,&z.p,&y.p};
        x.put(q);
        CUDA(cuEventRecord(begin,0));
        if(parts==1){
          CUDA(cuLaunchKernel(plain,8,rows,1,256,1,1,0,0,args,nullptr));
        }else{
          CUDA(cuLaunchKernel(part,8*parts,rows,1,256,1,1,0,0,split_args,nullptr));
          CUDA(cuLaunchKernel(merge,8,rows,parts,256,1,1,0,0,merge_args,nullptr));
        }
        CUDA(cuEventRecord(end,0));CUDA(cuEventSynchronize(end));
        float ms;CUDA(cuEventElapsedTime(&ms,begin,end));elapsed+=ms;
      }
      std::printf("length=%d parts=%d attention_ms=%.6f\n",len,parts,elapsed);
    }
    ++ix;
  }
  CUDA(cuEventDestroy(begin));CUDA(cuEventDestroy(end));
  return 0;
}
int main(int argc,char** argv){
  if(argc!=2 && (argc!=3 || std::strcmp(argv[2],"positions")))return 2;
  CUdevice d;CUcontext ctx;CUmodule m;
  CUDA(cuInit(0));CUDA(cuDeviceGet(&d,0));CUDA(cuDevicePrimaryCtxRetain(&ctx,d));
  CUDA(cuCtxSetCurrent(ctx));CUDA(cuModuleLoad(&m,argv[1]));
  int status=argc==3?long_positions(m):(markov(m)|attention(m));
  CUDA(cuModuleUnload(m));CUDA(cuCtxSetCurrent(nullptr));CUDA(cuDevicePrimaryCtxRelease(d));
  return status;
}
