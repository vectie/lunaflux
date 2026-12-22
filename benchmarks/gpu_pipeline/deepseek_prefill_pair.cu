// Compare the exact deployed and candidate AOT symbols, without a model
// reload. Only the CUDA Driver API is needed. Never run during a serving trial.
#include <cuda.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include <cstdint>
#include <initializer_list>
#define CHECK(call) do {auto e=(call);if(e!=CUDA_SUCCESS){const char *s=nullptr;cuGetErrorString(e,&s);fprintf(stderr,"%s %d: %s\n",#call,__LINE__,s);exit(1);}} while(0)
using P=CUdeviceptr;
struct Job {
  const char *name;
  int x,y,z,threads;
  std::vector<P> args;
  void run(CUfunction f) {
    void *a[12];
    for(size_t i=0;i<args.size();i++)a[i]=&args[i];
    CHECK(cuLaunchKernel(f,x,y,z,threads,1,1,0,nullptr,a,nullptr));
  }
};
static std::vector<P> pool;
P alloc(size_t n, unsigned init=0){
  P p; CHECK(cuMemAlloc(&p,n)); pool.push_back(p);
  CHECK(cuMemsetD32(p,init,n/4));return p;
}
template<class T> void put(P p,const std::vector<T>& a){
  CHECK(cuMemcpyHtoD(p,a.data(),a.size()*sizeof(T)));
}
static unsigned seed=431;
unsigned random_word(){seed=1664525u*seed+1013904223u;return seed;}
void randomize(P p,size_t bytes,unsigned mask,unsigned bias){
  std::vector<unsigned> a(bytes/4);
  for(auto& x:a)x=(random_word()&mask)|bias;
  put(p,a);
}
CUmodule image[2];
int repeats;
void compare(Job jobs[2],P dst,size_t bytes,P query=0,P original=0,int stripe=0,bool e4=false){
  double aa=0,ab=0,bb=0;
  std::vector<unsigned> ref(bytes/4),test(bytes/4);
  std::vector<float> ms[2];
  CUevent start,end;
  CHECK(cuEventCreate(&start,0));CHECK(cuEventCreate(&end,0));
  CUfunction fn[2];
  for(int i=0;i<2;i++)CHECK(cuModuleGetFunction(&fn[i],image[i],jobs[i].name));
  for(int it=0;it<=repeats;it++){
    for(int j=0;j<2;j++){
      int i=(it+j)&1;
      if(query)CHECK(cuMemcpyDtoD(query,original,512*65536));
      CHECK(cuMemsetD32(dst,0xa5a5a5a5,bytes/4));
      CHECK(cuEventRecord(start,nullptr));
      jobs[i].run(fn[i]);
      CHECK(cuEventRecord(end,nullptr));CHECK(cuEventSynchronize(end));
      float time;CHECK(cuEventElapsedTime(&time,start,end));
      if(it)ms[i].push_back(time);
      if(!it || it==repeats){
        auto& a=(!it && !i)?ref:test;
        CHECK(cuMemcpyDtoH(a.data(),dst,bytes));
        if(e4 && i){
          if(it!=repeats)continue;
          // Rank zero only writes the first half of each BF16 output row.
          auto bf=[](unsigned w,int s){
            unsigned bits=(w>>s)<<16;
            float x;
            std::memcpy(&x,&bits,sizeof x);
            return double(x);
          };
          for(size_t k=0;k<a.size();k++)if(k%16384<8192){
            for(int shift:{0,16}){
              auto x=bf(ref[k],shift),y=bf(a[k],shift);
              aa+=x*x;ab+=x*y;bb+=y*y;
            }
          }
          if(!std::isfinite(aa+ab+bb)||aa<=0||bb<=0)exit(7);
        }else if(a!=ref){
          auto p=std::mismatch(ref.begin(),ref.end(),a.begin()).first-ref.begin();
          fprintf(stderr,"%s mismatch word=%zu %08x vs %08x\n",jobs[i].name,size_t(p),ref[p],a[p]);
          exit(2);
        }
      }
    }
  }
  for(auto& a:ms)std::sort(a.begin(),a.end());
  if(e4)printf("%s -> %s %.5f -> %.5f ms relative_l2=%.7f cosine=%.7f\n",
    jobs[0].name,jobs[1].name,ms[0][repeats/2],ms[1][repeats/2],
    std::sqrt(std::max(0.0,aa-2*ab+bb)/aa),ab/std::sqrt(aa*bb));
  else printf("%s %dx%dx%d %.5f -> %.5f ms exact %zu bytes stripe=%d\n",
    jobs[0].name,jobs[0].x,jobs[0].y,jobs[0].z,ms[0][repeats/2],ms[1][repeats/2],bytes,stripe);
  CHECK(cuEventDestroy(start));CHECK(cuEventDestroy(end));
}
int main(int argc,char** argv){
  bool sparse=argc==5 && std::string(argv[4])=="sparse";
  bool quad=argc==5 && std::string(argv[4])=="quad";
  if(argc!=4 && !sparse && !quad)return 1;
  repeats=atoi(argv[3]);if(repeats<1)return 1;
  CHECK(cuInit(0));CUdevice dev;CHECK(cuDeviceGet(&dev,0));CUcontext ctx;
  CHECK(cuDevicePrimaryCtxRetain(&ctx,dev));CHECK(cuCtxSetCurrent(ctx));
  for(int i=0;i<2;i++)CHECK(cuModuleLoad(&image[i],argv[1+i]));
  if(sparse){
    constexpr int rows=32,cap=540672;
    P tok=alloc(rows*16),q=alloc(rows*8192),iw=alloc(rows*64,0x3f003f00);
    P keys=alloc(76800*256),score=alloc(rows*cap*4),out=alloc(rows*2048);
    P list=alloc(rows*8192),maxima=alloc(rows*(cap/8)*4);
    randomize(q,rows*8192,0x81ff81ff,0x3e003e00);
    randomize(keys,76800*256,0x81ff81ff,0x3e003e00);
    std::vector<int> t(4*rows),blocks(rows*2048);
    for(int i=0;i<rows*2048;++i)blocks[i]=2047-i%2048;
    for(int pos:{512,16377,32763,74836}){
      for(int r=0;r<rows;r++){t[4*r+1]=pos+r;t[4*r+2]=1;}
      put(tok,t);
      for(int z:{1,2}){
        put(list,blocks);
        Job a={"index_score",1024,rows,z,256,{tok,q,iw,keys,list,score}};
        Job scores[]={a,a};
        scores[1].name="index_score_four"; scores[1].x=256;
        compare(scores,score,rows*cap*4,0,0,pos);
        Job b={"pick_keys",1,rows,z,256,{tok,score,list,out}};
        Job picks[]={b,b};
        compare(picks,out,rows*2048,0,0,pos);
        CHECK(cuMemsetD32(score,0,rows*cap));
        compare(picks,out,rows*2048,0,0,pos);
      }
      if(pos>16384){
        randomize(maxima,rows*(cap/8)*4,0x8000000f,0x3f000000);
        Job c={"pick_blocks",1,rows,1,256,{tok,maxima,list}};
        Job selection[]={c,c};compare(selection,list,rows*8192,0,0,pos);
      }
    }
    for(auto p:pool)CHECK(cuMemFree(p));
    for(auto mod:image)CHECK(cuModuleUnload(mod));
    CHECK(cuDevicePrimaryCtxRelease(dev));
    return 0;
  }
  constexpr int R=512;
  P tok=alloc(R*16),x=alloc(R*65536),q=alloc(R*65536),y=alloc(R*65536);
  P win=alloc(1024*1024),cache=alloc(9216*1024),sel=alloc(R*2048),sink=alloc(256);
  for(auto p:{x,win,cache}) randomize(p,p==win?1024*1024:p==cache?9216*1024:R*65536,0x81ff81ff,0x3e003e00);
  std::vector<int> ids(R*512),t(4*R);
  for(int i=0;i<R*512;i++)ids[i]=(i*127)%512;
  put(sel,ids);
  for(int pos:{0,512,4096,8192}){
    for(int r=0;r<R;r++){t[4*r]=(pos==512?2:1)<<20;t[4*r+1]=pos+r;t[4*r+2]=pos==4096?2:1;t[4*r+3]=R;}
    put(tok,t);
    Job a={"attend_prefill_u4",64,R,1,256,{tok,q,win,cache,sink,sel,y}};
    Job jobs[]={a,a};
    if(quad){
      jobs[0].x=16;jobs[0].name="attend_prefill_pair";
      jobs[1].x=8;jobs[1].name="attend_prefill_quad";
    } else if(std::string(argv[1])!=argv[2]){
      jobs[1].x=16;jobs[1].name="attend_prefill_pair";
    }
    compare(jobs,y,R*65536,q,x,pos);
  }
  P score=alloc(32*540672*4),iq=alloc(R*8192),iw=alloc(R*64,0x3f003f00);
  randomize(iq,R*8192,0x81ff81ff,0x3e003e00);
  for(int pos:{1024,4096,8192}){
    for(int r=0;r<32;r++){t[4*r+1]=pos+r;t[4*r+2]=1;}
    put(tok,t);
    Job a={"index_score",256,32,1,256,{tok,iq,iw,cache,sel,score}};
    Job jobs[]={a,a};
    if(quad)jobs[0].name="index_score_four";
    if(quad||std::string(argv[1])!=argv[2])jobs[1].name="index_score_four";
    compare(jobs,score,32*540672*4,0,0,pos);
    Job b={"pick_keys",1,32,1,256,{tok,score,sel,y}};
    Job picks[]={b,b};compare(picks,y,32*2048);
  }
  P pair=alloc(32),wm=alloc(32*3*384),w=alloc(32<<20),ix=alloc(4096);
  randomize(w,32<<20,0xffffffff,0);
  randomize(x,R*65536,0x83ff83ff,0x34003400);
  CHECK(cuMemsetD32(w+(31<<20),0x38003800,32768));
  std::vector<long long> m(4*3*384);
  for(int i=0;i<3*384;i++){m[4*i+2]=31<<20;m[4*i+3]=6;}
  put(wm,m);
  Job d={"mat_tp_32_hb10",128,R/32,1,128,{w,wm,ix,x,y,pair}};
  Job dense[]={d,d};
  compare(dense,y,R*65536);
  if(quad){
    dense[1].name="mat_tp_32_e4_hb10";
    compare(dense,y,R*65536,0,0,0,true);
  }
  P eid=alloc(480*4,~0u),meta=alloc(480*4),slots=alloc(6*R*4);
  P hx=alloc(14*R*5120*2),out=alloc(R*7*5120*2);
  randomize(hx,14*R*5120*2,0x83ff83ff,0x34003400);
  std::vector<int> e(480,-1),c(480),p(R*6);
  for(int i=0;i<R*6;i++)p[i]=(i*71)%(R*6);
  for(int j=0;j<128;j++){e[j]=j;c[j]=((j<32?j*(j+1)/2:528+(j-32)*23)<<6)|(j<32?j+1:23);}
  put(eid,e);put(meta,c);put(slots,p);
  for(int z:{2,1}){
    Job a={"mat_moe_prefill_hb6",z==2?9:40,480,z,128,{w,wm,eid,meta,slots,hx,out,pair}};
    Job jobs[]={a,a};
    compare(jobs,out,R*7*5120*2);
  }
  if(quad){
    // The two schedulers can choose a different order inside each tile.
    // Check the prefix sums exactly, then verify every member only once.
    P route=alloc(4096*6*4),jobs=alloc(1152*4),desc=alloc(1152*4);
    P members=alloc(4096*6*4);
    for(int rows:{7,512,1024,2048,4096}){
      int size=rows*6,bound=std::min(size,384+size/32);
      std::vector<int> routes(size),counts(384),seen(size),js(bound),ds(bound),picks(size);
      for(int i=0;i<size;++i){
        routes[i]=(i%6==0?0:1+((i*71+i/6)%383));
        counts[routes[i]]++;
      }
      t[3]=rows;put(tok,t);put(route,routes);
      Job a={"group_experts_prefill",1,1,1,256,{route,jobs,desc,members,tok}};
      Job pair_jobs[]={a,a};
      compare(pair_jobs,jobs,bound*4,0,0,rows);
      CHECK(cuMemcpyDtoH(js.data(),jobs,bound*4));
      CHECK(cuMemcpyDtoH(ds.data(),desc,bound*4));
      CHECK(cuMemcpyDtoH(picks.data(),members,size*4));
      int base=0,j=0;
      for(int expert=0;expert<384;++expert){
        for(int r=0;r<counts[expert];r+=32){
          int count=std::min(32,counts[expert]-r);
          if(j>=bound||js[j]!=expert||ds[j]!=((base<<6)|count))return 3;
          for(int k=0;k<count;++k){
            int id=picks[base++];
            if(id<0||id>=size||routes[id]!=expert||seen[id]++)return 4;
          }
          ++j;
        }
      }
      if(base!=size)return 5;
      for(;j<bound;++j)if(js[j]!=-1)return 6;
    }
  }
  for(auto p:pool)CHECK(cuMemFree(p));
  for(auto mod:image)CHECK(cuModuleUnload(mod));
  CHECK(cuDevicePrimaryCtxRelease(dev));
}
