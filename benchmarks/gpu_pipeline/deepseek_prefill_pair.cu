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
static constexpr int position_capacity=655360;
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
void compare(Job jobs[2],P dst,size_t bytes,P query=0,P original=0,int stripe=0,bool e4=false,size_t restore=512*65536){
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
      if(query)CHECK(cuMemcpyDtoD(query,original,restore));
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
// Time both full projection chains. Packing belongs to startup, and
// the untimed BF16 output must match even on a partial last CTA.
void packed_projection(int rows,int k,int n,int planes,int rank,int hb){
  int width=n==32768?n/2:n,active=planes==8?4:1;
  int size=k*n*hb/16, pitch=size+(k+n)*2;
  P w=alloc(pitch*planes), m=alloc(32*planes), pair=alloc(32),t=alloc(16);
  randomize(w,planes*pitch,~0u,0);
  std::vector<long long> desc;
  for(int z=0;z<planes;z++){
    int start=z*pitch;
    desc.insert(desc.end(),{start,start+size,start+size+2*k,hb});
    CHECK(cuMemsetD32(w+start+size,0x38003800,(k+n)/2));
  }
  put(m,desc);put(t,std::vector<int>{(rank+1)<<20,0,1,rows});
  put(pair,std::vector<long long>{0,0,0,rank});
  int padded=((rows+31)/32)*32;
  P x=alloc(padded*k*planes*2),hx=alloc(padded*k*planes*2);
  int bytes=padded*n*planes*2;
  P y=alloc(bytes),a=alloc(k*width*active),b=alloc(padded*k*active);
  randomize(x,padded*k*planes*2,0x807f807f,0x3f003f00);
  auto name=std::string("prefill_pack_")+std::to_string(hb);
  auto orig=std::string(n==32768||planes==8?"mat_tp_32_e4_hb":"mat_32_e4_hb")+std::to_string(hb);
  Job pack={name.c_str(),width/128,k/32,active,256,{w,m,a,pair}};
  Job quant[2]={{"transform_h",k/128,rows,planes,128,{w,m,t,x,hx,t}},
                {"transform_e4",k/128,rows,active,128,{w,m,x,b,pair}}};
  Job gemm[2]={{orig.c_str(),width/128,padded/32,planes,128,{w,m,t,hx,y,pair}},
               {"prefill_gemm",width/128,(rows+127)/128,active,256,{w,m,a,b,y,pair,t}}};
  if(planes==1 && n!=32768)gemm[0].args.pop_back();
  CUfunction pre,f[2],g[2];CUevent start,end;
  CHECK(cuEventCreate(&start,0));CHECK(cuEventCreate(&end,0));
  CHECK(cuModuleGetFunction(&pre,image[1],pack.name));
  pack.run(pre);
  for(int i=0;i<2;i++){
    CHECK(cuModuleGetFunction(&f[i],image[i],quant[i].name));
    CHECK(cuModuleGetFunction(&g[i],image[i],gemm[i].name));
  }
  std::vector<unsigned> ref(rows*n*planes/2),result(ref.size());
  float ms[2]={};
  for(int it=0;it<=repeats;it++)for(int j=0;j<2;j++){
    int i=(it+j)%2;
    CHECK(cuMemsetD32(y,0xa5a5a5a5,bytes/4));
    CHECK(cuEventRecord(start,nullptr));
    quant[i].run(f[i]);gemm[i].run(g[i]);
    CHECK(cuEventRecord(end,nullptr));CHECK(cuEventSynchronize(end));
    float dt;CHECK(cuEventElapsedTime(&dt,start,end));
    if(it)ms[i]+=dt;
    auto &out=(!it && !i)?ref:result;
    CHECK(cuMemcpyDtoH(out.data(),y,ref.size()*4));
    if(out!=ref){
      auto ix=std::mismatch(ref.begin(),ref.end(),out.begin()).first-ref.begin();
      fprintf(stderr,"packed mismatch at %zu: %08x vs %08x\n",size_t(ix),ref[ix],out[ix]);exit(9);
    }
  }
  printf("packed M%d K%d N%d planes%d rank%d HB%d %.5f -> %.5f ms exact %zu bytes\n",
         rows,k,n,planes,rank,hb,ms[0]/repeats,ms[1]/repeats,ref.size()*4);
  CHECK(cuEventDestroy(start));CHECK(cuEventDestroy(end));
}
// Poison every stale ring slot. Uniform attention should see only
// the visible suffix (value one), 512 global keys (two) and one sink.
void replay_check(int rows,int end){
  constexpr int keep=127;
  P h=alloc(16),tok=alloc(rows*16),x=alloc(rows*40960),mix=alloc(rows*100);
  std::vector<unsigned> meta(rows*4),residual(rows*10240),state(rows*25);
  for(auto &v:residual)v=random_word();
  for(auto &v:state)v=random_word();
  for(int r=0;r<rows;r++){
    meta[4*r]=(2<<20)+r;meta[4*r+1]=end-rows+r;meta[4*r+2]=1;meta[4*r+3]=rows;
  }
  put(h,std::vector<int>{0,0,0,rows});put(tok,meta);put(x,residual);put(mix,state);
  auto launch=[](Job j){
    CUfunction f;CHECK(cuModuleGetFunction(&f,image[1],j.name));j.run(f);
  };
  launch({"replay_compact",1,keep,1,256,{h,tok,x,mix}});
  for(int r=rows-keep;r<rows;r++)meta[4*r+3]=keep;
  auto check=[&](P ptr,const std::vector<unsigned>& src,int stride){
    std::vector<unsigned> got(keep*stride);
    CHECK(cuMemcpyDtoH(got.data(),ptr,got.size()*4));
    if(!std::equal(got.begin(),got.end(),src.end()-got.size()))exit(10);
  };
  check(tok,meta,4);check(x,residual,10240);check(mix,state,25);
  P window=alloc(1024*1024,0x447a447a),cache=alloc(512*1024,0x40004000);
  P q=alloc(keep*65536),sink=alloc(64*4),sel=alloc(keep*512*4),y=alloc(keep*65536);
  for(int i=end-keep;i<end;i++)CHECK(cuMemsetD32(window+(i&1023)*1024,0x3f803f80,256));
  std::vector<int> ids(keep*512);
  for(size_t i=0;i<ids.size();i++)ids[i]=i%512;
  put(sel,ids);
  launch({"attend_replay",64,keep,1,256,{tok,q,window,cache,sink,sel,y}});
  std::vector<unsigned short> output(keep*32768);
  CHECK(cuMemcpyDtoH(output.data(),y,output.size()*2));
  for(int r=0;r<keep;r++)for(int head=0;head<64;head++)for(int i=0;i<448;i++){
    unsigned bits=unsigned(output[(r*64+head)*512+i])<<16;
    float value;std::memcpy(&value,&bits,4);
    float want=head<32?0.f:float(r+1+1024)/float(r+1+513);
    if(!std::isfinite(value)||fabsf(value-want)>0.0041f)exit(11);
  }
  printf("replay rows=%d end=%d tail=127 compact exact, poisoned ring passed\n",rows,end);
}
// Untimed device regression. Pass the pre-fusion reference cubin first.
// Exercise both TP halves, every expert slot, saturation and a partial tile.
static void execute(int revision, Job job){
  CUfunction f;
  CHECK(cuModuleGetFunction(&f,image[revision],job.name));
  job.run(f);
}
static void exact(const char* what,P a,P b,int size){
  std::vector<unsigned> x(size/4),y(size/4);
  CHECK(cuMemcpyDtoH(x.data(),a,size));
  CHECK(cuMemcpyDtoH(y.data(),b,size));
  auto it=std::mismatch(x.begin(),x.end(),y.begin()).first;
  if(it!=x.end()){
    size_t i=it-x.begin();
    fprintf(stderr,"%s word %zu: %08x != %08x\n",what,i,x[i],y[i]);exit(15);
  }
}
static void moe_equivalence(){
  constexpr int rows=19,H=5120,half=1152,gu_bytes=rows*14*2304*2;
  constexpr int tr=H*half*6/16, stride=tr+4*H, sh_bytes=24*half;
  P w=alloc(stride*3),m=alloc(385*3*32),pair=alloc(32),tok=alloc(16);
  std::vector<long long> desc;
  for(int expert=0;expert<385;expert++)for(int b=0;b<3;b++){
    int base=b*stride;
    desc.insert(desc.end(),{base,base+tr,base+tr+2*H,6});
  }
  put(m,desc);
  for(int b=0;b<3;b++){
    randomize(w+b*stride,tr,~0u,0);
    // Nonuniform scales with opposite signs on each half of Down SU.
    std::vector<unsigned short> scales(2*H);
    for(int i=0;i<2*H;i++)scales[i]=0x2400+(random_word()&1023);
    if(b==2)for(int i=half;i<2*half;i++)scales[i]|=0x8000;
    put(w+b*stride+tr,scales);
  }
  P ids=alloc(rows*6*4),eid=alloc(24),meta=alloc(24),slots=alloc(rows*6*4);
  std::vector<int> route(rows*6),members,experts,counts;
  for(int e=0;e<6;e++){
    experts.push_back(e);counts.push_back((e*rows<<6)|rows);
    for(int r=0;r<rows;r++){
      int pick=r*6+(e+r)%6;route[pick]=e;members.push_back(pick);
    }
  }
  put(ids,route);put(eid,experts);put(meta,counts);put(slots,members);
  P x=alloc(rows*H*2),gu=alloc(gu_bytes);
  randomize(x,rows*H*2,0x807f807fu,0x3f003f00u);
  randomize(gu,gu_bytes,0x81ff81ffu,0x40004000u);
  P old=alloc(rows*14*H*2),packed=alloc(rows*12*H);
  P y[2]={alloc(rows*7*H*2),alloc(rows*7*H*2)};
  P sh0=alloc(sh_bytes),sh1=alloc(sh_bytes);
  for(int rank:{0,1}){
    put(pair,std::vector<long long>{0,0,0,rank});
    put(tok,std::vector<int>{(rank+1)<<20,0,1,rows});
    execute(0,{"transform_h",40,rows,14,128,{w,m,ids,x,old,tok}});
    execute(1,{"transform_e4_moe",40,rows,1,128,{w,m,ids,x,packed}});
    auto project=[&](int blocks,int planes){
      execute(0,{"mat_moe_prefill_e4_hb6",blocks,6,planes,128,{w,m,eid,meta,slots,old,y[0],pair}});
      execute(1,{"mat_moe_prefill_u8_hb6",blocks,6,planes,128,{w,m,eid,meta,slots,packed,y[1],pair}});
      exact(planes==2?"Gate/Up":"Down",y[0],y[1],planes==2?gu_bytes:rows*7*H*2);
    };
    project(9,2);
    execute(0,{"swiglu_transform_h",9,rows,7,128,{w,m,ids,gu,old,tok}});
    execute(0,{"pack_hx_e4_sh_down",9,rows,1,128,{old,sh0}});
    execute(1,{"swiglu_transform_e4",9,rows,2,128,{w,m,ids,gu,packed,sh1,pair}});
    exact("shared Down",sh0,sh1,sh_bytes);
    project(40,1);
    printf("rank %d routed Gate/Up and Down, shared Down exact\n",rank);
  }
}
static void direct_equivalence(){
  constexpr int rows=32,n=16384;
  P tok=alloc(rows*16),q=alloc(rows*8192),iw=alloc(rows*64),keys=alloc(n*256);
  P score=alloc(rows*position_capacity*4),compact=alloc(rows*n*4),list=alloc(rows*2048*4);
  P sel0=alloc(rows*2048),sel1=alloc(rows*2048);
  std::vector<int> tokens;
  for(int i=0;i<rows;i++)tokens.insert(tokens.end(),{0,i<16?510+i:n-rows+i,1,rows});
  put(tok,tokens);
  randomize(q,rows*8192,0x807f807fu,0x3f003f00u);
  randomize(keys,n*256,0x807f807fu,0x3f003f00u);
  randomize(iw,rows*64,0x807f807fu,0x3f003f00u);
  execute(0,{"index_score_mma",256,rows,1,256,{tok,q,iw,keys,list,score}});
  execute(0,{"pick_keys",1,rows,1,256,{tok,score,list,sel0}});
  execute(1,{"index_score_direct",16,rows,1,256,{tok,q,iw,keys,list,compact}});
  execute(1,{"pick_direct",1,rows,1,256,{tok,compact,sel1}});
  exact("direct shortlist",sel0,sel1,rows*2048);
  puts("direct shortlist exact through 16384");
}
#include "deepseek_reduce_check.cuh"
#include "deepseek_expert_check.cuh"
#include "deepseek_expert_timing.cuh"
#include "deepseek_decode_timing.cuh"
#include "deepseek_decode_paths.cuh"
#include "deepseek_projection_pair.cuh"
#include "deepseek_draft_width.cuh"
#include "deepseek_attention_check.cuh"
#include "deepseek_dense_check.cuh"
// Probe the last cell of every row, including the last row of a full
// multi-query tile. Scores strictly increase so the CPU oracle is exact.
static void verify_capacity(){
  constexpr int rows=32,cap=position_capacity;
  CUfunction marker;
  CHECK(cuModuleGetFunction(&marker,image[1],"position_capacity_655360"));
  P tok=alloc(rows*16),scores=alloc(rows*cap*4),maxima=alloc(rows*(cap/8)*4);
  P list=alloc(rows*2048*4),sel=alloc(rows*512*4);
  std::vector<int> t(rows*4),blocks(rows*2048),keys(rows*512);
  std::vector<float> data(cap);
  for(int r=0;r<rows;r++){
    int n=cap-(rows-1-r)*8;
    t[4*r+1]=n-1;t[4*r+2]=1;t[4*r+3]=rows;
    for(int j=0;j<cap;j++)data[j]=float(j+cap*(r%8));
    put(scores+size_t(r)*cap*4,data);
  }
  put(tok,t);
  execute(1,{"block_max",128,rows,1,256,{tok,scores,maxima}});
  execute(1,{"pick_blocks",1,rows,1,256,{tok,maxima,list}});
  execute(1,{"pick_keys",1,rows,1,256,{tok,scores,list,sel}});
  CHECK(cuMemcpyDtoH(blocks.data(),list,blocks.size()*4));
  CHECK(cuMemcpyDtoH(keys.data(),sel,keys.size()*4));
  for(int r=0;r<rows;r++){
    int n=t[4*r+1]+1;
    for(int i=0;i<2048;i++)if(blocks[r*2048+i]!=n/8-2048+i)std::abort();
    for(int i=0;i<512;i++)if(keys[r*512+i]!=n-512+i)std::abort();
  }
  printf("capacity=%d rows=%d blocks=%zu keys=%zu exact\n",cap,rows,blocks.size(),keys.size());
}
int main(int argc,char** argv){
  bool capacity_check=argc==4 && std::string(argv[3])=="verify-capacity";
  bool dense_check=argc==4 && std::string(argv[3])=="verify-dense";
  bool attention=argc==4 && std::string(argv[3])=="verify-attention";
  bool verify=argc==4 && std::string(argv[3])=="verify";
  bool wide=argc==4 && std::string(argv[3])=="verify-wide";
  bool packets=argc==4 && std::string(argv[3])=="verify-packets";
  bool reduce=argc==4 && std::string(argv[3])=="verify-reduce";
  bool sparse=argc==5 && std::string(argv[4])=="sparse";
  bool quad=argc==5 && std::string(argv[4])=="quad";
  bool packed=argc==5 && std::string(argv[4])=="packed";
  bool replay=argc==5 && std::string(argv[4])=="replay";
  bool decode=argc==5 && (std::string(argv[4])=="decode" || std::string(argv[4])=="decode-pack");
  bool experts=(argc==5 && std::string(argv[4])=="overlap") || (argc==5 || argc==6) && (std::string(argv[4])=="experts" || std::string(argv[4])=="verify-rows");
  const std::string mode=argc==5?argv[4]:"";
  bool projection=mode=="proj" || mode=="proj-detail" || mode=="proj-small" || mode=="proj-burst" || mode=="split8" || mode=="split4" || mode=="cost-split" || mode=="cost-merge";
  bool path=projection || mode=="route" || mode=="lanes";
  if(argc!=4 && !path && !decode && !experts && !sparse && !quad && !packed && !replay)return 1;
  bool draft=argc==4 && (std::string(argv[3])=="draft-width" || std::string(argv[3])=="draft-three");
  bool checking=draft || verify || reduce || wide || attention || dense_check || packets || capacity_check;
  repeats=atoi(argv[3]);if(!checking && repeats<1)return 1;
  CHECK(cuInit(0));CUdevice dev;CHECK(cuDeviceGet(&dev,0));CUcontext ctx;
  CHECK(cuDevicePrimaryCtxRetain(&ctx,dev));CHECK(cuCtxSetCurrent(ctx));
  for(int i=0;i<2;i++)CHECK(cuModuleLoad(&image[i],argv[1+i]));
  if(checking || experts || decode || replay || path){
    if(draft)draft_width_check(std::string(argv[3])=="draft-three");
    else if(projection)projection_pair(mode);
    else if(path)(std::string(argv[4])=="route"?routing_path:head_path)();
    else if(replay){replay_check(254,1050);replay_check(511,8191);}
    else if(decode)decode_timing(std::string(argv[4])=="decode-pack");
    else if(experts)expert_timing(std::string(argv[4])!="experts",argc==6?atoi(argv[5]):0,std::string(argv[4])=="overlap");
    else if(capacity_check)verify_capacity();
    else if(dense_check)dense_equivalence();
    else if(attention)attention_equivalence();
    else if(wide)expert_equivalence(32,64);
    else if(packets){
      expert_equivalence(32,32);
      expert_equivalence(64,64);
    }
    else if(reduce)reduce_equivalence();
    else {moe_equivalence();direct_equivalence();}
    for(auto p:pool)CHECK(cuMemFree(p));
    for(auto mod:image)CHECK(cuModuleUnload(mod));
    CHECK(cuDevicePrimaryCtxRelease(dev));return 0;
  }
  if(packed){
    packed_projection(512,1280,32768,1,0,10);
    packed_projection(257,1280,32768,1,1,12);
    packed_projection(512,4096,1024,8,1,10);
    packed_projection(129,5120,1280,1,0,12);
    packed_projection(128,1280,4096,1,1,10);
    packed_projection(128,5120,512,1,0,10);
    for(auto p:pool)CHECK(cuMemFree(p));
    for(auto mod:image)CHECK(cuModuleUnload(mod));
    CHECK(cuDevicePrimaryCtxRelease(dev));return 0;
  }
  if(sparse){
    constexpr int rows=32,cap=position_capacity;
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
  P score=alloc(32*position_capacity*4),iq=alloc(R*8192),iw=alloc(R*64,0x3f003f00);
  randomize(iq,R*8192,0x81ff81ff,0x3e003e00);
  for(int pos:{1024,4096,8192}){
    for(int r=0;r<32;r++){t[4*r+1]=pos+r;t[4*r+2]=1;}
    put(tok,t);
    Job a={"index_score",256,32,1,256,{tok,iq,iw,cache,sel,score}};
    Job jobs[]={a,a};
    if(quad)jobs[0].name="index_score_four";
    if(quad||std::string(argv[1])!=argv[2])jobs[1].name="index_score_four";
    compare(jobs,score,32*position_capacity*4,0,0,pos);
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
