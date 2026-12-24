// Offline only. One timed pair per shape. Each alternative replaces exactly
// its own projections, all other launches resolve from the frozen service.
#include <cuda.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
using namespace std;
using P=CUdeviceptr;
#define CU(expr) do {CUresult e=(expr);if(e){const char *s=nullptr;cuGetErrorString(e,&s);fprintf(stderr,"line %d %s\n",__LINE__,s);exit(2);}}while(0)
constexpr int H=5120,I=1152,G=128;
struct Mem {P p;size_t bytes;};
static vector<Mem> pool;
static P alloc(size_t bytes){
  P p;
  CU(cuMemAlloc(&p,bytes+G));
  CU(cuMemsetD8(p,0,bytes+G));
  pool.push_back({p,bytes});
  return p;
}
template<class T> void put(P p,const vector<T>& v){
  CU(cuMemcpyHtoD(p,v.data(),v.size()*sizeof(T)));
}
unsigned state=431;
unsigned rnd(){return state=1664525*state+1013904223;}
struct Graph {
  CUgraphExec exec=nullptr;
  CUevent marks[10]={};
  int n=0;
  void mark(CUstream stream){
    CU(cuEventCreate(&marks[n],CU_EVENT_DEFAULT));
    CU(cuEventRecordWithFlags(marks[n++],stream,CU_EVENT_RECORD_EXTERNAL));
  }
  void release(){
    CU(cuGraphExecDestroy(exec));
    for(int i=0;i<n;i++)CU(cuEventDestroy(marks[i]));
  }
};
static float us(CUevent a,CUevent b){
  float ms;CU(cuEventElapsedTime(&ms,a,b));return 1000*ms;
}
#include "deepseek_moe_reference.cuh"
int main(int argc,char** argv){
  if(argc!=4 && argc!=5)return 1;
  string mode=argv[3];
  bool check=argc==5 && string(argv[4])=="verify";
  if(mode!="reg" && mode!="warp" && mode!="joint" && mode!="external")return 1;
  CU(cuInit(0));CUdevice dev;CUcontext ctx;
  CU(cuDeviceGet(&dev,0));CU(cuDevicePrimaryCtxRetain(&ctx,dev));CU(cuCtxSetCurrent(ctx));
  CUmodule image[2];
  for(int i=0;i<2;i++)CU(cuModuleLoad(&image[i],argv[i+1]));
  CUstream stream;CU(cuStreamCreate(&stream,CU_STREAM_NON_BLOCKING));
  CUevent begin,end;CU(cuEventCreate(&begin,0));CU(cuEventCreate(&end,0));
  // Only 36 routed matrices of each kind can be live. The shared one is 384.
  size_t stride=H*I*6/16+4*H, shared=H*I*10/16+4*H;
  P base=alloc(stride*108+3*shared),mat=alloc(385*3*32);
  P tok=alloc(96),pair=alloc(32),x=alloc(6*H*2),router=alloc(384*H*2);
  P bias=alloc(384*2),vl=alloc(384*4);
  size_t first=pool.size();
  P logits=alloc(6*384*4),ids=alloc(36*4),w=alloc(36*4);
  P ue=alloc(36*4),um=alloc(36*4),slots=alloc(36*8*4);
  // Separate the two hx and split lifetimes so intermediate bits can be checked.
  P hx=alloc(6*14*H*2),split=alloc(6*14*4*I*4),sh=alloc(6*2*16*I*4);
  P xd=alloc(6*7*I*2),partial=alloc(6*7*H*2),sd=alloc(6*4*H*4),out=alloc(6*H*4);
  for(int i=0;i<111;i++){
    size_t bytes=i<108?stride:shared,off=i<108?i*stride:108*stride+(i-108)*shared;
    vector<unsigned> data(bytes/4);
    for(size_t j=0;j<data.size();j++)
      data[j]=j<data.size()-H?rnd():(rnd()&0x83ff83ffu)|0x34003400u;
    put(base+off,data);
  }
  vector<unsigned short> inputs(6*H);
  for(int i=0;i<6*H;i++)inputs[i]=i%H<6?(i/H==i%H?0x3f80:0):(rnd()&0x807f)|0x3d00;
  put(x,inputs);
  int cases=0;
  for(int hb:{5,6}){
    vector<long long> desc(385*3*4,0);
    for(int i=0;i<111;i++){
      long long off=i<108?i*stride:108*stride+(i-108)*shared;
      long long su=off+(i<108?stride:shared)-4*H;
      auto d=desc.data()+4*(i<108?i:3*384+i-108);
      d[0]=off;d[1]=su;d[2]=su+2*H;d[3]=i<108?hb:10;
    }
    put(mat,desc);
    for(auto shape:vector<std::pair<int,int>>{{1,0},{2,2},{3,2},{4,2},{5,2},{6,6},{6,4},{6,0},{6,2}}){
      int r=shape.first,common=shape.second,used=common+r*(6-common);
      if(check && r!=1 && r!=6)continue;
      vector<unsigned short> route(384*H);
      vector<int> expected;
      for(int row=0;row<r;row++)for(int j=0;j<6;j++){
        int e=j<common?j:row*(6-common)+j;
        route[e*H+row]=0x4000;expected.push_back(e);
      }
      put(router,route);
      int rank=(r+common+hb)%2;
      put(pair,vector<long long>{0,0,0,rank});
      put(tok,vector<int>{(rank+1)<<20,0,0,r});
      string bits=to_string(hb),width=to_string(r),sharedSym="mat_shared_"+width+"_hb10";
      if(mode=="external"){
        if(r==6){external_pair(stream,image,hb,rank,used,desc,expected,base,mat,ids,x,hx,tok);cases++;}
        continue;
      }
      Graph graphs[3];
      bool profile=!check && mode=="reg" && r==6;
      int count=profile?3:2;
      for(int side=0;side<count;side++){
        auto& graph=graphs[side];
        bool joint=side==1&&mode=="joint",warp=side==1&&mode=="warp";
        auto mark=[&](){if(side==2)graph.mark(stream);};
        auto enqueue=[&](int which,string name,int gx,int gy,int gz,vector<P> args,int threads=128){
          CUfunction fn;CU(cuModuleGetFunction(&fn,image[which],name.c_str()));
          void* p[12];for(size_t j=0;j<args.size();j++)p[j]=&args[j];
          CU(cuLaunchKernel(fn,gx,gy,gz,threads,1,1,0,stream,p,nullptr));
        };
        CU(cuStreamBeginCapture(stream,CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
        mark();
        enqueue(0,"f16mv_router_96",96,1,1,{x,router,logits,tok});mark();
        enqueue(0,"select6_jobs",1,1,1,{logits,bias,ids,w,vl,tok,ue,um,slots},256);mark();
        enqueue(0,"transform_h",40,r,14,{base,mat,ids,x,hx,tok});mark();
        if(joint)enqueue(1,"study_joint_gu_"+bits+"_"+width,9,r*24+16,2,{base,mat,ue,um,slots,hx,split,sh,pair});
        else{
          enqueue(side==1,warp?"study_gu_"+bits:"mat_moe_gu_hb"+bits,9,warp?r*6:r*24,2,{base,mat,ue,um,slots,hx,split});mark();
          enqueue(0,sharedSym,9,16,2,{base,mat,hx,sh,pair});
        }
        mark();
        enqueue(0,"mat_gu_merge_swiglu_transform",9,r,7,{base,mat,ids,split,sh,xd,pair});mark();
        if(joint)enqueue(1,"study_joint_dn_"+bits+"_"+width,40,r*6+4,1,{base,mat,ue,um,slots,xd,partial,sd,pair});
        else{
          enqueue(side==1&&!warp,"mat_moe_hb"+bits,40,r*6,1,{base,mat,ue,um,slots,xd,partial,pair});mark();
          enqueue(0,sharedSym,40,4,1,{base,mat,xd,sd,pair});
        }
        mark();
        enqueue(0,"combine_tp_shared",40,r,1,{base,mat,sd,partial,w,out});mark();
        CUgraph g;CU(cuStreamEndCapture(stream,&g));CU(cuGraphInstantiate(&graph.exec,g,0));CU(cuGraphDestroy(g));
      }
      vector<vector<unsigned char>> ref;
      for(int side=0;side<2;side++){
        for(size_t j=first;j<pool.size();j++)CU(cuMemsetD8Async(pool[j].p,0xa5,pool[j].bytes+G,stream));
        CU(cuGraphLaunch(graphs[side].exec,stream));CU(cuStreamSynchronize(stream));
        vector<int> got(r*6);
        CU(cuMemcpyDtoH(got.data(),ids,got.size()*4));if(got!=expected)return 21;
        vector<float> result(r*H);CU(cuMemcpyDtoH(result.data(),out,result.size()*4));
        double energy=0;for(float f:result)energy+=double(f)*f;
        if(!isfinite(energy)||energy<1.e-12)return 22;
        for(size_t j=first;j<pool.size();j++){
          vector<unsigned char> v(pool[j].bytes+G);
          CU(cuMemcpyDtoH(v.data(),pool[j].p,v.size()));
          if(!all_of(v.end()-G,v.end(),[](unsigned char c){return c==0xa5;}))return 23;
          if(!side)ref.push_back(v);
          else if(v!=ref[j-first]){fprintf(stderr,"mismatch hb=%d r=%d used=%d buffer=%zu\n",hb,r,used,j-first);auto raw=[](const vector<unsigned char>& bytes,size_t i){float f;memcpy(&f,&bytes[i*4],4);return f;};int bad=0,blocks[4]={};for(size_t i=0;i<v.size()/4;i++)if(memcmp(&v[i*4],&ref[j-first][i*4],4)){blocks[(i/I)%4]++;if(bad++<3)fprintf(stderr,"float %zu ref=%g trial=%g\n",i,raw(ref[j-first],i),raw(v,i));}fprintf(stderr,"errors %d %d %d %d\n",blocks[0],blocks[1],blocks[2],blocks[3]);return 24;}
        }
      }
      if(profile){
        auto& g=graphs[2];
        CU(cuGraphLaunch(g.exec,stream));CU(cuStreamSynchronize(stream));
        printf("stages %d %d",hb,used);
        for(int j=1;j<g.n;j++)printf(" %.3f",us(g.marks[j-1],g.marks[j]));
        puts("");
      }
      if(!check){
        float times[2];
        for(int j=0;j<2;j++){
          int side=(j+cases)&1;
          CU(cuEventRecord(begin,stream));
          CU(cuGraphLaunch(graphs[side].exec,stream));
          CU(cuEventRecord(end,stream));CU(cuStreamSynchronize(stream));
          times[side]=us(begin,end);
        }
        printf("result %s %d %d %d %d %.3f %.3f exact\n",mode.c_str(),hb,r,used,rank,times[0],times[1]);
      }
      cases++;
      for(int j=0;j<count;j++)graphs[j].release();
    }
  }
  CU(cuEventDestroy(begin));CU(cuEventDestroy(end));CU(cuStreamDestroy(stream));
  for(auto& v:pool)CU(cuMemFree(v.p));
  for(auto mod:image)CU(cuModuleUnload(mod));
  CU(cuDevicePrimaryCtxRelease(dev));
  printf("ok %s %d\n",mode.c_str(),cases);
}
