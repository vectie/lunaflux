// Offline router replay. Arguments: glm_glue.fatbin baseline.cubin candidate.cubin [check]
// Each live row has exactly eight winners. TF also emits a shared slot.
#include "glm_matched_probe.cuh"
#include <cstring>
int main(int argc,char** argv){
  CHECK(argc==4||argc==5);
  OK(cudaSetDevice(0));OK(cudaFree(nullptr));
  CUmodule m[3];for(int i=0;i<3;i++)OK(cuModuleLoad(m+i,argv[i+1]));
  CUfunction choose[3]={symbol(m[0],"tf_glm_topk")},score[3]={};
  const int N=288,K=8,R=32;
  int *ids[3];float *w[3];
  for(int i=0;i<3;i++){
    if(i){choose[i]=symbol(m[i],"glm_router_3_choose");score[i]=symbol(m[i],"glm_router_3_score");}
    ids[i]=alloc<int>(R*(K+1));w[i]=alloc<float>(R*(K+1));
  }
  auto c=alloc<int>(4);
  auto x=alloc<float>(N*R),b=alloc<float>(N),s=alloc<float>(N*R),q=alloc<float>(N*R);
  cudaEvent_t begin,end;OK(cudaEventCreate(&begin));OK(cudaEventCreate(&end));
  for(int rows:{1,2,3,32})for(int u:{8,13,17,24}){
    if(u>rows*K)continue;
    c[3]=rows;
    for(int j=0;j<N;j++)b[j]=float(j%5)*0.0001f;
    for(int r=0;r<rows;r++)for(int j=0;j<N;j++){
      int k=(j+u-r*K%u)%u;
      x[r*N+j]=(j<u&&k<K)?2.f-0.2f*k:-2.f;
    }
    auto run=[&](int i){
      if(!i)call(choose[0],rows,32,x,b,ids[0],w[0],2.5f,N,K,1);
      else{call(score[i],36,256,c,x,b,s,q);call(choose[i],32,128,c,s,q,ids[i],w[i]);}
    };
    for(int i=0;i<3;i++)run(i);
    OK(cudaDeviceSynchronize());
    for(int r=0;r<rows;r++)for(int k=0;k<K;k++){
      int a=r*(K+1)+k,d=r*K+k;
      CHECK(ids[0][a]==d%u && ids[0][a]==ids[1][d] && ids[1][d]==ids[2][d]);
      CHECK(fabsf(w[0][a]-w[1][d])<1.e-5f && w[1][d]==w[2][d]);
    }
    if(argc==5)continue;
    for(int i=0;i<3;i++)run(i);
    for(int t=0;t<6;t++){
      float us[3];
      for(int j=0;j<3;j++){
        int i=(j+t)%3;OK(cudaEventRecord(begin));
        for(int k=0;k<128;k++)run(i);
        OK(cudaEventRecord(end));OK(cudaEventSynchronize(end));
        float ms;OK(cudaEventElapsedTime(&ms,begin,end));us[i]=1000*ms/128;
      }
      printf("router %d %d %d %.3f %.3f %.3f\n",rows,u,t,us[0],us[1],us[2]);
    }
  }
  // Tied maxima, invalid scores and inactive rows must agree bit for bit.
  c[3]=31;
  for(int t=0;t<5;t++){
    for(int j=0;j<R*N;j++){
      q[j]=float((j*19+j/N*23)%(1+t*31))-30.f;
      s[j]=float(j%101)/101.f;
    }
    q[287]=NAN;s[521]=INFINITY;q[731]=-INFINITY;
    for(int i=1;i<3;i++){
      std::fill_n(ids[i],R*K,-2);std::fill_n(w[i],R*K,-1.f);
      call(choose[i],32,128,c,s,q,ids[i],w[i]);OK(cudaDeviceSynchronize());
    }
    CHECK(!memcmp(ids[1],ids[2],sizeof(int)*R*K) && !memcmp(w[1],w[2],sizeof(float)*R*K));
    CHECK(ids[2][0]==-1&&ids[2][K]==-1&&ids[2][2*K]==-1&&ids[2][31*K]==-2);
  }
  OK(cudaEventDestroy(begin));OK(cudaEventDestroy(end));
  for(auto p:heap)OK(cudaFree(p));for(auto mod:m)OK(cuModuleUnload(mod));
  OK(cudaDeviceReset());
  puts("router parity OK");
}
