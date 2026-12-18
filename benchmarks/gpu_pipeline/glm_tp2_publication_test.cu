// Two-process correctness test with the same NCCL_COMM_ID and GPU per host.
#include "glm_tp2_publication.cu"
#include <cstdlib>
#include <vector>
#include <cstring>
extern "C" int ncclCommInitRank(void**,int,Id,int);
#define CHECK(x) do { if(!(x)){fprintf(stderr,"failed %s line %d\n",#x,__LINE__);return 1;} }while(0)
int main(int argc,char** argv){
  CHECK(argc==2 && getenv("NCCL_COMM_ID"));
  Team t;
  t.rank=atoi(argv[1]);
  CHECK((t.rank==0 || t.rank==1) && !cudaSetDevice(0) && t.prepare());
  Id id{};
  CHECK(!ncclGetUniqueId(&id));
  CHECK(!ncclCommInitRank(&t.comm,2,id,t.rank));
  Stream s;
  CHECK(!cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
  float *in,*out,*ref;
  constexpr int bytes=cols*cap*sizeof(float);
  CHECK(!cudaMalloc(&in,bytes) && !cudaMalloc(&out,bytes) && !cudaMalloc(&ref,bytes));
  std::vector<float> data(cols*cap),actual(cols*cap),baseline(cols*cap);
  for(int mode=0;mode<2;mode++){
    for(int n=1;n<=cap;n++){
      int len=n*cols, size=len*sizeof(float);
      for(int i=0;i<len;i++)
        data[i]=float((i*271+n*73+t.rank*33)%8191-4095)/(t.rank?3072.f:413.f);
      CHECK(!cudaMemcpy(in,data.data(),size,cudaMemcpyHostToDevice));
      CHECK(!ncclAllReduce(in,ref,len,fp32,sum,t.comm,s));
      float *dst=mode?in:out;
      CHECK(!lfProbe_ncclAllReduce(in,dst,len,fp32,sum,&t,s));
      CHECK(!cudaStreamSynchronize(s));
      CHECK(!cudaMemcpy(actual.data(),dst,size,cudaMemcpyDeviceToHost));
      CHECK(!cudaMemcpy(baseline.data(),ref,size,cudaMemcpyDeviceToHost));
      for(int i=0;i<len;i++){
        if(n<=3)CHECK(actual[i]==baseline[i]);
        B a=__float2bfloat16_rn(actual[i]),b=__float2bfloat16_rn(baseline[i]);
        CHECK(!memcmp(&a,&b,sizeof(B)));
      }
    }
  }
  CHECK(t.sites==58);
  CHECK(!cudaFree(in) && !cudaFree(out) && !cudaFree(ref));
  CHECK(!cudaStreamDestroy(s) && !ncclCommDestroy(t.comm));
  printf("rank=%d 64/64 matched\n",t.rank);
  return 0;
}
