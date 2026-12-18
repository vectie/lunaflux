// Offline paired TP2 transport calibration. Build with nvcc -O3 -std=c++17
// spark_collective_wire.cu -L/path/to/nccl -l:libnccl.so.2 -o wire. Use the same NCCL
// socket/HCA and launch environment as the two ranks, with a private NCCL_COMM_ID.
// argv: rank, rank-local /sys/class/infiniband/.../ports/1/counters directory.
// Compare auto and NCCL_PROTO=Simple in separate processes. No model required.
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

struct UniqueId { char data[128]; };
extern "C" {
int ncclGetUniqueId(UniqueId *);
int ncclCommInitRank(void **, int, UniqueId, int);
int ncclAllReduce(const void *, void *, size_t, int, int, void *, cudaStream_t);
int ncclAllGather(const void *, void *, size_t, int, void *, cudaStream_t);
int ncclCommDestroy(void *);
}
#define OK(call) do { int rc=(call); if(rc){fprintf(stderr,"%s failed at %d: %d\n",#call,__LINE__,rc);exit(2);} } while(0)
using U = unsigned long long;

static U read_port(const std::string &path) {
  U value;
  if (!(std::ifstream(path) >> value)) std::exit(3);
  return value * 4;
}

int main(int argc,char **argv) {
  if(argc!=3 || !std::getenv("NCCL_COMM_ID")) return 1;
  const int rank=std::atoi(argv[1]);
  if(rank!=0 && rank!=1) return 1;
  const auto tx=std::string(argv[2])+"/port_xmit_data";
  const auto rx=std::string(argv[2])+"/port_rcv_data";
  OK(cudaSetDevice(0));
  UniqueId id{};
  OK(ncclGetUniqueId(&id));
  void *comm=nullptr;
  OK(ncclCommInitRank(&comm,2,id,rank));
  cudaStream_t stream;
  OK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
  cudaEvent_t start, end;
  OK(cudaEventCreate(&start)); OK(cudaEventCreate(&end));
  constexpr int F32=7, slots=3, half_vocab=77440, hidden=4096;
  constexpr int capacity=32*hidden, layers=45, sites=layers*2;
  std::vector<float> data(capacity);
  for(int i=0;i<capacity;i++) data[i]=float((i%127)-63+rank);
  float *input,*output;
  OK(cudaMalloc(&input,capacity*4)); OK(cudaMalloc(&output,capacity*8));
  OK(cudaMemcpy(input,data.data(),capacity*4,cudaMemcpyHostToDevice));
  // Live shapes in the fixed 94-token prompt and the additional brief prompts.
  for(int rows: {1,2,3,5,17,18,27,30,32,0}){
    const bool vocab=rows==0;
    const int count=vocab?slots*half_vocab/2:rows*hidden;
    // Ninety consecutive sites emulate one stage, except the terminal
    // vocabulary where 90 repeats only amortize counter noise.
    auto op=[&](){
      if(vocab) OK(ncclAllGather(input,output,count,F32,comm,stream));
      else OK(ncclAllReduce(input,output,count,F32,0,comm,stream));
    };
    op();OK(cudaStreamSynchronize(stream));
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    OK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));
    for(int i=0;i<sites;i++) op();
    OK(cudaStreamEndCapture(stream,&graph));
    OK(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0));
    OK(cudaGraphLaunch(exec,stream));OK(cudaStreamSynchronize(stream));
    // Read both directions with slack for cached port statistics. A single
    // untimed collective between trials keeps the two samplers in phase.
    std::this_thread::sleep_for(std::chrono::milliseconds(350));
    U tx0=read_port(tx), rx0=read_port(rx);
    std::array<double,5> samples;
    for(double &us:samples){
      op(); OK(cudaEventRecord(start,stream));
      for(int j=0;j<4;j++) OK(cudaGraphLaunch(exec,stream));
      OK(cudaEventRecord(end,stream)); OK(cudaEventSynchronize(end));
      float ms;
      OK(cudaEventElapsedTime(&ms,start,end));
      us=ms*1000/(4*sites);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(350));
    U tx1=read_port(tx),rx1=read_port(rx);
    if(tx1<=tx0 || rx1<=rx0) return 4;
    std::vector<float> check(count*(vocab?2:1));
    OK(cudaMemcpy(check.data(),output,check.size()*4,cudaMemcpyDeviceToHost));
    for(size_t i=0;i<check.size();i++){
      int k=int(i%count)%127-63;
      if(check[i]!=(vocab?k+int(i/count):2*k+1)) return 5;
    }
    constexpr int calls=5*(4*sites+1);
    printf("{\"rank\":%d,\"rows\":%d,\"bytes\":%d,\"calls\":%d,\"tx\":%llu,\"rx\":%llu,\"us\":[%.4f,%.4f,%.4f,%.4f,%.4f]}\n",
      rank,rows,count*4,calls,tx1-tx0,rx1-rx0,
      samples[0],samples[1],samples[2],samples[3],samples[4]);
    fflush(stdout);
    OK(cudaGraphExecDestroy(exec));OK(cudaGraphDestroy(graph));
  }
  OK(ncclCommDestroy(comm));
  OK(cudaEventDestroy(start));OK(cudaEventDestroy(end));OK(cudaStreamDestroy(stream));
  OK(cudaFree(input));OK(cudaFree(output));OK(cudaDeviceReset());
}
