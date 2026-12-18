#pragma once
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#define CHECK(x) do{if(!(x)){fprintf(stderr,"line %d: %s\n",__LINE__,#x);exit(2);}}while(0)
#define OK(x) CHECK((x)==0)
using B=__nv_bfloat16;
std::vector<void*> heap;
template<class T>T* alloc(size_t n){
  T *p;OK(cudaMallocManaged(&p,n*sizeof(T)));heap.push_back(p);return p;
}
CUfunction symbol(CUmodule m,const char* name){
  CUfunction f;OK(cuModuleGetFunction(&f,m,name));return f;
}
template<typename... T> void call(CUfunction f,dim3 g,int threads,T... args){
  void* p[]={&args...};
  OK(cuLaunchKernel(f,g.x,g.y,g.z,threads,1,1,0,nullptr,p,nullptr));
}
