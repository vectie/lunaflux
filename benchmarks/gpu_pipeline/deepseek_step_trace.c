// Offline CUPTI activity recorder. Loaded only by the two private test processes.
// No model, API or argument data is read. The arm and finish files live in a
// private directory, one per process. Flushes are outside the measured window.
#define _GNU_SOURCE
#include <cupti.h>
#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>
#include <fcntl.h>
#include <string.h>
#define API(name) static __typeof__(&name) name##_fn
API(cuptiActivityRegisterCallbacks);
API(cuptiActivityEnable);
API(cuptiActivityEnableDriverApi);
API(cuptiActivityGetNextRecord);
API(cuptiActivityGetNumDroppedRecords);
API(cuptiActivityFlushAll);
API(cuptiGetTimestamp);
API(cuptiGetVersion);
static int root=-1;
static FILE *output,*host;
static atomic_int armed;
static atomic_ulong lost, nrecords;
static pthread_mutex_t writer=PTHREAD_MUTEX_INITIALIZER;
static uint64_t micros(void){
  struct timespec t; clock_gettime(CLOCK_REALTIME,&t);
  return (uint64_t)t.tv_sec*1000000+t.tv_nsec/1000;
}
static void note(const char* name,int value){
  int fd=openat(root,name,O_CREAT|O_WRONLY|O_TRUNC|O_NOFOLLOW,0600);
  if(fd>=0){
    uint64_t gpu=0,us=micros();
    if(cuptiGetTimestamp_fn)cuptiGetTimestamp_fn(&gpu);
    dprintf(fd,"%d %lu %lu %lu %lu\n",value,us,gpu,atomic_load(&nrecords),atomic_load(&lost));close(fd);
  }
}
static void CUPTIAPI request(uint8_t **p,size_t *size,size_t *limit){
  *size=2*1024*1024;*limit=0;*p=malloc(*size);if(!*p)*size=0;
}
static void CUPTIAPI complete(CUcontext context,uint32_t stream,uint8_t *ptr,size_t size,size_t used){
  (void)size;
  size_t dropped=0;
  if(cuptiActivityGetNumDroppedRecords_fn(context,stream,&dropped)==CUPTI_SUCCESS)
    atomic_fetch_add(&lost,dropped);
  if(atomic_load(&armed) && used){
    pthread_mutex_lock(&writer);
    CUpti_Activity *r=NULL;
    while(cuptiActivityGetNextRecord_fn(ptr,used,&r)==CUPTI_SUCCESS){
      uint64_t a,b;
      uint32_t s,id,g=0,x=0,y=0,z=0;
      const char *name;
      if(r->kind==CUPTI_ACTIVITY_KIND_DRIVER && host){
        const CUpti_ActivityAPI *k=(const CUpti_ActivityAPI*)r;
        fprintf(host,"%lu %lu %u %u %u %u\n",k->start,k->end,k->threadId,k->correlationId,k->cbid,k->returnValue);
        continue;
      }
      if(r->kind==CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL || r->kind==CUPTI_ACTIVITY_KIND_KERNEL){
        const CUpti_ActivityKernel10 *k=(const CUpti_ActivityKernel10*)r;
        a=k->start;b=k->end;name=k->name;s=k->streamId;id=k->correlationId;
        g=k->graphId;x=k->gridX;y=k->gridY;z=k->gridZ;
      }else if(r->kind==CUPTI_ACTIVITY_KIND_MEMCPY){
        const CUpti_ActivityMemcpy6 *k=(const CUpti_ActivityMemcpy6*)r;
        a=k->start;b=k->end;s=k->streamId;id=k->correlationId;
        name="memcpy";x=k->copyKind;y=k->bytes;
      }else if(r->kind==CUPTI_ACTIVITY_KIND_MEMSET){
        const CUpti_ActivityMemset4 *k=(const CUpti_ActivityMemset4*)r;
        a=k->start;b=k->end;s=k->streamId;id=k->correlationId;
        name="memset";y=k->bytes;
      }else continue;
      if(!a||b<a||!name){atomic_fetch_add(&lost,1);continue;}
      fprintf(output,"%lu %lu %u %u %u %u %u %u %s\n",a,b,s,id,g,x,y,z,name);
      atomic_fetch_add(&nrecords,1);
    }
    pthread_mutex_unlock(&writer);
  }
  free(ptr);
}
static void* control(void *unused){
  (void)unused;
  while(faccessat(root,"arm",F_OK,0))usleep(50000);
  int rc=cuptiActivityFlushAll_fn(0);
  atomic_store(&lost,0);
  atomic_store(&armed,1);
  note("armed",rc);
  while(faccessat(root,"finish",F_OK,0))usleep(50000);
  rc=cuptiActivityFlushAll_fn(0);
  atomic_store(&armed,0);
  pthread_mutex_lock(&writer);
  fflush(output);
  if(host)fflush(host);
  pthread_mutex_unlock(&writer);
  note("done",rc);
  return NULL;
}
#define LOAD(name) do{name##_fn=dlsym(lib,#name);if(!name##_fn){note("failed",__LINE__);return 0;}}while(0)
#define CHECK(call) do{int rc=(call);if(rc){note("failed",rc);return 0;}}while(0)
int InitializeInjection(void){
  static atomic_int once;
  if(atomic_exchange(&once,1))return 1;
  const char* path=getenv("LF_STEP_TRACE_DIR");
  if(!path)return 0;
  root=open(path,O_DIRECTORY|O_RDONLY|O_NOFOLLOW);
  if(root<0)return 0;
  int fd=openat(root,"steps.dat",O_CREAT|O_WRONLY|O_EXCL|O_NOFOLLOW,0600);
  if(fd<0)return 0;
  output=fdopen(fd,"w");if(!output)return 0;
  setvbuf(output,NULL,_IOFBF,256*1024);
  void *lib=dlopen("libcupti.so.13",RTLD_NOW|RTLD_LOCAL);
  if(!lib){note("failed",__LINE__);return 0;}
  LOAD(cuptiGetVersion);LOAD(cuptiGetTimestamp);
  LOAD(cuptiActivityEnable);LOAD(cuptiActivityRegisterCallbacks);
  LOAD(cuptiActivityGetNumDroppedRecords);LOAD(cuptiActivityGetNextRecord);LOAD(cuptiActivityFlushAll);
  uint32_t version=0;
  CHECK(cuptiGetVersion_fn(&version));
  if(version!=130001){note("failed",version);return 0;}
  CHECK(cuptiActivityRegisterCallbacks_fn(request,complete));
  // Only observe driver boundaries in diagnostic runs. Keep host intervals
  // out of the GPU activity union, joined offline by correlation id.
  if(getenv("LF_STEP_TRACE_HOST")){
    int h=openat(root,"host.dat",O_CREAT|O_WRONLY|O_EXCL|O_NOFOLLOW,0600);
    if(h<0)return 0;
    host=fdopen(h,"w");if(!host){close(h);return 0;}
    LOAD(cuptiActivityEnableDriverApi);
#define TRACE(name) CHECK(cuptiActivityEnableDriverApi_fn(CUPTI_DRIVER_TRACE_CBID_##name,1))
    TRACE(cuGraphLaunch);
    TRACE(cuGraphLaunch_ptsz);
    TRACE(cuStreamBeginCapture_v2);
    TRACE(cuStreamEndCapture);
    TRACE(cuGraphInstantiateWithFlags);
    TRACE(cuGraphInstantiate_v2);
    TRACE(cuEventSynchronize);
    TRACE(cuStreamSynchronize);
    TRACE(cuMemcpyHtoD_v2);
    TRACE(cuMemcpyDtoH_v2);
    TRACE(cuMemcpyHtoDAsync_v2);
    TRACE(cuMemcpyDtoHAsync_v2);
#undef TRACE
  }
  CHECK(cuptiActivityEnable_fn(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
  CHECK(cuptiActivityEnable_fn(CUPTI_ACTIVITY_KIND_MEMCPY));
  CHECK(cuptiActivityEnable_fn(CUPTI_ACTIVITY_KIND_MEMSET));
  pthread_t th;
  CHECK(pthread_create(&th,NULL,control,NULL));
  pthread_detach(th);
  note("loaded",version);
  return 1;
}
