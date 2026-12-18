/* Offline replay only, paired with glm_route_trace.mbtx. The callback
 * records handles, never calls CUDA. The control thread transfers the
 * bounded log between requests, outside both GPU activity windows. */
#include <cuda.h>


static CUpti_SubscriberHandle route_subscriber;
static CUmodule route_module;
static CUcontext route_context;
static pthread_mutex_t route_lock = PTHREAD_MUTEX_INITIALIZER;
enum { layers = 42, capacity = 128, stride = 25 };
static int picks[layers][1 + capacity * stride];

static void CUPTIAPI observe_module(void *user, CUpti_CallbackDomain domain,
    CUpti_CallbackId id, const void *data) {
  (void)user;
  if (domain != CUPTI_CB_DOMAIN_DRIVER_API ||
      id != CUPTI_DRIVER_TRACE_CBID_cuModuleGetFunction) return;
  const CUpti_CallbackData *d = data;
  const cuModuleGetFunction_params *p = d->functionParams;
  if (d->callbackSite != CUPTI_API_EXIT || !p || !p->name ||
      strcmp(p->name,"glm_routed_3_group") != 0 ||
      *(const CUresult *)d->functionReturnValue != CUDA_SUCCESS) return;
  pthread_mutex_lock(&route_lock);
  route_context = d->context;
  route_module = p->hmod;
  pthread_mutex_unlock(&route_lock);
}

static int route_subscribe(void) {
  return checked(cuptiSubscribe(&route_subscriber, observe_module, NULL)) &&
    checked(cuptiEnableCallback(1, route_subscriber, CUPTI_CB_DOMAIN_DRIVER_API,
                                CUPTI_DRIVER_TRACE_CBID_cuModuleGetFunction));
}

static int write_routes(unsigned window) {
  char path[640];
  snprintf(path,sizeof(path),"%s/routes-%u.csv",root,window);
  FILE *f = fopen(path,"wx");
  if (!f) return 0;
  int ok = 1;
  for (int l=0;l<layers;l++) {
    int passes = picks[l][0];
    if (passes<1 || passes>capacity || passes!=picks[0][0]) { ok=0; break; }
    for (int i=0;i<passes;i++) {
      const int *r=picks[l]+1+i*stride;
      if (r[0]<1 || r[0]>64 || r[0]!=picks[0][1+i*stride]) { ok=0; break; }
      fprintf(f,"%d,%d,%d",i,l+3,r[0]);
      if (r[0]<=3) for (int j=1;j<=8*r[0];j++) {
        if (r[j]<0 || r[j]>=288) ok=0;
        fprintf(f,",%d",r[j]);
      }
      fputc('\n',f);
    }
  }
  if (ferror(f) || !ok) ok=0;
  return fclose(f)==0 && ok;
}

static int route_transfer(unsigned window) {
  pthread_mutex_lock(&route_lock);
  CUcontext ctx=route_context;
  CUmodule mod=route_module;
  pthread_mutex_unlock(&route_lock);
  if (!ctx || !mod || cuCtxPushCurrent(ctx)!=CUDA_SUCCESS) return 0;
  CUdeviceptr ptr;
  size_t bytes = 0;
  CUcontext popped;
  int ok=cuModuleGetGlobal(&ptr,&bytes,mod,"lf_route_log")==CUDA_SUCCESS &&
         bytes==sizeof(picks);
  if (ok && window) ok=cuMemcpyDtoH(picks,ptr,bytes)==CUDA_SUCCESS;
  if (ok && !window) ok=cuMemsetD8(ptr,0,bytes)==CUDA_SUCCESS &&
                          cuCtxSynchronize()==CUDA_SUCCESS;
  if (cuCtxPopCurrent(&popped)!=CUDA_SUCCESS || popped!=ctx || !ok) return 0;
  return !window || write_routes(window);
}
