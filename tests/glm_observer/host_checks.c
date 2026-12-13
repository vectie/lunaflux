// Pure MoonBit policy tests link without an interpreter. Any accidental ABI
// call is a failure. The shared-library build links python.c exclusively.
#include <stdint.h>
#include <stdlib.h>

#define HOST_TRAP(ret,name,args) ret lf_##name args { abort(); }
HOST_TRAP(uint64_t,mark,(void))
HOST_TRAP(void,pop,(uint64_t mark))
HOST_TRAP(uint64_t,none,(void))
HOST_TRAP(uint64_t,bool,(int b))
HOST_TRAP(uint64_t,text,(const char *s,int len))
HOST_TRAP(uint64_t,int,(int64_t n))
HOST_TRAP(uint64_t,double,(double n))
HOST_TRAP(uint64_t,import,(const char *module))
HOST_TRAP(uint64_t,attr,(uint64_t obj,const char *name))
HOST_TRAP(uint64_t,get,(uint64_t obj,uint64_t key))
HOST_TRAP(uint64_t,set,(uint64_t obj,uint64_t key,uint64_t value))
HOST_TRAP(uint64_t,truth,(uint64_t obj))
HOST_TRAP(uint64_t,number,(uint64_t obj,int64_t *out))
HOST_TRAP(uint64_t,error_obj,(int kind,uint64_t msg))
HOST_TRAP(uint64_t,error,(const char *msg))
HOST_TRAP(uint64_t,invoke,(uint64_t fn,uint64_t *args,int n,uint64_t kwargs))
HOST_TRAP(void,trim,(void))
HOST_TRAP(uint64_t,mallinfo,(void))
