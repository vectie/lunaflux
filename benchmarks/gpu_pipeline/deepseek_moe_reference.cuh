// Offline comparison against the external x3ld_epi ABI. No vendor source
// or objects are included in the repository. Time the two projections and
// their fused epilogues only, with the same picks and weight packets.
static void external_pair(CUstream stream,CUmodule* image,int hb,int rank,int used,
                          const vector<long long>& desc,const vector<int>& expected,
                          P base,P mat,P ids,P x,P hx,P tok){
  const size_t start=pool.size();
  constexpr int R=6,Q=7,rows=R*Q,E=385;
  struct Epi {
    P pick,sv0,sv1,sd,xd,y,w,out,ticket;
    int count;float clip;int act;
  };
  static_assert(sizeof(Epi)==88);
  vector<int> picks,members(rows*R,-1),uids(rows,0),formats(E,hb),counts(E);
  vector<float> weights;
  formats[384]=10;
  for(int r=0;r<R;r++)for(int s=0;s<Q;s++){
    int e=s==6?384:expected[6*r+s],job=e==384?used:e;
    picks.push_back(e);weights.push_back(s==6?1.0f:0.25f);
    uids[job]=e;members[job*R+counts[e]++]=r*32+s;
  }
  auto upload=[](const auto& v){P p=alloc(v.size()*sizeof(v[0]));put(p,v);return p;};
  P pick=upload(picks),wt=upload(weights),uids_d=upload(uids),n_d=upload(vector<int>{used+1});
  P members_d=upload(members),fmt=upload(formats);
  P tp[3],sv[3]={alloc(E*I*2),alloc(E*I*2),alloc(E*H*2)},sd=alloc(E*I*2);
  for(int j=0;j<3;j++){
    vector<P> ptr(E);
    for(int k=0;k<=used;k++){
      int e=k==used?384:k,idx=4*(3*e+j),n=j==2?H:I;
      ptr[e]=base+desc[idx];
      CU(cuMemcpyDtoD(sv[j]+e*n*2,base+desc[idx+2]+(j==2?0:rank*I*2),n*2));
      if(j==2)CU(cuMemcpyDtoD(sd+e*I*2,base+desc[idx+1]+rank*I*2,I*2));
    }
    tp[j]=upload(ptr);
  }
  put(ids,expected);
  CUfunction transform;
  CU(cuModuleGetFunction(&transform,image[0],"transform_h"));
  void* args[]={&base,&mat,&ids,&x,&hx,&tok};
  CU(cuLaunchKernel(transform,40,R,14,128,1,1,0,stream,args,nullptr));
  CU(cuStreamSynchronize(stream));
  vector<_Float16> mixed(rows*H*2),gate(rows*H),up(rows*H);
  CU(cuMemcpyDtoH(mixed.data(),hx,mixed.size()*2));
  for(int p=0;p<rows;p++)for(int j=0;j<H;j++){
    gate[p*H+j]=static_cast<_Float16>(float(mixed[2*p*H+j])*0.08838834764831845f);
    up[p*H+j]=static_cast<_Float16>(float(mixed[(2*p+1)*H+j])*0.08838834764831845f);
  }
  P xg=upload(gate),xu=upload(up),xd=alloc(rows*I*2),y=alloc(rows*H*4);
  P z=alloc(8*rows*I*4),out=alloc(R*H*4),ticket=alloc(rows*9*4);
  CUfunction fn[2];Graph graph;
  CU(cuModuleGetFunction(fn,image[1],"dsv41_x3ld_epi_gu_1_2_10"));
  CU(cuModuleGetFunction(fn+1,image[1],"dsv41_x3ld_epi_dn_1_2_10"));
  CU(cuStreamBeginCapture(stream,CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
  graph.mark(stream);
  for(int d=0;d<2;d++){
    P x0=d?xd:xg,x1=d?xd:xu,t0=tp[d?2:0],t1=tp[d?2:1];
    int k=d?I:H,n=d?H:I,p=rows,sk=d?1:4,m=R,q=Q;
    Epi ep=d?Epi{pick,sv[2],0,0,0,y,wt,out,ticket,E,0,0}
            :Epi{pick,sv[0],sv[1],sd,xd,0,0,0,ticket,E,10,1};
    void* a[]={&x0,&x1,&t0,&t1,&fmt,&fmt,&uids_d,&n_d,&members_d,&z,&k,&n,&p,&sk,&m,&q,&ep};
    CU(cuLaunchKernel(fn[d],n/128,d?1:8,rows,128,1,1,0,stream,a,nullptr));
    graph.mark(stream);
  }
  CUgraph g;CU(cuStreamEndCapture(stream,&g));
  CU(cuGraphInstantiate(&graph.exec,g,0));CU(cuGraphDestroy(g));
  // Check initialization and ticket recycling ahead of the single timed pass.
  vector<float> prev;
  for(int i=0;i<2;i++){
    CU(cuMemsetD32Async(out,0x7fc00000,R*H,stream));
    CU(cuGraphLaunch(graph.exec,stream));CU(cuStreamSynchronize(stream));
    vector<float> v(R*H);CU(cuMemcpyDtoH(v.data(),out,v.size()*4));
    vector<int> t(rows*9);CU(cuMemcpyDtoH(t.data(),ticket,t.size()*4));
    if(any_of(t.begin(),t.end(),[](int a){return a!=0;}))exit(33);
    double energy=0;for(auto f:v)energy+=double(f)*f;
    if(!isfinite(energy)||energy<1.e-12||(!prev.empty() && prev!=v))exit(34);
    prev=v;
  }
  printf("external %d %d %.3f %.3f stable\n",hb,used,us(graph.marks[0],graph.marks[1]),us(graph.marks[1],graph.marks[2]));
  graph.release();
  while(pool.size()>start){CU(cuMemFree(pool.back().p));pool.pop_back();}
}
