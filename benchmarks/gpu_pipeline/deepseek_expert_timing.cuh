// One group of 36 disjoint experts with the deployed matrix dimensions.
// Fix the member order for byte comparisons. Include the ragged half tiles
// that a nonuniform histogram produces, as well as six-row verification.
static void expert_timing(bool decode,int stripe,bool overlap=false) {
  if(stripe!=0 && stripe!=2 && stripe!=8)exit(32);
  constexpr int jobs=36,h=5120,k=1152,ms=jobs*3;
  constexpr int max_bytes=h*k*8/16, stride=max_bytes+4*h;
  const int rows=decode?6:jobs*32/6;
  P weights=alloc(ms*stride), desc=alloc(ms*32), pair=alloc(32);
  P packed=stripe?alloc(ms*stride):weights;
  P act=alloc(rows*14*h*2), out=alloc(rows*14*4*k*4);
  P expert=alloc(jobs*4), meta=alloc(jobs*4), slots=alloc(jobs*32*4);
  for(int i=0;i<ms;i++){
    randomize(weights+i*stride,max_bytes,~0u,0);
    randomize(weights+i*stride+max_bytes,4*h,0x83ff83ff,0x28002800);
  }
  randomize(act,rows*14*h*2,decode?0x83ff83ff:0x8f8f8f8f,decode?0x28002800:0x30303030);
  std::vector<int> id(jobs),m(jobs),p(jobs*32);
  for(int i=0;i<jobs;i++)id[i]=i;
  put(expert,id);
  for(int hb:{5,6,8}){
    if(!decode && hb==8)continue;
    std::vector<long long> d;
    for(int i=0;i<ms;i++){
      long long b=i*stride;
      d.insert(d.end(),{b,b+max_bytes,b+max_bytes+2*h,hb});
      // Host oracle for [K16,N16,words] -> [N-group,K16,N-inner,words].
      // Repack before timing. Scale vectors do not change.
      if(stripe){
        int ns=(i%3==2?h:k)/16,ks=(i%3==2?k:h)/16,bytes=hb*16*stripe;
        std::vector<unsigned char> src(stride),dst(stride);
        CHECK(cuMemcpyDtoH(src.data(),weights+b,stride));
        for(int n=0;n<ns/stripe;n++)
          for(int q=0;q<ks;q++)
            std::memcpy(dst.data()+(n*ks+q)*bytes,src.data()+(q*(ns/stripe)+n)*bytes,bytes);
        std::memcpy(dst.data()+max_bytes,src.data()+max_bytes,4*h);
        put(packed+b,dst);
      }
    }
    put(desc,d);
    if(overlap){
      // Keep grid height at six potential experts per row (including
      // inactive jobs). Each row reuses 0, 2 or all of its predecessor's
      // six experts. HB8 simulates the three live MTP slots.
      for(int n=1;n<=6;n++)for(int shared:{0,2,6}){
        if(hb==8 && (n!=5 || shared==6))continue;
        if(n==1 && shared)continue;
        std::fill(m.begin(),m.end(),0);
        std::fill(id.begin(),id.end(),-1);
        int used=0,live=hb==8?3:6;
        for(int r=0;r<n;r++)for(int slot=0;slot<live;slot++){
          int e=slot<shared && r>0?slot:used++;
          id[e]=e;p[e*8+m[e]++]=r*6+slot;
        }
        put(expert,id);put(meta,m);put(slots,p);
        for(bool gu:{true,false}){
          std::string sym=std::string(gu?"mat_moe_gu_hb":"mat_moe_hb")+std::to_string(hb);
          Job job={sym.c_str(),gu?9:40,gu?n*24:n*6,gu?2:1,128,
                   {weights,desc,expert,meta,slots,act,out}};
          if(!gu)job.args.push_back(pair);
          Job ab[]={job,job};
          compare(ab,out,(gu?14*4*k*4:7*h*2)*n,0,0,used);
        }
      }
      continue;
    }
    for(int count:{1,16,32}){
      if(decode!=(count==1))continue;
      for(int i=0;i<jobs;i++){
        m[i]=decode?1:((i*count)<<6)|count;
        for(int j=0;j<count;j++)p[i*(decode?8:count)+j]=j*jobs+i;
      }
      put(meta,m);put(slots,p);
      for(bool gu:{true,false}){
        std::string symbol=decode?(gu?"mat_moe_gu_hb":"mat_moe_hb"):"mat_moe_prefill_u8_hb";
        symbol+=std::to_string(hb);
        Job job={symbol.c_str(),gu?9:40,gu&&decode?jobs*4:jobs,gu?2:1,128,
                 {weights,desc,expert,meta,slots,act,out}};
        if(!decode || !gu)job.args.push_back(pair);
        Job jobs_ab[]={job,job};
        jobs_ab[1].args[0]=packed;
        size_t width=gu?(decode?14*4*k*4:14*2*k*2):7*h*2;
        compare(jobs_ab,out,width*jobs*count/6,0,0,count);
      }
    }
  }
}
