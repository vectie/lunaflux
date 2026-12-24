// Compare the real three-row MTP plan with the scalar attention oracle.
// Allocate exactly the advertised rows. Include untouched peer channels.
static void draft_width_check(bool fixed_three){
  P w=alloc(128*5120*2),input=alloc(5*5120*2),gate=alloc(5*128*2);
  randomize(w,128*5120*2,0x83ff83ff,0x28002800);
  randomize(input,5*5120*2,0x807f807f,0x3a003a00);
  execute(0,{"f16mv_mtp_gate_5",32,1,1,128,{input,w,gate}});
  std::vector<unsigned> old(3*128/2),now(old.size());
  CHECK(cuMemcpyDtoH(old.data(),gate,old.size()*4));
  P narrow=alloc(3*128*2);
  execute(1,{"f16mv_mtp_gate_3",32,1,1,128,{input,w,narrow}});
  CHECK(cuMemcpyDtoH(now.data(),narrow,now.size()*4));
  if(now!=old)exit(56);
  P ring=alloc(1024*512*2),sink=alloc(64*4);
  randomize(ring,1024*512*2,0x807f807f,0x3c003c00);
  for(int r:{3,5}){
    if(fixed_three && r==5)continue;
    const int bytes=r*32768*2;
    P src=alloc(bytes),q=alloc(bytes),out=alloc(bytes),tok=alloc(16*r),dkv=alloc(r*512*2);
    randomize(src,bytes,0x807f807f,0x3b803b80);
    randomize(dkv,r*512*2,0x807f807f,0x3c003c00);
    for(int side:{0,1})for(int pos:{1,127,128,1025}){
      std::vector<int> t(r*4);
      for(int i=0;i<r;i++){t[4*i]=(side+1)<<20;t[4*i+1]=pos+i;t[4*i+3]=r;}
      put(tok,t);
      std::vector<unsigned> a(bytes/4),b(a.size());
      for(int j:{0,1}){
        CHECK(cuMemcpyDtoD(q,src,bytes));CHECK(cuMemsetD32(out,0xa5a5a5a5,bytes/4));
        const bool oracle=!fixed_three && r==3&&!j;
        execute(oracle?1:j,{oracle?"mtp_attend":"mtp_attend_quad",oracle?64:8,r,1,256,
                            {tok,q,ring,dkv,sink,out}});
        CHECK(cuMemcpyDtoH(j?b.data():a.data(),out,bytes));
      }
      if(fixed_three){if(a!=b)exit(60);continue;}
      // Scalar and quad QK reductions use different lane orders. Calibrate
      // both widths against scalar and separately require frozen W5 parity.
      if(r==5 && a!=b)exit(57);
      if(r==5){
        CHECK(cuMemcpyDtoD(q,src,bytes));CHECK(cuMemsetD32(out,0xa5a5a5a5,bytes/4));
        execute(0,{"mtp_attend",64,r,1,256,{tok,q,ring,dkv,sink,out}});
        CHECK(cuMemcpyDtoH(a.data(),out,bytes));
      }
      double err=0,energy=0;
      size_t diff=0;
      for(size_t i=0;i<a.size();i++){
        if((i%16384)/8192!=side){if(a[i]!=0xa5a5a5a5u||a[i]!=b[i])exit(58);continue;}
        for(int j:{0,16}){
          unsigned u=(a[i]>>j)<<16,v=(b[i]>>j)<<16;
          float x,y;
          std::memcpy(&x,&u,4);std::memcpy(&y,&v,4);
          err+=double(x-y)*(x-y);energy+=double(x)*x;
          diff+=u!=v;
        }
      }
      double rel=std::sqrt(err/energy);
      printf("attention %d %d %d mismatches=%zu rel=%.8g\n",r,side,pos,diff,rel);
      if(!std::isfinite(rel)||rel>0.003)exit(59);
    }
  }
  puts(fixed_three?"fixed W3 and dynamic W3 exact":"gate and deployed width exact, scalar accuracy checked for 16 shapes");
}
