// A pair of HB12 code segments owns 96 bits per lane. Host oracle
// packs 4 such pairs in 3 aligned vectors, column group first.
static void head_path(){
  constexpr int n=64640, k=5120, bytes=n*k/4*3;
  P w=alloc(bytes+4*n),alt=alloc(bytes+4*n),meta=alloc(32),pair=alloc(32);
  P hx=alloc(6*k*2),out=alloc(6*n*2);
  std::vector<unsigned> a(4*505*8*48),v(a.size());
  for(int strip=0;strip<80;strip++){
    for(auto& z:a)z=random_word();
    CHECK(cuMemcpyHtoD(w+strip*a.size()*4,a.data(),a.size()*4));
    for(int block=0;block<2020;block++){
      for(int lane=0;lane<32;lane++){
        unsigned tmp[12];
        for(int i=0;i<4;i++){
          auto s=a.data()+i*2020*96+block*96;
          auto word=[&](int j,int h){
            int b=lane*48+h*16;
            unsigned x=s[48*j+b/32];
            return (x>>(16-b%32))&65535u;
          };
          tmp[3*i]=word(0,0)*65536u+word(0,1);
          tmp[3*i+1]=word(0,2)*65536u+word(1,0);
          tmp[3*i+2]=word(1,1)*65536u+word(1,2);
        }
        for(int j=0;j<3;j++)std::memcpy(&v[block*384+j*128+lane*4],tmp+4*j,16);
      }
      CHECK(cuMemcpyHtoD(alt+(block*80+strip)*1536,v.data()+block*384,1536));
    }
  }
  randomize(w+bytes,4*n,0x83ff83ff,0x34003400);
  CHECK(cuMemcpyDtoD(alt+bytes,w+bytes,4*n));
  randomize(hx,6*k*2,0x83ff83ff,0x28002800);
  put(meta,std::vector<long long>{0,0,bytes,12});
  for(int r=1;r<=6;r++){
    put(pair,std::vector<long long>{0,0,0,r%2});
    std::string symbol="mat_head_tp_"+std::to_string(r);
    Job x={symbol.c_str(),505,1,1,128,{w,meta,hx,out,pair}};
    Job jobs[]={x,x}; jobs[1].args[0]=alt;
    compare(jobs,out,2*r*n,0,0,r);
  }
}

// Compare the complete selection + grouping chain. Sentinels guard
// unused rows, jobs and member slots in a single compact GPU allocation.
static void routing_path(){
  constexpr int cols=384, rows=6, picks=6*rows, ints=picks*12;
  P logits=alloc(4*cols*rows),bias=alloc(2*cols),visual=alloc(4*cols),tok=alloc(16*rows);
  P dst=alloc(ints*4),prob=dst+picks*4,eid=prob+picks*4,count=eid+picks*4,slots=count+picks*4;
  Job a={"select6",1,1,1,256,{logits,bias,dst,prob,visual,tok}};
  Job b={"group_experts",1,1,1,256,{dst,eid,count,slots,tok}};
  Job c={"select6_jobs",1,1,1,256,{logits,bias,dst,prob,visual,tok,eid,count,slots}};
  CUfunction fa,fb,fc;
  CHECK(cuModuleGetFunction(&fa,image[0],a.name));
  CHECK(cuModuleGetFunction(&fb,image[0],b.name));
  CHECK(cuModuleGetFunction(&fc,image[1],c.name));
  CUevent on,off;
  CHECK(cuEventCreate(&on,0)); CHECK(cuEventCreate(&off,0));
  for(int mode=0;mode<3;mode++){
    if(mode){
      randomize(logits,4*cols*rows,0x807fffff,0x40000000);
      randomize(bias,2*cols,0x83ff83ff,0x2c002c00);
      randomize(visual,4*cols,0x807fffff,0x3f800000);
    }
    for(int n=1;n<=rows;n++){
      std::vector<int> t(rows*4);
      t[3]=n;
      for(int j=0;j<n;j++)t[4*j]=(mode==2 && !(j%2))?129280:74;
      put(tok,t);a.y=n;
      std::vector<unsigned> gold(ints),observed(ints);
      std::vector<float> times[2];
      for(int r=0;r<=repeats;r++)for(int j=0;j<2;j++){
        bool rev=(r+j)%2;
        CHECK(cuMemsetD32(dst,0xcafebabe,ints));
        CHECK(cuEventRecord(on,nullptr));
        if(rev)c.run(fc);else {a.run(fa);b.run(fb);}
        CHECK(cuEventRecord(off,nullptr));CHECK(cuEventSynchronize(off));
        float ms;CHECK(cuEventElapsedTime(&ms,on,off));
        if(r)times[rev].push_back(ms);
        if(r==0||r==repeats){
          auto& h=r==0&&!rev?gold:observed;
          CHECK(cuMemcpyDtoH(h.data(),dst,ints*4));
          if(h!=gold){
            fprintf(stderr,"routing mismatch rows=%d mode=%d word=%zu\n",n,mode,
                    size_t(std::mismatch(gold.begin(),gold.end(),h.begin()).first-gold.begin()));
            exit(3);
          }
        }
      }
      for(auto& xs:times)std::sort(xs.begin(),xs.end());
      printf("route rows=%d mode=%d %.5f -> %.5f ms exact\n",n,mode,times[0][repeats/2],times[1][repeats/2]);
    }
  }
  CHECK(cuEventDestroy(on)); CHECK(cuEventDestroy(off));
}
