// Time one rank's actual transform -> split -> merge launches in a CUDA
// graph. wq_b is direct. One pass rotates all five weights to avoid a
// resident microbenchmark. Each projection has its own synthetic input.
// Include unused rank halves, all split partials and output guards in parity.
static void projection_pair(const std::string& mode) {
  // Reduced splits use separately compiled Slice::s, with a matching
  // physical launch height. Compare final output, not different partials.
  const int slices=mode=="split8"?8:mode=="split4"?4:16;
  const bool reduced=slices!=16;
  const bool small=mode=="proj-small",detail=mode=="proj-detail";
  // Inputs are independent. Remove only the last operation from four
  // projections, retaining all transforms and the direct Q-B as controls.
  const bool split_cost=mode=="cost-split";
  const bool cost=split_cost || mode=="cost-merge";
  // A burst uses one version for a full block of passes. This limits
  // carry-over from the other module's cache policy at the AB boundary.
  const int passes=(cost || reduced || mode=="proj-burst")?16:1;
  constexpr int rows=6, guard=128;
  struct Site {
    const char* name;
    int k,n,z;
    P b,m,x,hx,out,tmp;
    size_t outbytes,parts;
  };
  P ids=alloc(6*rows*4),token=alloc(rows*16),link=alloc(32);
  CUstream stream;
  CHECK(cuStreamCreate(&stream,CU_STREAM_NON_BLOCKING));
  double six[5][2]={};
  for(int bits:{10,8}){
    if(cost && bits!=10)continue;
    std::vector<Site> sites;
    auto add=[&](const char* name,int k,int n,int z,int hb){
      size_t bytes=size_t(k)*n*hb/16, stride=bytes+2*(k+n);
      P b=alloc(z*stride),m=alloc(z*32),x=alloc(rows*z*k*2),hx=alloc(rows*z*k*2);
      std::vector<long long> desc;
      for(int i=0;i<z;i++){
        long long off=i*stride;
        desc.insert(desc.end(),{off,off+(long long)bytes,off+(long long)bytes+2*k,hb});
        randomize(b+off,bytes,~0u,0);
        randomize(b+off+bytes,2*(k+n),0x83ff83ff,0x34003400);
      }
      put(m,desc);
      randomize(x,rows*z*k*2,0x807f807f,0x3b003b00);
      size_t ob=rows*z*n*(k==8192?4:2),pb=n==32768?0:rows*z*n*16*4;
      sites.push_back({name,k,n,z,b,m,x,hx,alloc(ob+guard),alloc(pb+guard),ob,pb});
    };
    add("qa",5120,1280,1,bits);
    add("qb",1280,32768,1,bits);
    add("kv",5120,512,1,bits);
    add("oa",4096,1024,8,bits);
    add("ob",8192,5120,1,bits);
    if(bits==10 && (detail || small))add("index",1280,4096,1,12);
    for(int rank:{0,1})for(int r=1;r<=rows;r++){
      if(cost && r!=rows)continue;
      if(bits==8 && r!=5)continue;
      if(small && (rank!=1 || (bits==10 && r!=6)))continue;
      put(link,std::vector<long long>{0,0,0,rank});
      std::vector<int> tokens(rows*4);
      tokens[0]=(rank+1)<<20;tokens[3]=r;put(token,tokens);
      std::vector<std::vector<unsigned>> gold;
      size_t changed=0,values=0;
      double max_rel=0;
      auto verify=[&](bool reference,int side){
        size_t i=0;
        for(auto& s:sites)for(bool partial:{false,true}){
          size_t bytes=(partial?s.parts:s.outbytes)+guard;
          std::vector<unsigned> a(bytes/4);
          CHECK(cuMemcpyDtoH(a.data(),partial?s.tmp:s.out,bytes));
          // A missing producer must leave its entire destination intact.
          bool skipped=cost && s.parts && (partial ? (split_cost && side) : (split_cost || side));
          if(skipped){
            unsigned init=partial?0xc3c3c3c3u:0xa5a5a5a5u;
            if(!std::all_of(a.begin(),a.end(),[init](unsigned v){return v==init;}))exit(51);
            if(reference)gold.emplace_back();
          }else if(reference){
            if(!partial && std::all_of(a.begin(),a.end(),[](unsigned v){return v==0xa5a5a5a5u;}))exit(45);
            gold.push_back(a);
          }else if(reduced && side){
            const auto& ref=gold.at(i);
            const size_t active=partial?s.parts*r*slices/(rows*16*4):s.outbytes*r/(rows*4);
            for(size_t u=active;u<a.size();u++)if(a[u]!=(partial?0xc3c3c3c3u:0xa5a5a5a5u))exit(47);
            if(!partial){
              double energy=0,error=0;
              for(size_t u=0;u<active;u++){
                if(ref[u]==0xa5a5a5a5u){if(a[u]!=ref[u])exit(48);continue;}
                int width=s.k==8192?32:16;
                for(int shift=0;shift<32;shift+=width){
                  unsigned v=a[u]<<(32-width-shift),w=ref[u]<<(32-width-shift);
                  if(width==16){v&=0xffff0000u;w&=0xffff0000u;}
                  float x,y;
                  std::memcpy(&x,&v,4);std::memcpy(&y,&w,4);
                  if(!std::isfinite(x)||!std::isfinite(y))exit(49);
                  if(v!=w)changed++;
                  values++;
                  energy+=double(y)*y;error+=double(x-y)*(x-y);
                }
              }
              if(!(energy>0))exit(50);
              max_rel=std::max(max_rel,std::sqrt(error/energy));
            }
          }else if(a!=gold.at(i)){
            auto pos=std::mismatch(a.begin(),a.end(),gold[i].begin()).first-a.begin();
            fprintf(stderr,"mismatch %s hb=%d rank=%d rows=%d partial=%d word=%zu\n",
                    s.name,bits,rank,r,partial,size_t(pos));
            exit(46);
          }
          i++;
        }
      };
      CUgraphExec exec[2];
      CUevent ev[7];
      for(size_t i=0;i<=sites.size();i++)CHECK(cuEventCreate(&ev[i],0));
      std::vector<std::vector<float>> us[2];
      for(int side:{0,1}){
        us[side].resize(sites.size()+1);
        CHECK(cuStreamBeginCapture(stream,CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
        auto run=[&](const Job& job){
          CUfunction fn;
          CHECK(cuModuleGetFunction(&fn,image[side],job.name));
          void *p[8];
          for(size_t i=0;i<job.args.size();i++)p[i]=(void*)&job.args[i];
          CHECK(cuLaunchKernel(fn,job.x,job.y,job.z,128,1,1,0,stream,p,nullptr));
        };
        if(detail)CHECK(cuEventRecordWithFlags(ev[0],stream,CU_EVENT_RECORD_EXTERNAL));
        size_t i=0;
        for(auto& s:sites){
          run({"transform_h",s.k/128,r,s.z,128,{s.b,s.m,ids,s.x,s.hx,token}});
          std::string suffix=std::to_string(r)+"_hb"+std::to_string(s.n==4096?12:bits);
          if(s.n==32768){
            run({("mat_wqb_tp_"+suffix).c_str(),128,1,1,128,{s.b,s.m,s.hx,s.out,link}});
          }else{
            if(!(split_cost && side))
              run({("mat_split_"+suffix).c_str(),s.n/128,side?slices:16,s.z,128,{s.b,s.m,ids,s.hx,s.tmp,link}});
            if(!split_cost && !(cost && side))
              run({"mat_merge",s.n/128,r,s.z,128,{s.b,s.m,ids,s.tmp,s.out,link}});
          }
          if(detail)CHECK(cuEventRecordWithFlags(ev[++i],stream,CU_EVENT_RECORD_EXTERNAL));
        }
        CUgraph graph;
        CHECK(cuStreamEndCapture(stream,&graph));
        CHECK(cuGraphInstantiate(&exec[side],graph,0));
        CHECK(cuGraphDestroy(graph));
      }
      const int rounds=small || detail?1:5;
      for(int trial=0;trial<rounds;trial++){
        gold.clear();changed=values=0;max_rel=0;
        for(auto& v:us)for(auto& a:v)a.clear();
        for(int t=0;t<=repeats;t++)for(int j=0;j<2;j++){
          int side=(t+j)&1;
          if(t==0 || t==repeats)for(auto& s:sites){
            CHECK(cuMemsetD32Async(s.out,0xa5a5a5a5,(s.outbytes+guard)/4,stream));
            CHECK(cuMemsetD32Async(s.tmp,0xc3c3c3c3,(s.parts+guard)/4,stream));
          }
          if(!detail)CHECK(cuEventRecord(ev[0],stream));
          for(int pass=0;pass<passes;pass++)CHECK(cuGraphLaunch(exec[side],stream));
          if(!detail)CHECK(cuEventRecord(ev[sites.size()],stream));
          CHECK(cuStreamSynchronize(stream));
          if(!t || t==repeats)verify(!t&&!side,side);
          if(t)for(size_t i=detail?0:sites.size();i<=sites.size();i++){
            float ms;
            CHECK(cuEventElapsedTime(&ms,ev[i==sites.size()?0:i],ev[std::min(i+1,sites.size())]));
            us[side][i].push_back(1000*ms/passes);
          }
        }

        for(size_t i=0;i<=sites.size();i++){
          if(!detail && i!=sites.size())continue;
          for(int side:{0,1})std::sort(us[side][i].begin(),us[side][i].end());
          if(cost){
            printf("%s %d %d %.3f %.3f\n",mode.c_str(),rank,trial,
                   us[0][i][repeats/2],us[1][i][repeats/2]);
            continue;
          }
          if(!detail && r==6)for(int side:{0,1})six[trial][side]+=us[side][i][repeats/2]*0.5;
          if(reduced){
            printf("slices %d %d %d %d %d %.3f %.3f %zu %zu %.8g\n",slices,bits,rank,r,trial,
                   us[0][i][repeats/2],us[1][i][repeats/2],changed/2,values/2,max_rel);
            continue;
          }
          printf("pair %d %d %d %s %.3f %.3f exact\n",bits,rank,r,
                 i==sites.size()?"all":sites[i].name,us[0][i][repeats/2],us[1][i][repeats/2]);
        }
      }
      for(auto& executable:exec)CHECK(cuGraphExecDestroy(executable));
      for(size_t i=0;i<=sites.size();i++)CHECK(cuEventDestroy(ev[i]));
    }
  }
  if(!cost && !reduced && !small && !detail)for(int i=0;i<5;i++)
    printf("tokens=6 rows=6 trial=%d old_us=%.4f new_us=%.4f bitwise=true maxabs=0 oracle_maxabs=0\n",i,six[i][0],six[i][1]);
  CHECK(cuStreamDestroy(stream));
}
