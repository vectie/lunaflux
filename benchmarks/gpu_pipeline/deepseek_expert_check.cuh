// Untimed comparison of the real grouping and projection symbols. Histogram
// atomics may reorder members, so compare coverage and final destinations.
static void expert_equivalence(int reference_tile,int candidate_tile){
  constexpr int rows=129,picks=rows*6,h=5120,half=1152;
  const int ends[]={1,32,33,63,64,65};
  std::vector<int> ids(picks);
  for(int r=0;r<rows;r++)for(int j=0;j<6;j++)
    ids[r*6+j]=r<ends[j]?j:383-j;
  P token=alloc(16),route=alloc(picks*4),pair=alloc(32);
  put(token,std::vector<int>{0,0,0,rows});put(route,ids);
  P eid[2],meta[2],slots[2],output[2];
  int capacity[2],tiles[2]={reference_tile,candidate_tile};
  for(int rev:{0,1}){
    int width=tiles[rev], bits=width==64?7:6;
    int cap=capacity[rev]=std::min(picks,384+picks/width);
    eid[rev]=alloc(cap*4);
    meta[rev]=alloc(cap*4);
    slots[rev]=alloc(picks*4);
    output[rev]=alloc(rows*7*h*2,0x42424242);
    execute(rev,{width==64?"group_experts_prefill64":"group_experts_prefill",1,1,1,256,
                 {route,eid[rev],meta[rev],slots[rev],token}});
    std::vector<int> experts(cap),m(cap),pick(picks),seen(picks);
    CHECK(cuMemcpyDtoH(experts.data(),eid[rev],4*cap));
    CHECK(cuMemcpyDtoH(m.data(),meta[rev],4*cap));
    CHECK(cuMemcpyDtoH(pick.data(),slots[rev],4*picks));
    int count=0,expected=0;
    for(int end:ends)expected+=(end+width-1)/width+(rows-end+width-1)/width;
    for(int job=0;job<cap;job++)if(experts[job]!=-1){
      int base=m[job]>>bits,n=m[job]&((1<<bits)-1);
      if(base<0||n<=0||n>width||base+n>picks)exit(17);
      count++;
      for(int j=0;j<n;j++){
        int s=pick[base+j];
        if(s<0||s>=picks||ids[s]!=experts[job]||seen[s]++)exit(18);
      }
    }
    if(count!=expected||std::count(seen.begin(),seen.end(),1)!=picks)exit(19);
    printf("tile %d: %d jobs, all %d picks accounted for\n",width,count,picks);
  }
  P act=alloc(rows*12*h);
  randomize(act,rows*12*h,0x8f8f8f8f,0x30303030);
  for(int hb:{5,6}){
    int tr=h*half*hb/16,stride=tr+4*h;
    P w=alloc(stride*3),m=alloc(384*3*32);
    std::vector<long long> desc;
    for(int i=0;i<384*3;i++){
      int base=i%3*stride;
      desc.insert(desc.end(),{base,base+tr,base+tr+2*h,hb});
    }
    put(m,desc);
    for(int b=0;b<3;b++){
      randomize(w+b*stride,tr,~0u,0);
      randomize(w+b*stride+tr,4*h,0x83ff83ff,0x28002800);
    }
    for(int rank:{0,1}){
      put(pair,std::vector<long long>{0,0,0,rank});
      for(int planes:{2,1}){
        for(int rev:{0,1}){
          std::string name=(tiles[rev]==64?"mat_moe_prefill64_u8_hb":"mat_moe_prefill_u8_hb")+std::to_string(hb);
          CHECK(cuMemsetD32(output[rev],0x42424242,rows*7*h/2));
          execute(rev,{name.c_str(),planes==2?9:40,capacity[rev],planes,128,
                       {w,m,eid[rev],meta[rev],slots[rev],act,output[rev],pair}});
        }
        exact(planes==2?"expert Gate/Up":"expert Down",output[0],output[1],rows*7*h*2);
      }
      printf("HB%d rank %d: Gate/Up and Down bit exact\n",hb,rank);
    }
  }
}
