// Untimed device check. Both modules use the same live input. A completed
// peer and distinct RX contents replace the NIC, without starting a service.
static void reduce_equivalence(){
  constexpr int h=5120, slot=8*1024*1024, stride=2*h, stripe=slot/stride;
  constexpr int capacity=2048;
  const P pair=alloc(32),tx=alloc(slot),rx=alloc(2*slot),db=alloc(32);
  const P received=alloc(sizeof(P));
  const P tok=alloc(16),sv=alloc(stride),desc=alloc(32);
  const P mix=alloc(100*capacity),weights=alloc(24*capacity),partial=alloc(7*stride*capacity);
  const P old=alloc(4*h*capacity),next=alloc(4*h*capacity),wire=alloc(stride*capacity);
  const P x0=alloc(4*stride*capacity),x1=alloc(4*stride*capacity);
  randomize(sv,stride,0x83ff83ff,0x34003400);
  randomize(rx,2*slot,0x807f807f,0x3f003f00);
  randomize(partial,7*stride*capacity,0x807f807f,0x3f003f00);
  randomize(mix,100*capacity,0x807fffff,0x3e000000);
  std::vector<float> prob(capacity*6);
  for(auto& v:prob)v=float(random_word()%7)/32.f;
  put(weights,prob);
  for(int rows:{127,762,stripe+1,1307,capacity})for(int expert:{0,1}){
    put(pair,std::vector<P>{tx,rx,db,P(expert)});
    randomize(x0,4*stride*rows,0x807f807f,0x3f003f00);
    CHECK(cuMemcpyDtoD(x1,x0,4*stride*rows));
    if(expert)execute(0,{"combine_tp",20,rows,1,256,{partial,weights,old}});
    else {
      randomize(old,4*h*rows,0x807fffff,0x3f000000);
      CHECK(cuMemcpyDtoD(next,old,4*h*rows));
    }
    // Keep the legacy wire bytes for every channel before applying any sum.
    for(int start=0;start<rows;start+=512){
      int n=std::min(512,rows-start);
      put(tok,std::vector<int>{0,0,0,n});
      execute(0,{"tp_sum_bf16_pack_0",5,n,1,128,{pair,tok,old+start*4*h}});
      CHECK(cuMemcpyDtoD(wire+stride*start,tx,stride*n));
    }
    int seq=expert;
    for(int start=0;start<rows;start+=stripe){
      int n=std::min(stripe,rows-start);
      const P local=next+4*h*start,x=x1+4*stride*start,p=mix+100*start;
      put(tok,std::vector<int>{0,0,0,rows});
      put(db,std::vector<int>{seq,0,seq+1,0,seq});
      CHECK(cuMemsetD32(tx,0xa5a5a5a5,slot/4));
      if(expert)
        execute(1,{"tp_expert_pack",20,n,1,256,{pair,partial+7*stride*start,weights+24*start,local}});
      else execute(1,{"tp_sum_bf16_pack_0",5,n,1,128,{pair,tok,local}});
      exact("BF16 payload",wire+stride*start,tx,n*stride);
      execute(1,{"tp_publish_bf16",1,n,1,32,{pair,received}});
      int header[5];CHECK(cuMemcpyDtoH(header,db,sizeof header));++seq;
      if(header[0]!=seq||header[1]!=n*stride||header[4]!=seq)exit(14);
      P address;CHECK(cuMemcpyDtoH(&address,received,sizeof address));
      if(address!=rx+(seq&1)*slot)exit(16);
      unsigned guard;CHECK(cuMemcpyDtoH(&guard,tx+n*stride,sizeof guard));
      if(guard!=0xa5a5a5a5u)exit(15);
      // Match each peer row to the same global row on the reference path.
      // The original addition has no dependence on its launcher stripe.
      put(tok,std::vector<int>{0,0,0,n});
      execute(0,{"tp_sum_bf16_add_0",5,n,1,128,{pair,tok,old+4*h*start}});
      // Flip the doorbell after the reference add. Only the saved RX
      // address is valid for this consumer, even across a parity change.
      put(db,std::vector<int>{seq,0,seq,0,seq^1});
      if(expert)execute(1,{"tp_expert_scatter",20,n,1,256,{received,local,x,p}});
      else execute(1,{"mat_reduce_scatter",40,n,1,128,{received,sv,desc,local,x,p}});
    }
    if(expert)execute(0,{"scatter_f32",20,rows,1,256,{x0,mix,old}});
    else execute(0,{"mat_finish_scatter",40,rows,1,128,{sv,desc,old,x0,mix}});
    exact("residual",x0,x1,4*stride*rows);
    printf("%s: payload, publication, alternating slots and residual exact (%d rows)\n",
           expert?"experts":"attention",rows);
  }
}
