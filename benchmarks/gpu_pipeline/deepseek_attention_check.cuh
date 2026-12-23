// Compare both the in-place query rotation and the complete output, including
// the untouched remote heads. Vary every BF16 lane to catch fragment swaps.
static void attention_equivalence(){
  constexpr int limit=1024, stride=65536;
  P tok=alloc(limit*16), window=alloc((limit+128)*1024);
  P pooled=alloc(limit*1024), sel=alloc(limit*2048), sink=alloc(64*4);
  P q[2]={alloc(limit*stride),alloc(limit*stride)};
  P out[2]={alloc(limit*stride),alloc(limit*stride)};
  randomize(window,(limit+128)*1024,0x807f807f,0x3e803e80);
  randomize(pooled,limit*1024,0x807f807f,0x3e803e80);
  randomize(sink,64*4,0x807fffff,0x3f000000);
  struct Shape {int rows,start,ratio; bool replay;};
  // Partial tile, pooled keys, linear KV arena and ring wrap on replay.
  const Shape cases[]={{127,0,0,false},{129,911,4,false},
                       {1024,0,128,false},{127,980,1,true}};
  for(auto [rows,start,ratio,replay]:cases)for(int rank:{0,1}){
    std::vector<int> t(rows*4),indices(rows*512);
    for(int r=0;r<rows;r++){
      t[4*r]=(rank+1)<<20;t[4*r+1]=start+r;
      t[4*r+2]=ratio;t[4*r+3]=rows;
      for(int j=0;j<512;j++)indices[r*512+j]=(j*73+r)%std::min(1024,start+r+1);
    }
    put(tok,t);put(sel,indices);
    int bytes=rows*stride;
    randomize(q[0],bytes,0x807f807f,0x3f003f00);
    CHECK(cuMemcpyDtoD(q[1],q[0],bytes));
    for(int rev:{0,1}){
      CHECK(cuMemsetD32(out[rev],0x42424242,bytes/4));
      const char* name=replay?(rev?"attend_replay_resident":"attend_replay_tc32"):
                              (rev?"attend_resident":"attend_tc32");
      execute(rev,{name,1,rows,1,256,
                  {tok,q[rev],window,pooled,sink,sel,out[rev]}});
    }
    exact("rotated Q",q[0],q[1],bytes);
    exact("attention",out[0],out[1],bytes);
    printf("rank=%d rows=%d ratio=%d replay=%d identical\n",rank,rows,ratio,replay);
  }
}
