// Same FP32 order for both variants. Compare every BF16 output, including
// untargeted heads and untouched Markov rows, on the real TP2 launch sizes.
static void decode_timing(bool packed) {
  constexpr int words=64640, span=words*256*2, rows=6;
  P src=alloc(rows*65536),q=alloc(rows*65536),y=alloc(rows*65536);
  P tok=alloc(rows*16),win=alloc(1024*1024),keys=alloc(2048*1024);
  P sel=alloc(rows*512*4),sink=alloc(64*4);
  randomize(src,rows*65536,0x807f807f,0x3f003f00);
  randomize(win,1024*1024,0x807f807f,0x3f003f00);
  randomize(keys,2048*1024,0x807f807f,0x3f003f00);
  randomize(sink,64*4,0x807fffff,0x3f000000);
  std::vector<int> selected(rows*512),t(4*rows);
  for(int i=0;i<rows*512;i++)selected[i]=(i*719+53)%512;
  put(sel,selected);
  for(int r:{1,4,6}){
    for(int pos:{0,54,128,384,800,4096}){
      int ratio=pos==128?0:(pos==800?2:1),side=(pos==384||pos==4096)?2:1;
      for(int i=0;i<r;i++){
        t[4*i]=side<<20; t[4*i+1]=pos+i; t[4*i+2]=ratio; t[4*i+3]=r;
      }
      put(tok,t);
      Job job={"attend_decode_quad",8,r,1,256,{tok,q,win,keys,sink,sel,y}};
      Job ab[]={job,job};
      compare(ab,y,r*65536,q,src,pos,false,r*65536);
    }
  }
  P w1=alloc(129280*512),w2=alloc(span),wp=packed?alloc(span):w2;
  P logits=alloc(5*words*2),ids=alloc(5*4);
  put(ids,std::vector<int>{128,129279,129,0,450});
  randomize(w1,129280*512,0x807f807f,0x3f003f00);
  randomize(w2,span,0x83ff83ff,0x28002800);
  if(packed){
    std::vector<unsigned char> h(span),sw(span);
    CHECK(cuMemcpyDtoH(h.data(),w2,span));
    for(int i=0;i<words;i++)for(int j=0;j<32;j++)
      std::memcpy(sw.data()+((i/32)*1024+j*32+i%32)*16,h.data()+(i*32+j)*16,16);
    put(wp,sw);
  }
  for(int r=0;r<5;r++){
    std::string symbol="markov_bias_"+std::to_string(r);
    Job job={symbol.c_str(),(words+255)/256,1,1,256,{ids,w1,w2,logits}};
    Job ab[]={job,job};
    std::string tiled="markov_tiled_bias_"+std::to_string(r);
    if(packed)ab[1].name=tiled.c_str();
    ab[1].args[2]=wp;
    compare(ab,logits,5*words*2);
  }
}
