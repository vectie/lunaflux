// Compare the deployed FP16 and FP32 paths with the dense prefill plan.
// Include the remote output half and one canary row beyond the live extent.
static void dense_equivalence(){
  constexpr int limit=2048,stride=25600*2,cols=4*5120;
  P tok=alloc(16),pair=alloc(32),w=alloc(12800*6144*2);
  P x=alloc(limit*cols*2),fn=alloc(24*cols*4),packed=alloc(24*cols*2);
  P out[2]={alloc((limit+1)*stride),alloc((limit+1)*stride)};
  randomize(w,12800*6144*2,0x87ff87ff,0x30003000);
  randomize(x,limit*cols*2,0x80ff80ff,0x3e003e00);
  randomize(fn,24*cols*4,0x80ffffff,0x3c000000);
  execute(1,{"pack_mix_bf16",3,cols/128,1,256,{fn,packed}});
  for(int rows:{127,128,129,1010,2048}){
    put(tok,std::vector<int>{0,0,0,rows});
    for(int rev:{0,1}){
      CHECK(cuMemsetD32(out[rev],0x42424242,(rows+1)*25));
      execute(rev,{rev?"mix_bf16_mma16":"mix_logits_mma16",1,(rows+15)/16,1,128,
                   {x,rev?packed:fn,out[rev],tok}});
    }
    exact("HC logits and squared norms",out[0],out[1],(rows+1)*25*4);
    printf("HC rows=%d identical\n",rows);
    for(unsigned rank:{0u,1u}){
      put(pair,std::vector<uint64_t>{0,0,0,rank});
      // Full rank on both tails. Limit the long-strip memcheck to the first
      // four tiles. The kernel uses the physical stride, independent of grid X.
      int tiles=rows<=129?100:4;
      for(int rev:{0,1}){
        CHECK(cuMemsetD32(out[rev],0x42424242,(rows+1)*stride/4));
        int tile=rev?128:32;
        execute(rev,{rev?"prefill_eng_bf16":"f16mv_tp_eng_mma32",
                     rev?tiles:2*tiles,(rows+tile-1)/tile,1,rev?256:128,
                     {x,w,out[rev],pair,tok}});
      }
      exact("Engram",out[0],out[1],(rows+1)*stride);
      printf("Engram rank=%u rows=%d channels=%d identical\n",rank,rows,tiles*128);
    }
  }
}
