///|
fn experts() -> String {
  let code =
    $|// Text router uses the text correction bias only for selection.
    $|OP select6(const B* logits,const __half* bias,int* ids,float* weight){
    $|  if(threadIdx.x)return;
    $|  float s[6],v[6];
    $|  for(int j=0;j<6;j++){s[j]=-INFINITY;v[j]=0;ids[j]=-1;}
    $|  for(int i=0;i<384;i++){
    $|    float x=float(logits[i]);
    $|    float a=sqrtf(fmaxf(x,0.f)+log1pf(expf(-fabsf(x))));
    $|    float b=a+float(bias[i]);
    $|    int j=5; if(b<=s[j])continue;
    $|    while(j>0 && s[j-1]<b){s[j]=s[j-1];v[j]=v[j-1];ids[j]=ids[j-1];--j;}
    $|    s[j]=b;v[j]=a;ids[j]=i;
    $|  }
    $|  float total=1.e-20f;
    $|  for(int j=0;j<6;j++)total+=v[j];
    $|  for(int j=0;j<6;j++)weight[j]=1.5f*v[j]/total;
    $|}
    $|OP swiglu(const B* gate,const B* up,B* act){
    $|  int i=blockIdx.x*256+threadIdx.x;
    $|  float g=fminf(10.f,float(gate[i]));
    $|  act[i]=B(g*sig(g)*fminf(10.f,fmaxf(-10.f,float(up[i]))));
    $|}
    $|OP combine(const B* partial,const float* weights,B* y){
    $|  int i=blockIdx.x*256+threadIdx.x;
    $|  float v=float(partial[6*H+i]);
    $|  for(int j=0;j<6;j++)v+=weights[j]*float(partial[j*H+i]);
    $|  y[i]=B(v);
    $|}
  code
}
