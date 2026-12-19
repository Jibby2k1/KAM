// Integer enclosures for an already emitted binary64 logit table. No logarithms
// or exponentials from libm are used by the bound arithmetic.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
using I=std::int64_t;
using W=__int128;
constexpr I B=1LL<<15, D=1LL<<34, T=1LL<<32, U=1LL<<44, MaxIndex=40*B;
#define ensure(ok) do{if(!(ok)) return __LINE__;}while(0)
// Lower/upper bounds on log(x / 2^den), x>0. Normalize into [1,2] by
// extracting its high bit, then direct the mantissa to the appropriate endpoint.
static inline I ln(I x,int den,bool up,const I* tab){
 int high=63-__builtin_clzll(static_cast<unsigned long long>(x));
 int k=high-den; I mant;
 if(high<=15)mant=x<<(15-high);
 else{I unit=1LL<<(high-15);mant=(x+(up?unit-1:0))>>(high-15);}
 return tab[(mant-B)*2+up]+k*tab[2*B+(k>=0?up:!up)];
}
extern "C" int fixed_loss(I n,I v,const double* z,const I* y,const I* correction,const I* logtab,const I* exptab,I* out){
 ensure(n>0 && n<=100000 && v>0 && v<=4096);
 std::vector<I> a(v);
 I low=0,high=0;
 for(I i=0;i<n;i++){
  I largest=-(1LL<<40);
  for(I j=0;j<v;j++){
   if(correction[j]==INT64_MIN)continue;
   ensure(correction[j]>=-256*B && correction[j]<=256*B);
   double x=z[i*v+j];
   ensure(x>=-256 && x<=256);
   a[j]=static_cast<I>(std::floor(x*B))+correction[j];
   largest=std::max(largest,a[j]);
  }
  ensure(y[i]>=0 && y[i]<v && correction[y[i]]!=INT64_MIN);
  I lower=0,upper=0;
  for(I j=0;j<v;j++){
   if(correction[j]==INT64_MIN)continue;
   I d=largest-a[j];
   lower+=d>MaxIndex?0:exptab[2*d];
   upper+=exptab[2*std::min(MaxIndex,d)+1];
  }
  ensure(lower>=U && lower<=upper && upper<=v*U);
  // All exact logits are in [a/B,(a+1)/B). The correction is already dyadic.
  low+=(largest-a[y[i]]-1)*(T/B)+ln(lower,44,false,logtab);
  high+=(largest-a[y[i]]+1)*(T/B)+ln(upper,44,true,logtab);
 }
 ensure(low<=high);
 out[0]=low;out[1]=high;
 return 0;
}
extern "C" int dual(I n,I v,const double* z,const I* y,I* witness,const I* logtab,I* out){
 ensure(n>0 && n<=100000 && v>0 && v<=4096);
 std::vector<I> need(v,0),deficit(n,D),check(v,0);
 for(I i=0;i<n;i++){ensure(y[i]>=0 && y[i]<v);need[y[i]]+=D;}
 for(I i=0;i<n;i++)for(I j=0;j<v;j++){
  I w=witness[i*v+j];
  ensure(w>=0 && w<=D);
  need[j]-=w;deficit[i]-=w;
 }
 for(I x:need)ensure(x>=0);
 I cursor=0,total=0,peak=0;
 W sum=0;
 for(I i=0;i<n;i++){
  ensure(deficit[i]>=0);
  total+=deficit[i];peak=std::max(peak,deficit[i]);
  while(deficit[i]>0){
   while(cursor<v && need[cursor]==0)cursor++;
   ensure(cursor<v);
   I transfer=std::min(need[cursor],deficit[i]);
   witness[i*v+cursor]+=transfer;
   need[cursor]-=transfer;deficit[i]-=transfer;
  }
  I mass=0;
  for(I j=0;j<v;j++){
   I w=witness[i*v+j];ensure(w>=0 && w<=D);
   mass+=w;check[j]+=w;
   double x=z[i*v+j];ensure(x>=-256 && x<=256);
   if(w){
    I coefficient=static_cast<I>(std::floor(x*B))*(T/B)-ln(w,34,true,logtab);
    sum+=static_cast<W>(w)*coefficient;
   }
  }
  ensure(mass==D);
  check[y[i]]-=D;
  sum-=static_cast<W>(D)*(static_cast<I>(std::floor(z[i*v+y[i]]*B))+1)*(T/B);
 }
 for(I j=0;j<v;j++)ensure(!need[j] && !check[j]);
 W a=sum/D;
 if(sum<0 && sum%D!=0)--a;
 ensure(a>=INT64_MIN && a<=INT64_MAX);
 out[0]=static_cast<I>(a);out[1]=total;out[2]=peak;
 return 0;
}
