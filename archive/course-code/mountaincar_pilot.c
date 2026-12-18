// Pilot of 17 Dec 2026, written by Claude. Use: choose the budget and test a meaning of "decay".
// NOT the project's agent and NOT a source of numbers for the report: own C copy of the MountainCar-v0 dynamics.
// build: gcc -O2 -o mc mountaincar_pilot.c -lm      baseline: ./mc 0.008 100 0.01 0.99 12 50000 10 1 0
// Throwaway feasibility check: tabular Q-learning on the MountainCar-v0 dynamics.
// usage: mc alpha decay eps gamma bins episodes seeds schedule(0 const,1 log10) grid(0 floor,1 round)
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
static uint64_t st;
static double U(void){ st+=0x9E3779B97F4A7C15ULL; uint64_t z=st; z=(z^(z>>30))*0xBF58476D1CE4E5B9ULL; z=(z^(z>>27))*0x94D049BB133111EBULL; return ((z^(z>>31))>>11)*0x1.0p-53; }
static double Q[64*64][3]; static int N, rnd;
static int cell(double lo,double hi,double x){ double r=(x-lo)/(hi-lo); int i= rnd? (int)lround((N-1)*r):(int)floor(N*r); return i<0?0:i>=N?N-1:i; }
static int S(double p,double v){ return cell(-1.2,.6,p)*N+cell(-.07,.07,v); }
static int greedy(int s){ double m=-1e18; int n=0,b=0; for(int a=0;a<3;a++){ if(Q[s][a]>m){m=Q[s][a];b=a;n=1;} else if(Q[s][a]==m&&U()*++n<1)b=a; } return b; }
static int stepenv(double*p,double*v,int a){ *v+=(a-1)*.001-cos(3**p)*.0025; if(*v>.07)*v=.07; if(*v<-.07)*v=-.07; *p+=*v; if(*p>.6)*p=.6; if(*p<-1.2)*p=-1.2; if(*p==-1.2&&*v<0)*v=0; return *p>=.5&&*v>=0; }
static double evalp(void){ double tot=0; for(int k=0;k<100;k++){ double p=-.6+.2*(k+.5)/100,v=0; int t=0; while(t<200){ t++; if(stepenv(&p,&v,greedy(S(p,v))))break; } tot-=t; } return tot/100; }
int main(int c,char**x){ double al=atof(x[1]),de=atof(x[2]),ep=atof(x[3]),g=atof(x[4]); N=atoi(x[5]); long E=atol(x[6]); int seeds=atoi(x[7]),sch=atoi(x[8]); rnd=atoi(x[9]);
 double fs=0,f2=0,tr=0,best=0; printf("a=%g d=%g e=%g g=%g N=%d E=%ld sch=%d rnd=%d:",al,de,ep,g,N,E,sch,rnd);
 for(int sd=0;sd<seeds;sd++){ st=1000003ULL*(sd+1); for(int i=0;i<N*N;i++)Q[i][0]=Q[i][1]=Q[i][2]=0;
  double last[5]={0}; int ne=0; double t1=0,bst=-200; long wn=0;
  for(long e=0;e<E;e++){ double f= sch? fmin(1,1-log10((e+1)/de)):0, A=fmax(al,f), X=fmax(ep,f);
   double p=-.6+.2*U(),v=0; int s=S(p,v),t=0,d=0; while(t<200&&!d){ int a= U()<X?(int)(U()*3):greedy(s); d=stepenv(&p,&v,a); t++; int s2=S(p,v); double m=Q[s2][0]; if(Q[s2][1]>m)m=Q[s2][1]; if(Q[s2][2]>m)m=Q[s2][2]; Q[s][a]+=A*(-1+(d?0:g*m)-Q[s][a]); s=s2; }
   if(e>=E-E/10){t1-=t;wn++;}
   if((e+1)%1000==0){ double z=evalp(); last[ne++%5]=z; if(z>bst)bst=z; } }
  double z=0; for(int i=0;i<5;i++)z+=last[i]/5; fs+=z; f2+=z*z; tr+=t1/wn; best+=bst; }
 double m=fs/seeds; printf("  final greedy %.1f (sd %.1f)  train last10%% %.1f  best eval %.1f\n",m,sqrt(fmax(0,(f2-seeds*m*m)/(seeds-1))),tr/seeds,best/seeds); }
