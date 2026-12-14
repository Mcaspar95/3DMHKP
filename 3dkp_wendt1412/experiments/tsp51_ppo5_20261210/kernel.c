#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#define N 51
typedef struct {
    double d[N][N], current, best, start, hit_time, max_drift;
    int tour[N], best_tour[N];
    uint64_t rng, steps, accepted, uphill;
} State;
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec+t.tv_nsec*1e-9; }
static uint64_t random64(State *s) { uint64_t x=s->rng; x^=x>>12; x^=x<<25; x^=x>>27; s->rng=x; return x*UINT64_C(2685821657736338717); }
static double uniform(State *s) { return ((random64(s)>>11)+.5)*0x1.0p-53; }
static double length(State *s, int *p) { double z=0; for(int i=0;i<N;i++)z+=s->d[p[i]][p[(i+1)%N]]; return z; }
void *create(const double *xy, uint64_t seed) {
    State *s=calloc(1,sizeof(State)); s->rng=seed+UINT64_C(0x9e3779b97f4a7c15);
    for(int i=0;i<N;i++){s->tour[i]=i;for(int j=0;j<N;j++)s->d[i][j]=hypot(xy[2*i]-xy[2*j],xy[2*i+1]-xy[2*j+1]);}
    for(int i=N-1;i>0;i--){int j=random64(s)%(i+1),v=s->tour[i];s->tour[i]=s->tour[j];s->tour[j]=v;}
    s->current=s->best=length(s,s->tour);memcpy(s->best_tour,s->tour,sizeof(s->tour));s->hit_time=-1;s->start=now();return s;
}
static void proposal(State *s,double temp) {
    int i=random64(s)%N,j=random64(s)%N;
    if(i>j){int k=i;i=j;j=k;}
    if(j-i<2 || (i==0 && j==N-1))return;
    int a=s->tour[i],b=s->tour[(i+1)%N],c=s->tour[j],d=s->tour[(j+1)%N];
    double delta=s->d[a][c]+s->d[b][d]-s->d[a][b]-s->d[c][d];s->steps++;
    if(delta<=0 || (temp>0 && uniform(s)<exp(-delta/temp))){
        for(int l=i+1,r=j;l<r;l++,r--){int v=s->tour[l];s->tour[l]=s->tour[r];s->tour[r]=v;}
        s->current+=delta;s->accepted++;s->uphill+=delta>1e-12;
        if(s->current<s->best-1e-8){
            double exact=length(s,s->tour);s->max_drift=fmax(s->max_drift,fabs(exact-s->current));s->current=exact;
            if(exact<s->best){s->best=exact;memcpy(s->best_tour,s->tour,sizeof(s->tour));s->hit_time=now()-s->start;}
        }
    }
}
void advance(void *ptr,double temp,double deadline) {
    State *s=ptr;
    while(now()-s->start<deadline){for(int k=0;k<256;k++)proposal(s,temp);}
    double exact=length(s,s->tour);s->max_drift=fmax(s->max_drift,fabs(exact-s->current));s->current=exact;
}
void fixed_steps(void *ptr,double temp,int count){for(int k=0;k<count;k++)proposal(ptr,temp);}
void snapshot(void *ptr,double *v,int *p,int *q){State *s=ptr;v[0]=s->current;v[1]=s->best;v[2]=now()-s->start;v[3]=s->steps;v[4]=s->accepted;v[5]=s->uphill;v[6]=s->hit_time;v[7]=s->max_drift;memcpy(p,s->tour,sizeof(s->tour));memcpy(q,s->best_tour,sizeof(s->tour));}
void destroy(void *ptr){free(ptr);}
