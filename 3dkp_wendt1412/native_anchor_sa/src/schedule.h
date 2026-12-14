/* Shared by the standalone solver and the in-process GUI engine. */
#ifndef ANCHOR_SCHEDULE_H
#define ANCHOR_SCHEDULE_H
#include <stdint.h>

typedef struct { double start, interval, target; } AnnealStage;
/* Use the uncompressed prefix of the quarter-temperature schedule.
   Keep stage boundaries fixed when the requested budget changes. */
static int reheating_plan(AnnealStage *plan,double seconds,int64_t total){
 static const AnnealStage reference[]={
  {0,1./300.,31661.15},
  {300,.01,747.74331197038316},
  {900,.04,1248.8678465730668},
  {3600,.12,674.83833905327072},
  {10800,.48,1314.5977332348073}
 };
 double ratio=(double)(total>0?total:1)/633223.;
 int count=0;
 while(count<(int)(sizeof reference/sizeof *reference) && reference[count].start<seconds){
  plan[count]=reference[count];
  plan[count].target*=ratio;
  count++;
 }
 return count;
}
/* Frozen 60-U-R-90 relaxation curve. One equal-time bin per temperature.
   Match the pilot by computing the ratio before multiplying each target. */
enum { RELAX_BINS=20, MAX_STAGES=32 };
static void relaxation_plan(AnnealStage *plan,double seconds,int64_t total){
 static const double curve[RELAX_BINS]={
  727.00329005535514,242.21116664857865,232.90549657744023,232.09790540403631,
  229.07073370116939,229.07073370116939,229.07073370116939,229.07073370116939,
  229.07073370116939,229.07073370116939,229.07073370116939,229.07073370116939,
  229.07073370116939,229.07073370116939,229.07073370116939,229.07073370116939,
  227.39321466508613,224.48471176141825,218.69823310140518,208.27499119846189
 };
 double ratio=(double)total/633223.;
 for(int i=0;i<RELAX_BINS;i++)
  plan[i]=(AnnealStage){seconds*i/RELAX_BINS,0.,curve[i]*ratio};
}

typedef struct {
    double sum, mean, best_mean;
    int count, has_best, stale, cooled;
} Plateau;

/* Report only completed observation windows. A stage transition clears
   the whole structure, including any incomplete window. */
static int plateau_sample(Plateau *p, int64_t score, double *temperature) {
    p->sum += (double)score;
    if (++p->count < 100) return 0;
    p->mean = p->sum / 100.;
    p->sum = 0;
    p->count = 0;
    if (!p->has_best || p->mean > p->best_mean) {
        p->best_mean = p->mean;
        p->has_best = 1;
        p->stale = 0;
    } else {
        p->stale++;
    }
    p->cooled = p->stale >= 3;
    if (p->cooled) {
        *temperature *= .95;
        p->has_best = p->stale = 0;
    }
    return 1;
}
#endif
