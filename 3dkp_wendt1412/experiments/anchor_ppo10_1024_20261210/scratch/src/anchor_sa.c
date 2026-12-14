#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdint.h>
#include <inttypes.h>
#include <limits.h>
#include <errno.h>
#include <time.h>
#include <unistd.h>
#include <sys/stat.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "repair_core.h"
#define MAX_N 128
/* Single-container, integer-profit Anchor-Repair SA. All search work is C.
   MT19937 and its integer/double draws reproduce Python random.Random(int).
   Benchmark scope: one chain, rotations optional, unassigned boxes allowed,
   no routing, no weights, no population cooperation. */
typedef struct { uint32_t mt[624]; int index; } RNG;
typedef struct { int assignment[MAX_N],order[MAX_N],orientation[MAX_N],anchor[3*MAX_N]; } State;
typedef struct { int n,cap[3],ids[MAX_N],base[3*MAX_N],options[MAX_N][6][3],counts[MAX_N]; int64_t profits[MAX_N],total; } Instance;
static void die(const char *s){fprintf(stderr,"%s\n",s);exit(1);}
static double clock_seconds(clockid_t clockid){struct timespec t;if(clock_gettime(clockid,&t))die("clock_gettime failed");return t.tv_sec+t.tv_nsec*1e-9;}
static void mt_init(RNG *r,uint32_t seed){r->mt[0]=seed;for(int i=1;i<624;i++)r->mt[i]=1812433253U*(r->mt[i-1]^(r->mt[i-1]>>30))+(uint32_t)i;r->index=624;}
static void rng_seed(RNG *r,uint64_t seed){
 uint32_t key[2]={(uint32_t)seed,(uint32_t)(seed>>32)};int size=key[1]?2:1;
 mt_init(r,19650218U);int i=1,j=0;
 for(int k=624;k;k--){r->mt[i]=(r->mt[i]^((r->mt[i-1]^(r->mt[i-1]>>30))*1664525U))+key[j]+(uint32_t)j;
  i++;j++;if(i>=624){r->mt[0]=r->mt[623];i=1;}if(j>=size)j=0;}
 for(int k=623;k;k--){r->mt[i]=(r->mt[i]^((r->mt[i-1]^(r->mt[i-1]>>30))*1566083941U))-(uint32_t)i;
  i++;if(i>=624){r->mt[0]=r->mt[623];i=1;}}
 r->mt[0]=0x80000000U;
}
static uint32_t rng_word(RNG *r){
 if(r->index>=624){
  for(int i=0;i<624;i++){uint32_t y=(r->mt[i]&0x80000000U)|(r->mt[(i+1)%624]&0x7fffffffU);
   r->mt[i]=r->mt[(i+397)%624]^(y>>1)^((y&1U)?0x9908b0dfU:0U);}
  r->index=0;
 }
 uint32_t y=r->mt[r->index++];y^=y>>11;y^=(y<<7)&0x9d2c5680U;y^=(y<<15)&0xefc60000U;y^=y>>18;return y;
}
static uint32_t below(RNG *r,uint32_t n){int bits=0;for(uint32_t x=n;x;x>>=1)bits++;uint32_t x;do{x=rng_word(r)>>(32-bits);}while(x>=n);return x;}
static double uniform(RNG *r){uint32_t a=rng_word(r)>>5,b=rng_word(r)>>6;return(a*67108864.0+b)/9007199254740992.0;}
static uint64_t mix(uint64_t h,uint32_t v){return(h^v)*UINT64_C(1099511628211);}
static uint64_t state_hash(const State *s,int n){uint64_t h=UINT64_C(1469598103934665603);for(int i=0;i<n;i++)h=mix(h,(uint32_t)s->assignment[i]);for(int i=0;i<n;i++)h=mix(h,(uint32_t)s->order[i]);for(int i=0;i<n;i++)h=mix(h,(uint32_t)s->orientation[i]);for(int i=0;i<3*n;i++)h=mix(h,(uint32_t)s->anchor[i]);return h;}
static uint64_t rng_hash(const RNG *r){uint64_t h=UINT64_C(1469598103934665603);for(int i=0;i<624;i++)h=mix(h,r->mt[i]);return mix(h,(uint32_t)r->index);}
static void read_instance(Instance *in,const char *path,int rotations){
 memset(in,0,sizeof(*in));FILE *f=fopen(path,"r");if(!f)die("Cannot open input");
 if(fscanf(f,"%d%d%d%d",&in->n,&in->cap[0],&in->cap[1],&in->cap[2])!=4||in->n<1||in->n>MAX_N)die("Invalid instance header");
 for(int a=0;a<3;a++)if(in->cap[a]<=0||in->cap[a]>=INT_MAX/4)die("Invalid container dimension");
 static const int perm[6][3]={{0,1,2},{0,2,1},{1,0,2},{1,2,0},{2,0,1},{2,1,0}};
 for(int i=0;i<in->n;i++){
  int *d=in->base+3*i;
  if(fscanf(f,"%d%d%d%d%"SCNd64,&in->ids[i],d,d+1,d+2,&in->profits[i])!=5)die("Invalid item record");
  if(in->profits[i]<0||in->profits[i]>INT_MAX)die("Profit must be nonnegative int32");
  for(int j=0;j<i;j++)if(in->ids[i]==in->ids[j])die("Duplicate customer ID");
  for(int a=0;a<3;a++)if(d[a]<=0||d[a]>=INT_MAX/4)die("Invalid box dimension");
  in->total+=in->profits[i];
  for(int k=0;k<(rotations?6:1);k++){
   int v[3]={d[perm[k][0]],d[perm[k][1]],d[perm[k][2]]},duplicate=0;
   for(int q=0;q<in->counts[i];q++)if(!memcmp(v,in->options[i][q],sizeof(v)))duplicate=1;
   if(!duplicate)memcpy(in->options[i][in->counts[i]++],v,sizeof(v));
  }
 }
 char extra;if(fscanf(f," %c",&extra)==1)die("Unexpected trailing input");fclose(f);
}
static void initial_state(State *s,const Instance *in,RNG *r){
 memset(s,0,sizeof(*s));int n=in->n;
 for(int i=0;i<n;i++)s->assignment[i]=1+(int)below(r,1);
 for(int i=0;i<n;i++)s->order[i]=i;
 for(int i=n-1;i>0;i--){int j=(int)below(r,(uint32_t)i+1),t=s->order[i];s->order[i]=s->order[j];s->order[j]=t;}
 for(int i=0;i<n;i++)s->orientation[i]=(int)below(r,(uint32_t)in->counts[i]);
 for(int i=0;i<n;i++)for(int a=0;a<3;a++)s->anchor[3*i+a]=(int)below(r,(uint32_t)in->cap[a]+1);
}
static int position(const State *s,int n,int value){for(int i=0;i<n;i++)if(s->order[i]==value)return i;die("Invalid order");return 0;}
static int propose(State *trial,const State *s,const Instance *in,RNG *r){
 *trial=*s;int n=in->n,move=(int)below(r,6),index=(int)below(r,(uint32_t)n);
 if(move==0){(void)below(r,1);trial->assignment[index]=1-trial->assignment[index];}
 else if(move==1){int a=(int)below(r,3);trial->anchor[3*index+a]=(int)below(r,(uint32_t)in->cap[a]+1);}
 else if(move==2){int a=(int)below(r,3),v=trial->anchor[3*index+a]+(int)below(r,7)-3;trial->anchor[3*index+a]=v<0?0:(v>in->cap[a]?in->cap[a]:v);}
 else if(move==3){int count=in->counts[index];if(count>1){int v=(int)below(r,(uint32_t)count-1);trial->orientation[index]=v>=s->orientation[index]?v+1:v;}else trial->orientation[index]=0;}
 else if(move==4&&n>1){
  int a=(int)below(r,(uint32_t)n),b;
  if(n<=21){int j=(int)below(r,(uint32_t)n-1);b=j==a?n-1:j;}
  else{do{b=(int)below(r,(uint32_t)n);}while(b==a);}
  int ia=position(s,n,a),ib=position(s,n,b);trial->order[ia]=b;trial->order[ib]=a;
 }else if(n>1){int old=position(s,n,index),dest=(int)below(r,(uint32_t)n);
  if(old<dest)for(int j=old;j<dest;j++)trial->order[j]=trial->order[j+1];
  else {for(int j=old;j>dest;j--)trial->order[j]=trial->order[j-1];}
  trial->order[dest]=index;
 }
 return move;
}
static int64_t evaluate(const State *s,const Instance *in,Box *packed,int *count){
 int order[MAX_N],dims[3*MAX_N],k=0;double weights[MAX_N]={0};
 for(int i=0;i<in->n;i++){memcpy(dims+3*i,in->options[i][s->orientation[i]],3*sizeof(int));if(s->assignment[s->order[i]])order[k++]=s->order[i];}
 *count=nd_anchor_pack(k,order,dims,weights,-1,in->cap,s->anchor,packed);int64_t score=0;
 for(int i=0;i<*count;i++)score+=in->profits[packed[i].item];
 return score;
}
static void audit(const Instance *in,const Box *boxes,int count,int64_t score){
 int seen[MAX_N]={0};int64_t sum=0;
 for(int i=0;i<count;i++){const Box *b=boxes+i;int item=b->item;if(item<0||item>=in->n||seen[item]++)die("Invalid packing item");
  int d[3]={b->dx,b->dy,b->dz},valid=0;for(int q=0;q<in->counts[item];q++)if(!memcmp(d,in->options[item][q],sizeof(d)))valid=1;
  if(!valid||b->x<0||b->y<0||b->z<0||b->x+b->dx>in->cap[0]||b->y+b->dy>in->cap[1]||b->z+b->dz>in->cap[2])die("Invalid placement");
  for(int j=0;j<i;j++)if(overlaps(b,boxes+j))die("Packing overlap");
  sum+=in->profits[item];
 }if(sum!=score)die("Packing score mismatch");
}
static FILE *open_output(const char *folder,const char *name){char path[4096];if(snprintf(path,sizeof(path),"%s/%s",folder,name)>=(int)sizeof(path))die("Output path too long");FILE *f=fopen(path,"w");if(!f)die("Cannot open output file");return f;}
static void write_state(FILE *f,const State *s,int n){
 fprintf(f,"{\"assignment\":[");for(int i=0;i<n;i++)fprintf(f,"%s%d",i?",":"",s->assignment[i]);
 fprintf(f,"],\"order\":[");for(int i=0;i<n;i++)fprintf(f,"%s%d",i?",":"",s->order[i]);
 fprintf(f,"],\"orientations\":[");for(int i=0;i<n;i++)fprintf(f,"%s%d",i?",":"",s->orientation[i]);
 fprintf(f,"],\"anchors\":[");for(int i=0;i<n;i++)fprintf(f,"%s[%d,%d,%d]",i?",":"",s->anchor[3*i],s->anchor[3*i+1],s->anchor[3*i+2]);fprintf(f,"]}");
}
static void event(FILE *f,const char *kind,double e,uint64_t steps,int64_t score,int64_t best,double t){fprintf(f,"{\"kind\":\"%s\",\"seconds\":%.9f,\"steps\":%"PRIu64",\"current\":%"PRId64",\"best\":%"PRId64",\"temperature\":%.17g}\n",kind,e,steps,score,best,t);}
static uint64_t parse_u64(const char *s){char *end;errno=0;if(!*s||*s=='-')die("Invalid nonnegative integer");unsigned long long v=strtoull(s,&end,10);if(errno||*end)die("Invalid integer");return(uint64_t)v;}
static double parse_double(const char *s){char *end;errno=0;double v=strtod(s,&end);if(errno||end==s||*end||!isfinite(v))die("Invalid numeric argument");return v;}
typedef struct { double start, interval, target; } AnnealStage;
static int read_plan(const char *path,AnnealStage *plan){
 if(!path)return 0;
 FILE *f=fopen(path,"r");if(!f)die("Cannot open reheat plan");int n=0,status;
 double start,interval,target;
 while((status=fscanf(f,"%lf%lf%lf",&start,&interval,&target))==3){
  if(n>=16||!isfinite(start)||!isfinite(interval)||!isfinite(target)||start<0||interval<=0||target<=0||
     (n==0&&start!=0)||(n>0&&start<=plan[n-1].start))die("Invalid reheat plan");
  plan[n++]=(AnnealStage){start,interval,target};
 }
 if(status!=EOF||n<1)die("Invalid reheat plan rows");
 fclose(f);return n;
}
int main(int argc,char **argv){
 const char *input=NULL,*output=NULL,*barrier=NULL,*reheat_path=NULL;double seconds=0,rate=.9995,initial_t=-1,cooling_time_scale=1.;uint64_t limit=0,seed=1;int rotations=1,trace_enabled=0;
 for(int i=1;i<argc;i++){
  if(!strcmp(argv[i],"--no-rotations")){rotations=0;continue;}if(!strcmp(argv[i],"--trace")){trace_enabled=1;continue;}
  if(i+1>=argc)die("Missing option value");
  const char *key=argv[i++],*val=argv[i];
  if(!strcmp(key,"--input"))input=val;else if(!strcmp(key,"--output"))output=val;else if(!strcmp(key,"--start-file"))barrier=val;
  else if(!strcmp(key,"--seconds"))seconds=parse_double(val);else if(!strcmp(key,"--iterations"))limit=parse_u64(val);else if(!strcmp(key,"--seed"))seed=parse_u64(val);
  else if(!strcmp(key,"--reheat-plan"))reheat_path=val;else if(!strcmp(key,"--cooling-time-scale"))cooling_time_scale=parse_double(val);else if(!strcmp(key,"--cooling-rate"))rate=parse_double(val);else if(!strcmp(key,"--temperature"))initial_t=parse_double(val);else die("Unknown option");
 }
 if(!input||!output||(seconds<=0)==(limit==0)||seconds<0||(reheat_path&&limit)||cooling_time_scale<=0||rate<=0||rate>1||(initial_t<0&&initial_t!=-1))die("Usage: anchor_sa --input FILE --output NEW_DIR --seed N (--seconds S | --iterations N) [--no-rotations] [--trace] [--temperature T] [--cooling-rate R] [--cooling-time-scale S] [--start-file PATH] [--reheat-plan FILE]");
 double setup_cpu=clock_seconds(CLOCK_PROCESS_CPUTIME_ID),setup_start=clock_seconds(CLOCK_MONOTONIC);Instance in;read_instance(&in,input,rotations);RNG rng;rng_seed(&rng,seed);
 AnnealStage plan[16];int stages=read_plan(reheat_path,plan),stage=0;
 if(stages&&plan[stages-1].start>=seconds)die("Reheat plan extends beyond budget");
 State current,trial,best_state;initial_state(&current,&in,&rng);best_state=current;
 Box current_boxes[MAX_N],trial_boxes[MAX_N],best_boxes[MAX_N];int current_count,trial_count,best_count;
 int64_t score=evaluate(&current,&in,current_boxes,&current_count),best=score;best_count=current_count;memcpy(best_boxes,current_boxes,(size_t)current_count*sizeof(Box));audit(&in,best_boxes,best_count,best);
 if(mkdir(output,0700))die("Output directory must not already exist and parent must exist");
 FILE *history=open_output(output,"history.jsonl"),*cooling=open_output(output,"cooling.jsonl"),*sample_log=open_output(output,"samples.jsonl"),*trace=trace_enabled?open_output(output,"trace.jsonl"):NULL;
 FILE *reheat_log=stages?open_output(output,"reheats.jsonl"):NULL;
 if(trace)fprintf(trace,"{\"step\":0,\"current\":%"PRId64",\"best\":%"PRId64",\"state_hash\":\"%016"PRIx64"\",\"rng_hash\":\"%016"PRIx64"\"}\n",score,best,state_hash(&current,in.n),rng_hash(&rng));
 FILE *ready=open_output(output,"ready.json");fprintf(ready,"{\"pid\":%ld,\"seed\":%"PRIu64"}\n",(long)getpid(),seed);fclose(ready);
 double setup_seconds=clock_seconds(CLOCK_MONOTONIC)-setup_start;
 if(barrier){struct timespec pause={0,1000000};while(access(barrier,F_OK)!=0)nanosleep(&pause,NULL);}
 double start=limit?clock_seconds(CLOCK_MONOTONIC):setup_start,cpu_start=limit?clock_seconds(CLOCK_PROCESS_CPUTIME_ID):setup_cpu,unix_start=clock_seconds(CLOCK_REALTIME);
 /* Scale the wall-clock observation cadence; retain 100 samples/window,
    three stagnant windows, and a 0.95 temperature multiplier. */
 double sample_interval=stages?plan[0].interval:.01*cooling_time_scale;
 if(stages){initial_t=plan[0].target;cooling_time_scale=sample_interval/.01;}
 double temperature=initial_t<0?fmax(1.,.05*(double)in.total):initial_t,next_sample=start+sample_interval,next_report=5.;
 double total=0,best_mean=0;int samples_window=0,stale=0,has_best_mean=0;uint64_t samples=0,windows=0,changes=0;
 uint64_t steps=0,accepted=0,unchanged=0,accepted_changed=0,recipient_improvements=0,archive_improvements=0,decode_calls=1,late_trials=0;
 uint64_t moves[6]={0};double elapsed=0;event(history,"initial",limit?0:clock_seconds(CLOCK_MONOTONIC)-start,0,score,best,temperature);fflush(history);
 while(!limit||steps<limit){
  double now=clock_seconds(CLOCK_MONOTONIC);elapsed=now-start;if(seconds>0&&elapsed>=seconds)break;
  while(stages&&stage+1<stages&&elapsed>=plan[stage+1].start){
   double before=temperature;event(history,"stage_end",elapsed,steps,score,best,temperature);
   stage++;temperature=fmax(temperature,plan[stage].target);
   sample_interval=plan[stage].interval;cooling_time_scale=sample_interval/.01;
   total=0;best_mean=0;samples_window=0;stale=0;has_best_mean=0;next_sample=now+sample_interval;
   fprintf(reheat_log,"{\"stage\":%d,\"scheduled_seconds\":%.17g,\"seconds\":%.9f,\"before\":%.17g,\"target\":%.17g,\"after\":%.17g,\"interval\":%.17g,\"sample\":%"PRIu64",\"steps\":%"PRIu64",\"current\":%"PRId64",\"best\":%"PRId64",\"state_hash\":\"%016"PRIx64"\",\"best_state_hash\":\"%016"PRIx64"\",\"rng_hash\":\"%016"PRIx64"\"}\n",stage,plan[stage].start,elapsed,before,plan[stage].target,temperature,sample_interval,samples,steps,score,best,state_hash(&current,in.n),state_hash(&best_state,in.n),rng_hash(&rng));fflush(reheat_log);
   event(history,"reheat",elapsed,steps,score,best,temperature);fflush(history);
  }
  if(seconds>0&&now>=next_sample){
   samples++;total+=(double)score;samples_window++;next_sample=now+sample_interval;
   if(samples_window==100){
    double average=total/100.,before=temperature,previous=best_mean;int had_best=has_best_mean;
    if(!has_best_mean||average>best_mean){best_mean=average;has_best_mean=1;stale=0;}else stale++;
    int cooled=stale>=3;windows++;
    if(cooled){temperature*=.95;changes++;has_best_mean=0;stale=0;}
    fprintf(cooling,"{\"stage\":%d,",stage);
    fprintf(cooling,"\"seconds\":%.9f,\"sample\":%"PRIu64",\"mean\":%.17g,\"previous_best_mean\":",elapsed,samples,average);
    if(had_best)fprintf(cooling,"%.17g",previous);else fprintf(cooling,"null");
    fprintf(cooling,",\"cooled\":%s,\"before\":%.17g,\"after\":%.17g}\n",cooled?"true":"false",before,temperature);total=0;samples_window=0;fflush(cooling);
   }
   fprintf(sample_log,"{\"stage\":%d,",stage);
   fprintf(sample_log,"\"seconds\":%.9f,\"sample\":%"PRIu64",\"current\":%"PRId64",\"temperature\":%.17g}\n",elapsed,samples,score,temperature);
  }
  int move=propose(&trial,&current,&in,&rng),changed=memcmp(&trial,&current,sizeof(State))!=0;
  int64_t proposed;
  if(changed){proposed=evaluate(&trial,&in,trial_boxes,&trial_count);decode_calls++;}
  else{proposed=score;trial_count=current_count;memcpy(trial_boxes,current_boxes,(size_t)current_count*sizeof(Box));}
  int64_t delta=proposed-score;int accept=delta>=0||uniform(&rng)<exp((double)delta/fmax(temperature,1e-12));
  (void)uniform(&rng); /* Python consumes the zero-probability cooperation draw. */
  elapsed=clock_seconds(CLOCK_MONOTONIC)-start;
  if(seconds>0&&elapsed>seconds){late_trials++;break;}
  steps++;moves[move]++;unchanged+=!changed;recipient_improvements+=delta>0;
  if(accept){current=trial;score=proposed;current_count=trial_count;memcpy(current_boxes,trial_boxes,(size_t)trial_count*sizeof(Box));accepted++;accepted_changed+=changed;}
  if(proposed>best){best=proposed;best_state=trial;best_count=trial_count;memcpy(best_boxes,trial_boxes,(size_t)trial_count*sizeof(Box));archive_improvements++;event(history,"improvement",elapsed,steps,score,best,temperature);fflush(history);}
  if(limit)temperature*=rate;
  if(trace)fprintf(trace,"{\"step\":%"PRIu64",\"proposal_hash\":\"%016"PRIx64"\",\"proposal_score\":%"PRId64",\"accepted\":%d,\"current\":%"PRId64",\"best\":%"PRId64",\"state_hash\":\"%016"PRIx64"\",\"best_state_hash\":\"%016"PRIx64"\",\"rng_hash\":\"%016"PRIx64"\",\"temperature\":%.17g}\n",steps,state_hash(&trial,in.n),proposed,accept,score,best,state_hash(&current,in.n),state_hash(&best_state,in.n),rng_hash(&rng),temperature);
  if(elapsed>=next_report){event(history,"checkpoint",elapsed,steps,score,best,temperature);fflush(history);next_report=elapsed+5.;}
 }
 elapsed=clock_seconds(CLOCK_MONOTONIC)-start;double cpu=clock_seconds(CLOCK_PROCESS_CPUTIME_ID)-cpu_start;
 if(reheat_log)fclose(reheat_log);
 fclose(history);fclose(cooling);fclose(sample_log);if(trace)fclose(trace);audit(&in,current_boxes,current_count,score);audit(&in,best_boxes,best_count,best);
 FILE *result=open_output(output,"result.json");
 fprintf(result,"{\"cooling_time_scale\":%.17g,\"cooling_sample_interval_seconds\":%.17g,",cooling_time_scale,sample_interval);
 fprintf(result,"\"annealing_policy\":\"%s\",\"stages_entered\":%d,\"stage_plan\":[",stages?"staged_reheating":"monotone",stages?stage+1:0);
 for(int i=0;i<stages;i++)fprintf(result,"%s{\"start\":%.17g,\"interval\":%.17g,\"target\":%.17g}",i?",":"",plan[i].start,plan[i].interval,plan[i].target);
 fprintf(result,"],");
 fprintf(result,"\"status\":\"complete\",\"solver\":\"anchor_native_c\",\"seed\":%"PRIu64",\"rotations\":%s,\"budget_seconds\":%.17g,\"elapsed_seconds\":%.9f,\"cpu_seconds\":%.9f,\"setup_seconds\":%.9f,\"started_unix\":%.9f,\"steps\":%"PRIu64",\"revenue\":%"PRId64",\"current_revenue\":%"PRId64",\"accepted\":%"PRIu64",\"unchanged\":%"PRIu64",\"accepted_changed\":%"PRIu64",\"recipient_improvements\":%"PRIu64",\"archive_improvements\":%"PRIu64",\"decode_calls\":%"PRIu64",\"late_trials_discarded\":%"PRIu64",\"cooling_samples\":%"PRIu64",\"cooling_windows\":%"PRIu64",\"temperature_changes\":%"PRIu64",\"final_temperature\":%.17g,\"move_counts\":[",seed,rotations?"true":"false",seconds,elapsed,cpu,setup_seconds,unix_start,steps,best,score,accepted,unchanged,accepted_changed,recipient_improvements,archive_improvements,decode_calls,late_trials,samples,windows,changes,temperature);
 for(int m=0;m<6;m++)fprintf(result,"%s%"PRIu64,m?",":"",moves[m]);
 fprintf(result,"],\"packing\":[");
 for(int i=0;i<best_count;i++){Box *b=best_boxes+i;fprintf(result,"%s{\"customer\":%d,\"position\":[%d,%d,%d],\"dims\":[%d,%d,%d]}",i?",":"",in.ids[b->item],b->x,b->y,b->z,b->dx,b->dy,b->dz);}
 fprintf(result,"],\"current_state\":");write_state(result,&current,in.n);fprintf(result,",\"best_state\":");write_state(result,&best_state,in.n);
 fprintf(result,",\"rng_hash\":\"%016"PRIx64"\",\"packing_audit\":true}\n",rng_hash(&rng));if(fclose(result))die("Result write failed");
 printf("seed=%"PRIu64" profit=%"PRId64" steps=%"PRIu64" seconds=%.3f\n",seed,best,steps,elapsed);return 0;
}
