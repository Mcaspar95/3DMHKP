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
#include "state.h"
static void die(const char *s){fprintf(stderr,"%s\n",s);exit(1);}
static double clock_seconds(clockid_t clockid){struct timespec t;if(clock_gettime(clockid,&t))die("clock_gettime failed");return t.tv_sec+t.tv_nsec*1e-9;}
static uint64_t mix(uint64_t h,uint32_t v){return(h^v)*UINT64_C(1099511628211);}
static uint64_t state_hash(const State *s,int n){uint64_t h=UINT64_C(1469598103934665603);for(int i=0;i<n;i++)h=mix(h,(uint32_t)s->assignment[i]);for(int i=0;i<n;i++)h=mix(h,(uint32_t)s->order[i]);for(int i=0;i<n;i++)h=mix(h,(uint32_t)s->orientation[i]);for(int i=0;i<3*n;i++)h=mix(h,(uint32_t)s->anchor[i]);return h;}
static uint64_t rng_hash(const RNG *r){uint64_t h=UINT64_C(1469598103934665603);for(int i=0;i<624;i++)h=mix(h,r->mt[i]);return mix(h,(uint32_t)r->index);}
static void read_instance(Instance *in,const char *path,int rotations){
 memset(in,0,sizeof(*in));FILE *f=fopen(path,"r");if(!f)die("Cannot open input");
 if(fscanf(f,"%d",&in->n)!=1)die("Invalid instance header");
 if(in->n<1||in->n>MAX_N){fprintf(stderr,"Expected 1 to %d boxes\n",MAX_N);exit(1);}
 /* Count fields to preserve whitespace-separated legacy input. Read once,
    bounding both the number of fields and each conversion. */
 int64_t fields[3+5*MAX_N];
 int count=0;
 while(count<3+5*in->n && fscanf(f,"%"SCNd64,&fields[count])==1)++count;
 char extra;if(fscanf(f," %c",&extra)==1 || ferror(f))die("Invalid or trailing input");
 fclose(f);
 int compact=count==2+4*in->n;
 if(!compact && count!=3+5*in->n)die("Expected N W H and ID w h profit, or 3D records with depth");
 for(int k=0;k<count;k++)if(fields[k]<INT_MIN||fields[k]>INT_MAX)die("Input outside int32 range");
 int pos=0;
 in->cap[0]=(int)fields[pos++];in->cap[1]=(int)fields[pos++];in->cap[2]=compact?1:(int)fields[pos++];
 in->items=calloc(in->n,sizeof(AnchorItem));
 if(!in->items)die("Cannot allocate instance");
 for(int a=0;a<3;a++)if(in->cap[a]<=0||in->cap[a]>=INT_MAX/4)die("Invalid container dimension");
 static const int perm[6][3]={{0,1,2},{0,2,1},{1,0,2},{1,2,0},{2,0,1},{2,1,0}};
 for(int i=0;i<in->n;i++){
  int d[3]; AnchorItem *item=in->items+i;
  item->id=(int)fields[pos++];
  d[0]=(int)fields[pos++];d[1]=(int)fields[pos++];d[2]=compact?1:(int)fields[pos++];
  item->profit=fields[pos++];
  if(item->profit<0||item->profit>INT_MAX)die("Profit must be nonnegative int32");
  for(int j=0;j<i;j++)if(item->id==in->items[j].id)die("Duplicate customer ID");
  for(int a=0;a<3;a++)if(d[a]<=0||d[a]>=INT_MAX/4)die("Invalid box dimension");
  in->total+=item->profit;
  for(int k=0;k<(rotations?6:1);k++){
   int v[3]={d[perm[k][0]],d[perm[k][1]],d[perm[k][2]]},duplicate=0;
   for(int q=0;q<item->count;q++)if(!memcmp(v,item->options[q],sizeof(v)))duplicate=1;
   if(!duplicate)memcpy(item->options[item->count++],v,sizeof(v));
  }
 }
 configure_geometry(in);
}
static void audit(const Instance *in,const Box *boxes,int count,int64_t score){
 int seen[MAX_N]={0};int64_t sum=0;
 for(int i=0;i<count;i++){const Box *b=boxes+i;int item=b->item;if(item<0||item>=in->n||seen[item]++)die("Invalid packing item");
  int d[3]={b->dx,b->dy,b->dz},valid=0;for(int q=0;q<in->items[item].count;q++)if(!memcmp(d,in->items[item].options[q],sizeof(d)))valid=1;
  if(!valid||b->x<0||b->y<0||b->z<0||b->x+b->dx>in->cap[0]||b->y+b->dy>in->cap[1]||b->z+b->dz>in->cap[2])die("Invalid placement");
  for(int j=0;j<i;j++)if(overlaps(b,boxes+j))die("Packing overlap");
  sum+=in->items[item].profit;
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
#include "incremental.h"
#include "exchange.h"
#include "schedule.h"
static int read_plan(const char *path,AnnealStage *plan){
 if(!path)return 0;
 FILE *f=fopen(path,"r");if(!f)die("Cannot open reheat plan");int n=0,status;
 double start,interval,target;
 while((status=fscanf(f,"%lf%lf%lf",&start,&interval,&target))==3){
  if(n>=MAX_STAGES||!isfinite(start)||!isfinite(interval)||!isfinite(target)||start<0||interval<=0||target<=0||
     (n==0&&start!=0)||(n>0&&start<=plan[n-1].start))die("Invalid reheat plan");
  plan[n++]=(AnnealStage){start,interval,target};
 }
 if(status!=EOF||n<1)die("Invalid reheat plan rows");
 fclose(f);return n;
}
int main(int argc,char **argv){
 int relaxation=0;
 const char *input=NULL,*output=NULL,*barrier=NULL,*reheat_path=NULL,*repair_python=NULL,*repair_worker=NULL;double seconds=0,rate=.9995,initial_t=-1,cooling_time_scale=1.;uint64_t limit=0,seed=1;int rotations=1,trace_enabled=0,retry_unknown=0,fixed_plan=0,adaptive=0;
 for(int i=1;i<argc;i++){
  if(!strcmp(argv[i],"--adaptive")){adaptive=1;continue;}
  if(!strcmp(argv[i],"--relaxation")){relaxation=1;continue;}
  if(!strcmp(argv[i],"--repair-retries")){retry_unknown=1;continue;}
  if(!strcmp(argv[i],"--no-rotations")){rotations=0;continue;}if(!strcmp(argv[i],"--trace")){trace_enabled=1;continue;}
  if(i+1>=argc)die("Missing option value");
  const char *key=argv[i++],*val=argv[i];
  if(!strcmp(key,"--input"))input=val;else if(!strcmp(key,"--output"))output=val;else if(!strcmp(key,"--start-file"))barrier=val;
  else if(!strcmp(key,"--repair-python"))repair_python=val;else if(!strcmp(key,"--repair-worker"))repair_worker=val;
  else if(!strcmp(key,"--seconds"))seconds=parse_double(val);else if(!strcmp(key,"--iterations"))limit=parse_u64(val);else if(!strcmp(key,"--seed"))seed=parse_u64(val);
  else if(!strcmp(key,"--reheat-plan") || !strcmp(key,"--temperature-plan")){
   if(reheat_path)die("Only one temperature controller is permitted");
   reheat_path=val;fixed_plan=!strcmp(key,"--temperature-plan");
  }
  else if(!strcmp(key,"--cooling-time-scale") || !strcmp(key,"--temperature") || !strcmp(key,"--cooling-rate")){
   adaptive=1;
   if(!strcmp(key,"--cooling-time-scale"))cooling_time_scale=parse_double(val);else if(!strcmp(key,"--cooling-rate"))rate=parse_double(val);else if(!strcmp(key,"--temperature"))initial_t=parse_double(val);
  }else die("Unknown option");
 }
 if((adaptive && reheat_path) || (relaxation && (reheat_path || adaptive || limit)))
  die("Select one timed temperature controller");
 if(!input||!output||(seconds<=0)==(limit==0)||seconds<0||(reheat_path&&limit)||cooling_time_scale<=0||rate<=0||rate>1||(initial_t<0&&initial_t!=-1))die("Usage: anchor_sa --input FILE --output NEW_DIR --seed N (--seconds S | --iterations N) [--no-rotations] [--trace] [--temperature T] [--cooling-rate R] [--cooling-time-scale S] [--start-file PATH] [--relaxation | --adaptive | --reheat-plan FILE | --temperature-plan FILE]");
 if((retry_unknown&&!repair_worker)||(repair_python==NULL)!=(repair_worker==NULL)||(repair_worker&&(seconds<=0||!rotations)))die("Repair requires timed rotation mode and both --repair-python and --repair-worker");
 double setup_cpu=clock_seconds(CLOCK_PROCESS_CPUTIME_ID),setup_start=clock_seconds(CLOCK_MONOTONIC);Instance in;read_instance(&in,input,rotations);RNG rng;rng_seed(&rng,seed);
 AnnealStage plan[MAX_STAGES];int stages=read_plan(reheat_path,plan),stage=0;
 if(relaxation){
  relaxation_plan(plan,seconds,in.total);
  stages=RELAX_BINS;
  fixed_plan=1;
 }else if(seconds>0 && !reheat_path && !adaptive && !repair_worker){
  stages=reheating_plan(plan,seconds,in.total);
 }
 if(stages&&plan[stages-1].start>=seconds)die("Reheat plan extends beyond budget");
 State current,trial,best_state;
 AnchorCache cache;
 if(!anchor_allocate(&cache,&in,&current,&trial,&best_state))die("Cannot allocate AnchorSA workspace");
 initial_state(&current,&in,&rng);
 state_copy(trial,current,in.n);
 state_copy(best_state,current,in.n);
 anchor_reset(&cache,&in,&current);
 Box *best_boxes=cache.best_boxes;int best_count;
 int64_t score=anchor_current(&cache)->profit,best=score;
 best_count=anchor_current(&cache)->count;
 memcpy(best_boxes,anchor_current(&cache)->boxes,(size_t)best_count*sizeof(Box));audit(&in,best_boxes,best_count,best);
 if(mkdir(output,0700))die("Output directory must not already exist and parent must exist");
 FILE *history=open_output(output,"history.jsonl"),*cooling=open_output(output,"cooling.jsonl"),*sample_log=open_output(output,"samples.jsonl"),*trace=trace_enabled?open_output(output,"trace.jsonl"):NULL;
 FILE *reheat_log=stages?open_output(output,fixed_plan?"temperatures.jsonl":"reheats.jsonl"):NULL;
 if(trace)fprintf(trace,"{\"step\":0,\"current\":%"PRId64",\"best\":%"PRId64",\"state_hash\":\"%016"PRIx64"\",\"rng_hash\":\"%016"PRIx64"\"}\n",score,best,state_hash(&current,in.n),rng_hash(&rng));
 FILE *ready=open_output(output,"ready.json");fprintf(ready,"{\"pid\":%ld,\"seed\":%"PRIu64"}\n",(long)getpid(),seed);fclose(ready);
 double setup_seconds=clock_seconds(CLOCK_MONOTONIC)-setup_start;
 if(barrier){struct timespec pause={0,1000000};while(access(barrier,F_OK)!=0)nanosleep(&pause,NULL);}
 double start=(limit||barrier||repair_worker)?clock_seconds(CLOCK_MONOTONIC):setup_start,cpu_start=(limit||barrier||repair_worker)?clock_seconds(CLOCK_PROCESS_CPUTIME_ID):setup_cpu,unix_start=clock_seconds(CLOCK_REALTIME);
 /* Scale the wall-clock observation cadence; retain 100 samples/window,
    three stagnant windows, and a 0.95 temperature multiplier. */
 double sample_interval=stages?plan[0].interval:.01*cooling_time_scale;
 if(stages){initial_t=plan[0].target;cooling_time_scale=sample_interval/.01;}
 double temperature=initial_t<0?fmax(1.,.05*(double)in.total):initial_t,next_sample=start+sample_interval,next_report=5.;
 Plateau plateau={0};uint64_t samples=0,windows=0,changes=0;
 uint64_t steps=0,accepted=0,unchanged=0,accepted_changed=0,recipient_improvements=0,archive_improvements=0,decode_calls=1,late_trials=0;
 uint64_t moves[6]={0};double elapsed=0;event(history,"initial",!stages?0:clock_seconds(CLOCK_MONOTONIC)-start,0,score,best,temperature);fflush(history);
 Exchange exchange={0};exchange.python=repair_python;exchange.worker=repair_worker;exchange.input=input;exchange.output=output;exchange.next=120.;exchange.retries=retry_unknown;
 if(repair_worker){exchange.log=open_output(output,"repairs.jsonl");}double child_cpu_start=children_cpu();
 while(!limit||steps<limit){
  double now=clock_seconds(CLOCK_MONOTONIC);elapsed=now-start;if(seconds>0&&elapsed>=seconds)break;
  while(stages&&stage+1<stages&&elapsed>=plan[stage+1].start){
   double before=temperature;event(history,"stage_end",elapsed,steps,score,best,temperature);
   stage++;temperature=fixed_plan?plan[stage].target:fmax(temperature,plan[stage].target);
   sample_interval=plan[stage].interval;cooling_time_scale=sample_interval/.01;
   plateau=(Plateau){0};next_sample=now+sample_interval;
   fprintf(reheat_log,"{\"stage\":%d,\"scheduled_seconds\":%.17g,\"seconds\":%.9f,\"before\":%.17g,\"target\":%.17g,\"after\":%.17g,\"interval\":%.17g,\"sample\":%"PRIu64",\"steps\":%"PRIu64",\"current\":%"PRId64",\"best\":%"PRId64",\"state_hash\":\"%016"PRIx64"\",\"best_state_hash\":\"%016"PRIx64"\",\"rng_hash\":\"%016"PRIx64"\"}\n",stage,plan[stage].start,elapsed,before,plan[stage].target,temperature,sample_interval,samples,steps,score,best,state_hash(&current,in.n),state_hash(&best_state,in.n),rng_hash(&rng));fflush(reheat_log);
   event(history,fixed_plan?"set_temperature":"reheat",elapsed,steps,score,best,temperature);fflush(history);
  }
  if(!fixed_plan&&seconds>0&&now>=next_sample){
   samples++;next_sample=now+sample_interval;
   double before=temperature,previous=plateau.best_mean;int had_best=plateau.has_best;
   if(plateau_sample(&plateau,score,&temperature)){
    int cooled=plateau.cooled;windows++;changes+=cooled;
    double average=plateau.mean;
    fprintf(cooling,"{\"stage\":%d,",stage);
    fprintf(cooling,"\"seconds\":%.9f,\"sample\":%"PRIu64",\"mean\":%.17g,\"previous_best_mean\":",elapsed,samples,average);
    if(had_best)fprintf(cooling,"%.17g",previous);else fprintf(cooling,"null");
    fprintf(cooling,",\"cooled\":%s,\"before\":%.17g,\"after\":%.17g}\n",cooled?"true":"false",before,temperature);fflush(cooling);
   }
   fprintf(sample_log,"{\"stage\":%d,",stage);
   fprintf(sample_log,"\"seconds\":%.9f,\"sample\":%"PRIu64",\"current\":%"PRId64",\"temperature\":%.17g}\n",elapsed,samples,score,temperature);
  }
  if(exchange.pid){
   int timedout=0,finished=exchange_poll(&exchange,0,now,&timedout);
   if(!finished){struct timespec pause={0,1000000};nanosleep(&pause,NULL);continue;}
   Box *trial_boxes=cache.layouts[1-cache.active].boxes;
   int trial_count=0;
   int64_t repaired=0;int imported=finished==1&&import_state(&in,exchange.response,&trial,trial_boxes,&trial_count,&repaired);
   double completed=clock_seconds(CLOCK_MONOTONIC);elapsed=completed-start;
   int commit=imported&&repaired>best&&completed<=exchange.deadline&&elapsed<=seconds;
   if(commit){
    state_copy(current,trial,in.n);
    state_copy(best_state,trial,in.n);
    score=best=repaired;
    best_count=trial_count;
    memcpy(best_boxes,trial_boxes,(size_t)trial_count*sizeof(Box));
    anchor_reset(&cache,&in,&current);
    exchange.successes++;exchange.last_best=elapsed;exchange.cursor=0;archive_improvements++;
    event(history,"repair_improvement",elapsed,steps,score,best,temperature);fflush(history);
   }else state_copy(trial,current,in.n); /* discard even partially read imports */
   double wall=completed-exchange.began;exchange.spent+=wall;exchange.next=elapsed+60.;
   fprintf(exchange.log,"{\"attempt\":%d,\"start_seconds\":%.9f,\"end_seconds\":%.9f,\"wall_seconds\":%.9f,\"timeout\":%s,\"child_ok\":%s,\"imported\":%s,\"committed\":%s,\"proposal_profit\":%"PRId64",\"best\":%"PRId64"}\n",exchange.calls-1,exchange.began-start,elapsed,wall,timedout?"true":"false",finished==1?"true":"false",imported?"true":"false",commit?"true":"false",repaired,best);fflush(exchange.log);
   continue;
  }
  if(repair_worker&&elapsed>=exchange.next&&elapsed-exchange.last_best>=30.&&exchange.spent<(retry_unknown?.30:.15)*seconds-.1&&seconds-elapsed>.1){exchange_start(&exchange,&in,best_boxes,best_count,best,seed,now,start+seconds,seconds);continue;}
  Change change=propose(&trial,&in,&rng);
  int move=change.move,changed=change.length!=0;
  int64_t proposed=score;
  if(changed){
   proposed=anchor_trial(&cache,&in,&current,&trial)->profit;
   decode_calls++;
  }
  int64_t delta=proposed-score;int accept=delta>=0||uniform(&rng)<exp((double)delta/fmax(temperature,1e-12));
  (void)uniform(&rng); /* Python consumes the zero-probability cooperation draw. */
  elapsed=clock_seconds(CLOCK_MONOTONIC)-start;
  if(seconds>0&&elapsed>seconds){late_trials++;break;}
  steps++;moves[move]++;unchanged+=!changed;recipient_improvements+=delta>0;
  if(accept){
   accepted++;
   if(changed){
    sync_change(current,trial,change);score=proposed;anchor_commit(&cache);accepted_changed++;
   }
  }
  if(proposed>best){
   exchange.last_best=elapsed;exchange.cursor=0;
   best=proposed;state_copy(best_state,trial,in.n);best_count=anchor_current(&cache)->count;
   memcpy(best_boxes,anchor_current(&cache)->boxes,(size_t)best_count*sizeof(Box));
   archive_improvements++;event(history,"improvement",elapsed,steps,score,best,temperature);fflush(history);
  }
  if(limit)temperature*=rate;
  if(trace)fprintf(trace,"{\"step\":%"PRIu64",\"proposal_hash\":\"%016"PRIx64"\",\"proposal_score\":%"PRId64",\"accepted\":%d,\"current\":%"PRId64",\"best\":%"PRId64",\"state_hash\":\"%016"PRIx64"\",\"best_state_hash\":\"%016"PRIx64"\",\"rng_hash\":\"%016"PRIx64"\",\"temperature\":%.17g}\n",steps,state_hash(&trial,in.n),proposed,accept,score,best,state_hash(&current,in.n),state_hash(&best_state,in.n),rng_hash(&rng),temperature);
  if(!accept)sync_change(trial,current,change);
  if(elapsed>=next_report){event(history,"checkpoint",elapsed,steps,score,best,temperature);fflush(history);next_report=elapsed+5.;}
 }
 if(exchange.pid){int timedout=0;exchange_poll(&exchange,1,clock_seconds(CLOCK_MONOTONIC),&timedout);double ended=clock_seconds(CLOCK_MONOTONIC);double wall=ended-exchange.began;exchange.spent+=wall;fprintf(exchange.log,"{\"attempt\":%d,\"start_seconds\":%.9f,\"end_seconds\":%.9f,\"wall_seconds\":%.9f,\"timeout\":true,\"committed\":false,\"best\":%"PRId64"}\n",exchange.calls-1,exchange.began-start,ended-start,wall,best);}
 if(exchange.log)fclose(exchange.log);
 elapsed=clock_seconds(CLOCK_MONOTONIC)-start;double cpu=clock_seconds(CLOCK_PROCESS_CPUTIME_ID)-cpu_start;
 if(reheat_log)fclose(reheat_log);
 fclose(history);fclose(cooling);fclose(sample_log);if(trace)fclose(trace);audit(&in,anchor_current(&cache)->boxes,anchor_current(&cache)->count,score);audit(&in,best_boxes,best_count,best);
 FILE *result=open_output(output,"result.json");
 fprintf(result,"{\"dimensions\":%d,\"projection\":\"%s\",",in.planar?2:3,projection_name(cache.project));
 fprintf(result,"\"repair_retries\":%s,\"repair_allowance_fraction\":%.2f,\"exchange_repack\":%s,\"repair_calls\":%d,\"repair_successes\":%d,\"repair_timeouts\":%d,\"repair_wall_seconds\":%.9f,\"repair_cpu_seconds\":%.9f,",retry_unknown?"true":"false",retry_unknown?.30:.15,repair_worker?"true":"false",exchange.calls,exchange.successes,exchange.timeouts,exchange.spent,children_cpu()-child_cpu_start);
 fprintf(result,"\"cooling_time_scale\":%.17g,\"cooling_sample_interval_seconds\":%.17g,",cooling_time_scale,sample_interval);
 fprintf(result,"\"annealing_policy\":\"%s\",\"stages_entered\":%d,\"stage_plan\":[",relaxation?"relaxation_total":fixed_plan?"fixed_plan":stages?"staged_reheating":"monotone",stages?stage+1:0);
 for(int i=0;i<stages;i++)fprintf(result,"%s{\"start\":%.17g,\"interval\":%.17g,\"target\":%.17g}",i?",":"",plan[i].start,plan[i].interval,plan[i].target);
 fprintf(result,"],");
 fprintf(result,"\"status\":\"complete\",\"solver\":\"anchor_native_c\",\"seed\":%"PRIu64",\"rotations\":%s,\"budget_seconds\":%.17g,\"elapsed_seconds\":%.9f,\"cpu_seconds\":%.9f,\"setup_seconds\":%.9f,\"started_unix\":%.9f,\"steps\":%"PRIu64",\"revenue\":%"PRId64",\"current_revenue\":%"PRId64",\"accepted\":%"PRIu64",\"unchanged\":%"PRIu64",\"accepted_changed\":%"PRIu64",\"recipient_improvements\":%"PRIu64",\"archive_improvements\":%"PRIu64",\"decode_calls\":%"PRIu64",\"late_trials_discarded\":%"PRIu64",\"cooling_samples\":%"PRIu64",\"cooling_windows\":%"PRIu64",\"temperature_changes\":%"PRIu64",\"final_temperature\":%.17g,\"move_counts\":[",seed,rotations?"true":"false",seconds,elapsed,cpu,setup_seconds,unix_start,steps,best,score,accepted,unchanged,accepted_changed,recipient_improvements,archive_improvements,decode_calls,late_trials,samples,windows,changes,temperature);
 for(int m=0;m<6;m++)fprintf(result,"%s%"PRIu64,m?",":"",moves[m]);
 fprintf(result,"],\"packing\":[");
 for(int i=0;i<best_count;i++){Box *b=best_boxes+i;fprintf(result,"%s{\"customer\":%d,\"position\":[%d,%d,%d],\"dims\":[%d,%d,%d]}",i?",":"",in.items[b->item].id,b->x,b->y,b->z,b->dx,b->dy,b->dz);}
 fprintf(result,"],\"current_state\":");write_state(result,&current,in.n);fprintf(result,",\"best_state\":");write_state(result,&best_state,in.n);
 fprintf(result,",\"rng_hash\":\"%016"PRIx64"\",\"packing_audit\":true}\n",rng_hash(&rng));if(fclose(result))die("Result write failed");
 printf("seed=%"PRIu64" profit=%"PRId64" steps=%"PRIu64" seconds=%.3f\n",seed,best,steps,elapsed);
 anchor_release(&cache);
 free(in.items);
 return 0;
}
