/* Persistent finite-horizon interface. Include the unchanged native search primitives. */
#define main original_main
#include "anchor_sa.c"
#undef main
#include <poll.h>

static void observation(int done,int tick,double elapsed,double budget,int64_t score,int64_t best,int64_t total,
 double temperature,uint64_t steps,uint64_t accepted,uint64_t changed,uint64_t down,uint64_t down_accept,double since){
 printf("{\"done\":%s,\"tick\":%d,\"seconds\":%.9f,\"budget\":%.17g,\"current\":%"PRId64",\"best\":%"PRId64",\"total_profit\":%"PRId64",\"temperature\":%.17g,\"window_steps\":%"PRIu64",\"window_accepted\":%"PRIu64",\"window_changed\":%"PRIu64",\"window_downhill\":%"PRIu64",\"window_downhill_accepted\":%"PRIu64",\"stagnation_seconds\":%.9f}\n",
 done?"true":"false",tick,elapsed,budget,score,best,total,temperature,steps,accepted,changed,down,down_accept,since);fflush(stdout);
}
int main(int argc,char **argv){
 const char *input=NULL,*output=NULL;double budget=300,interval=5;uint64_t seed=1,fixed=0;int trace_on=0;
 for(int i=1;i<argc;i++){
  if(!strcmp(argv[i],"--trace")){trace_on=1;continue;}
  if(i+1>=argc)die("Missing RL option value");
  const char *key=argv[i++],*val=argv[i];
  if(!strcmp(key,"--input"))input=val;else if(!strcmp(key,"--output"))output=val;
  else if(!strcmp(key,"--seconds"))budget=parse_double(val);else if(!strcmp(key,"--interval"))interval=parse_double(val);
  else if(!strcmp(key,"--seed"))seed=parse_u64(val);else if(!strcmp(key,"--fixed-steps-per-action"))fixed=parse_u64(val);else die("Unknown RL option");
 }
 if(!input||!output||budget<=0||interval<=0||fabs(budget/interval-round(budget/interval))>1e-8)die("Invalid RL horizon");
 int decisions=(int)round(budget/interval);if(decisions<1||decisions>10000)die("Invalid decision count");
 double start=clock_seconds(CLOCK_MONOTONIC),cpu_start=clock_seconds(CLOCK_PROCESS_CPUTIME_ID),unix_start=clock_seconds(CLOCK_REALTIME);
 Instance in;read_instance(&in,input,1);RNG rng;rng_seed(&rng,seed);State current,trial,best_state;initial_state(&current,&in,&rng);best_state=current;
 Box cb[MAX_N],tb[MAX_N],bb[MAX_N];int nc,nt,nb;int64_t score=evaluate(&current,&in,cb,&nc),best=score;nb=nc;memcpy(bb,cb,(size_t)nc*sizeof(Box));
 if(mkdir(output,0700))die("Output directory must not exist");
 FILE *hist=open_output(output,"history.jsonl"),*actions=open_output(output,"actions.jsonl"),*trace=trace_on?open_output(output,"trace.jsonl"):NULL;
 uint64_t steps=0,accepted=0,changed_count=0,down=0,down_accept=0,late=0;double temperature=.05*in.total,last_improvement=0,control_wait=0;
 uint64_t ws=0,wa=0,wc=0,wd=0,wda=0;
 event(hist,"initial",fixed?0:clock_seconds(CLOCK_MONOTONIC)-start,steps,score,best,temperature);fflush(hist);
 if(trace)fprintf(trace,"{\"step\":0,\"current\":%"PRId64",\"best\":%"PRId64",\"state_hash\":\"%016"PRIx64"\",\"rng_hash\":\"%016"PRIx64"\"}\n",score,best,state_hash(&current,in.n),rng_hash(&rng));
 int entered=0;
 for(int tick=0;tick<decisions;tick++){
  double elapsed=clock_seconds(CLOCK_MONOTONIC)-start;if(!fixed&&elapsed>=budget)break;
  double logical=fixed?tick*interval:elapsed;
  observation(0,tick,logical,budget,score,best,in.total,temperature,ws,wa,wc,wd,wda,logical-last_improvement);
  double wait_start=clock_seconds(CLOCK_MONOTONIC);
  struct pollfd fd={.fd=STDIN_FILENO,.events=POLLIN};int timeout=fixed?10000:(int)ceil(fmax(0,budget-elapsed)*1000);
  int ok=poll(&fd,1,timeout);if(ok<=0)die("Controller failed to supply an action before deadline");
  char line[128];if(!fgets(line,sizeof(line),stdin))die("Controller disconnected");
  char *end;errno=0;double action=strtod(line,&end);while(*end==' '||*end=='\n'||*end=='\r')end++;
  if(errno||end==line||*end||!isfinite(action)||action<.1||action>.05*in.total+1e-7)die("Invalid RL temperature");
  control_wait+=clock_seconds(CLOCK_MONOTONIC)-wait_start;temperature=action;
  elapsed=clock_seconds(CLOCK_MONOTONIC)-start;if(!fixed&&elapsed>=budget)die("Action arrived after episode deadline");
  entered++;
  fprintf(actions,"{\"tick\":%d,\"seconds\":%.9f,\"temperature\":%.17g,\"current\":%"PRId64",\"best\":%"PRId64",\"steps\":%"PRIu64",\"state_hash\":\"%016"PRIx64"\",\"best_state_hash\":\"%016"PRIx64"\",\"rng_hash\":\"%016"PRIx64"\"}\n",tick,fixed?tick*interval:elapsed,temperature,score,best,steps,state_hash(&current,in.n),state_hash(&best_state,in.n),rng_hash(&rng));fflush(actions);
  ws=wa=wc=wd=wda=0;double stop=start+fmin(budget,(tick+1)*interval);
  while(fixed?ws<fixed:clock_seconds(CLOCK_MONOTONIC)<stop){
   (void)propose(&trial,&current,&in,&rng);int changed=memcmp(&trial,&current,sizeof(State))!=0;int64_t proposed;
   if(changed)proposed=evaluate(&trial,&in,tb,&nt);else{proposed=score;nt=nc;memcpy(tb,cb,(size_t)nc*sizeof(Box));}
   int64_t delta=proposed-score;int accept=delta>=0||uniform(&rng)<exp((double)delta/fmax(temperature,1e-12));(void)uniform(&rng);
   elapsed=clock_seconds(CLOCK_MONOTONIC)-start;if(!fixed&&elapsed>budget){late++;break;}
   steps++;ws++;changed_count+=changed;wc+=changed;down+=delta<0;wd+=delta<0;down_accept+=delta<0&&accept;wda+=delta<0&&accept;
   if(accept){current=trial;score=proposed;nc=nt;memcpy(cb,tb,(size_t)nc*sizeof(Box));accepted++;wa++;}
   if(proposed>best){best=proposed;best_state=trial;nb=nt;memcpy(bb,tb,(size_t)nt*sizeof(Box));last_improvement=fixed?tick*interval:elapsed;event(hist,"improvement",last_improvement,steps,score,best,temperature);}
   if(trace)fprintf(trace,"{\"step\":%"PRIu64",\"proposal_hash\":\"%016"PRIx64"\",\"proposal_score\":%"PRId64",\"accepted\":%d,\"current\":%"PRId64",\"best\":%"PRId64",\"state_hash\":\"%016"PRIx64"\",\"best_state_hash\":\"%016"PRIx64"\",\"rng_hash\":\"%016"PRIx64"\",\"temperature\":%.17g}\n",steps,state_hash(&trial,in.n),proposed,accept,score,best,state_hash(&current,in.n),state_hash(&best_state,in.n),rng_hash(&rng),temperature);
  }
  event(hist,"checkpoint",fixed?(tick+1)*interval:clock_seconds(CLOCK_MONOTONIC)-start,steps,score,best,temperature);fflush(hist);
 }
 double elapsed=clock_seconds(CLOCK_MONOTONIC)-start,cpu=clock_seconds(CLOCK_PROCESS_CPUTIME_ID)-cpu_start;
 audit(&in,cb,nc,score);audit(&in,bb,nb,best);
 FILE *f=open_output(output,"result.json");
 fprintf(f,"{\"status\":\"complete\",\"solver\":\"anchor_native_rl\",\"seed\":%"PRIu64",\"rotations\":true,\"budget_seconds\":%.17g,\"elapsed_seconds\":%.9f,\"cpu_seconds\":%.9f,\"started_unix\":%.9f,\"steps\":%"PRIu64",\"revenue\":%"PRId64",\"current_revenue\":%"PRId64",\"decisions\":%d,\"fixed_steps_per_action\":%"PRIu64",\"controller_wait_seconds\":%.9f,\"late_trials_discarded\":%"PRIu64",\"accepted\":%"PRIu64",\"changed\":%"PRIu64",\"downhill\":%"PRIu64",\"downhill_accepted\":%"PRIu64",\"packing\":[",seed,budget,elapsed,cpu,unix_start,steps,best,score,entered,fixed,control_wait,late,accepted,changed_count,down,down_accept);
 for(int i=0;i<nb;i++){Box *b=bb+i;fprintf(f,"%s{\"customer\":%d,\"position\":[%d,%d,%d],\"dims\":[%d,%d,%d]}",i?",":"",in.ids[b->item],b->x,b->y,b->z,b->dx,b->dy,b->dz);}
 fprintf(f,"],\"current_state\":");write_state(f,&current,in.n);fprintf(f,",\"best_state\":");write_state(f,&best_state,in.n);fprintf(f,",\"rng_hash\":\"%016"PRIx64"\",\"packing_audit\":true}\n",rng_hash(&rng));
 fclose(f);fclose(hist);fclose(actions);if(trace)fclose(trace);
 observation(1,entered,fixed?decisions*interval:elapsed,budget,score,best,in.total,temperature,ws,wa,wc,wd,wda,(fixed?decisions*interval:elapsed)-last_improvement);
 return 0;
}
