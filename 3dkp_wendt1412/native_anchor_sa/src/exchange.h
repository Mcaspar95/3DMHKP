/* Optional transactional macro-neighborhood. The child shares the caller's CPU
   affinity; waiting, model construction and state import consume the SA budget.
   No child runs concurrently with SA proposals. */
#include <signal.h>
#include <sys/wait.h>
#include <sys/resource.h>
#include <fcntl.h>
typedef struct {
 const char *python,*worker,*input,*output;pid_t pid;
 double began,deadline,spent,next,last_best;int calls,successes,timeouts,cursor,retries;
 char request[4096],response[4096];FILE *log;
} Exchange;
static int import_state(const Instance *in,const char *path,State *state,Box *boxes,int *count,int64_t *profit){
 FILE *f=fopen(path,"r");if(!f)return 0;
 int64_t claimed=0;int valid=fscanf(f,"%"SCNd64,&claimed)==1&&claimed>0;
 State s=*state;int *parts[]={s.assignment,s.order,s.orientation,s.anchor};int sizes[]={in->n,in->n,in->n,3*in->n};
 for(int k=0;k<4&&valid;k++)for(int i=0;i<sizes[k];i++)if(fscanf(f,"%d",parts[k]+i)!=1){valid=0;break;}
 char extra;if(valid&&fscanf(f," %c",&extra)==1)valid=0;fclose(f);if(!valid)return 0;
 int seen[MAX_N]={0};
 for(int i=0;i<in->n;i++){
  if(s.assignment[i]<0||s.assignment[i]>1||s.order[i]<0||s.order[i]>=in->n||seen[s.order[i]]++||s.orientation[i]<0||s.orientation[i]>=in->items[i].count)return 0;
  if(in->planar && s.anchor[3*i+2]!=0)return 0;
  for(int a=0;a<3;a++)if(s.anchor[3*i+a]<0||s.anchor[3*i+a]>in->cap[a])return 0;
 }
 int64_t decoded=evaluate(&s,in,boxes,count);if(decoded!=claimed)return 0;
 int assigned=0;for(int i=0;i<in->n;i++)assigned+=s.assignment[i];if(assigned!=*count)return 0;
 /* Require exact coordinate round-trip as well as score and selection. */
 for(int i=0;i<*count;i++){Box *b=boxes+i;int *p=s.anchor+3*b->item;if(b->x!=p[0]||b->y!=p[1]||b->z!=p[2])return 0;}
 audit(in,boxes,*count,decoded);*profit=decoded;return 1;
}
static void exchange_start(Exchange *x,const Instance *in,const Box *boxes,int count,int64_t best,uint64_t seed,double now,double global_deadline,double budget){
 int optional=x->calls%2;double fraction=x->retries?.30:.15;double call_limit=x->retries&&!optional?60.:10.;
 x->began=now;x->deadline=fmin(global_deadline,now+fmin(call_limit,fraction*budget-x->spent));
 if(snprintf(x->request,sizeof(x->request),"%s/repair_%02d.request.json",x->output,x->calls)>=(int)sizeof(x->request)||snprintf(x->response,sizeof(x->response),"%s/repair_%02d.response",x->output,x->calls)>=(int)sizeof(x->response))die("Repair path too long");
 FILE *f=fopen(x->request,"w");if(!f)die("Cannot write repair request");
 fprintf(f,"{\"retry_unknown\":%s,\"seed\":%"PRIu64",\"attempt\":%d,\"cursor\":%d,\"mode\":\"%s\",\"profit\":%"PRId64",\"packing\":[",x->retries?"true":"false",seed,x->calls,x->cursor,optional?"optional":"exchange",best);
 for(int i=0;i<count;i++){const Box *b=boxes+i;fprintf(f,"%s{\"customer\":%d,\"position\":[%d,%d,%d],\"dims\":[%d,%d,%d]}",i?",":"",in->items[b->item].id,b->x,b->y,b->z,b->dx,b->dy,b->dz);}
 fprintf(f,"]}\n");fclose(f);if(!optional)x->cursor+=2;x->calls++;
 char deadline[64],errors[4096];snprintf(deadline,sizeof(deadline),"%.9f",x->deadline);
 if(snprintf(errors,sizeof(errors),"%s/repair_worker.log",x->output)>=(int)sizeof(errors))die("Repair log path too long");
 fflush(NULL);x->pid=fork();if(x->pid<0)die("Cannot fork repair worker");
 if(x->pid==0){int fd=open(errors,O_WRONLY|O_CREAT|O_APPEND,0600);if(fd>=0){dup2(fd,STDERR_FILENO);dup2(fd,STDOUT_FILENO);close(fd);}execl(x->python,x->python,x->worker,x->input,x->request,x->response,deadline,(char *)NULL);_exit(127);}
}
static int exchange_poll(Exchange *x,int force,double now,int *timedout){
 int status=0;pid_t done=waitpid(x->pid,&status,WNOHANG);*timedout=0;
 if(done<0)die("Cannot wait for repair child");
 if(!done&&(force||now>=x->deadline)){if(kill(x->pid,SIGKILL)&&errno!=ESRCH)die("Cannot stop repair child");while(waitpid(x->pid,&status,0)<0){if(errno!=EINTR)die("Cannot reap repair child");}*timedout=1;x->timeouts++;done=x->pid;}
 if(!done)return 0;
 x->pid=0;return WIFEXITED(status)&&WEXITSTATUS(status)==0?1:2;
}
static double children_cpu(void){struct rusage r;if(getrusage(RUSAGE_CHILDREN,&r))die("getrusage failed");return r.ru_utime.tv_sec+r.ru_utime.tv_usec*1e-6+r.ru_stime.tv_sec+r.ru_stime.tv_usec*1e-6;}
