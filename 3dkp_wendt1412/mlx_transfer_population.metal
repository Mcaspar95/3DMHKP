uint tid=thread_position_in_threadgroup.x;
uint b=threadgroup_position_in_grid.x;
uint go=b*N*N, po=b*3*N;
threadgroup int current[WIDTH];
threadgroup int trial[WIDTH];
threadgroup int next_dist[WIDTH];
threadgroup int changed[WIDTH];
threadgroup int scratch[4*N];
threadgroup int proposal[11];
threadgroup uint state[10];
threadgroup int activity;
threadgroup int control[6];
threadgroup int reduction[WIDTH];
threadgroup uint masks[(STAGE>=4 ? (N+1)*((N+31)/32) : 1)];
threadgroup int shared_dims[3*N];
threadgroup int shared_profits[N];
threadgroup int shared_cap[3];
if(tid<3*N)shared_dims[tid]=dims[tid];
if(tid<N)shared_profits[tid]=profits[tid];
if(tid<3)shared_cap[tid]=cap[tid];
for(uint k=tid;k<N*N;k+=WIDTH) {adj_out[go+k]=adj[go+k];best_adj_out[go+k]=best_adj[go+k];}
if(tid<3*N) {current[tid]=pos[po+tid];best_pos_out[po+tid]=best_pos[po+tid];}
else current[tid]=0;
if(tid<10)state[tid]=meta[b*10+tid];
threadgroup_barrier(mem_flags::mem_device|mem_flags::mem_threadgroup);
for(int step=0;step<STEPS;++step) {
    if(STAGE>0)pg_propose(N,adj_out+go,shared_dims,shared_profits,shared_cap,current,state,scratch,proposal,tid,WIDTH,STAGE,control,reduction,masks);
    else if(tid==0)pc_propose(N,adj_out+go,shared_dims,shared_profits,shared_cap,current,state,scratch,proposal);
    threadgroup_barrier(mem_flags::mem_device|mem_flags::mem_threadgroup);
    if(proposal[0]) {
        trial[tid]=0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(int round=0;round<N;++round) {
            int value=0;
            if(tid<3*N) {
                int j=tid/3,a=tid%3;
                for(int i=0;i<N;++i)if(adj_out[go+i*N+j]==a+1)value=max(value,trial[i*3+a]+dims[i*3+a]);
            }
            next_dist[tid]=value;changed[tid]=(value!=trial[tid]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if(STAGE>=2) {
                int count=pg_sum(changed[tid],tid,WIDTH,reduction);
                if(tid==0)activity=count!=0;
            } else if(tid==0){activity=0;for(int k=0;k<3*N;++k)activity|=changed[k];}
            trial[tid]=next_dist[tid];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if(!activity)break;
        }
        if(STAGE>=2) {
            int contribution=0;
            if(tid<N && trial[3*tid]<=shared_cap[0]-shared_dims[3*tid] && trial[3*tid+1]<=shared_cap[1]-shared_dims[3*tid+1] && trial[3*tid+2]<=shared_cap[2]-shared_dims[3*tid+2])contribution=shared_profits[tid];
            int score=pg_sum(contribution,tid,WIDTH,reduction);
            if(tid==0)pg_finish(N,adj_out+go,shared_dims,shared_profits,shared_cap,trial,state,proposal,!activity,temperature[min(state[3]-1,uint(TEMP_COUNT-1))],acceptance,score);
        } else {
        if(tid==0)pc_finish(N,adj_out+go,shared_dims,shared_profits,shared_cap,trial,state,proposal,!activity,temperature[min(state[3]-1,uint(TEMP_COUNT-1))],acceptance);
        }
        threadgroup_barrier(mem_flags::mem_device|mem_flags::mem_threadgroup);
        if(proposal[9] && tid<3*N)current[tid]=trial[tid];
        if(proposal[10]) {
            for(uint k=tid;k<N*N;k+=WIDTH)best_adj_out[go+k]=adj_out[go+k];
            if(tid<3*N)best_pos_out[po+tid]=trial[tid];
        }
        threadgroup_barrier(mem_flags::mem_device|mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_device|mem_flags::mem_threadgroup);
}
if(tid<3*N)pos_out[po+tid]=current[tid];
if(tid<10)meta_out[b*10+tid]=state[tid];
