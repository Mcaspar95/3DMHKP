/* Exercise every predecessor count up to 1023, then shrink and regrow the
   prefix. A stale tail lane would add an obstacle at the end of the row. */
#include "../src/state.h"
#include "../src/incremental.h"
#include <assert.h>

static void dense(int depth) {
    Instance in={.n=MAX_N,.cap={32767,1,depth}};
    in.items=calloc(in.n,sizeof(AnchorItem));
    assert(in.items);
    for (int i=0;i<in.n;i++)
        in.items[i]=(AnchorItem){.count=1,.options={{1,1,1}},.profit=1};
    configure_geometry(&in);
    assert(in.planar==(depth==1));
    AnchorCache cache;
    State current,trial,best;
    assert(anchor_allocate(&cache,&in,&current,&trial,&best));
    for (int i=0;i<in.n;i++) {
        current.assignment[i]=1;
        current.order[i]=i;
        current.anchor[3*i]=32767;
    }
    anchor_reset(&cache,&in,&current);
    assert(anchor_current(&cache)->count==MAX_N);
    assert(anchor_current(&cache)->boxes[MAX_N-1].x==MAX_N-1);
    int lengths[]={31,32,33,63,64,65,127,128,129,511,512,513,1023,1024};
    for (size_t t=0;t<sizeof lengths/sizeof *lengths;t++) {
        state_copy(trial,current,in.n);
        int n=lengths[t];
        for (int i=0;i<in.n;i++) trial.assignment[i]=i<n;
        trial.anchor[3*(n-1)]=n-1;
        AnchorLayout *layout=anchor_trial(&cache,&in,&current,&trial);
        assert(layout->count==n && layout->boxes[n-1].x==n-1);
    }
    anchor_release(&cache);
    free(in.items);
}

int main(void) {
    dense(1);
    dense(2);
    return 0;
}
