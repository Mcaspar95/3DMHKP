/* Box type, overlap check and repair function extracted verbatim from native_decoder.c. */
typedef struct { int item, x, y, z, dx, dy, dz; } Box;

static int overlaps(const Box *a, const Box *b) {
    return a->x < b->x + b->dx && b->x < a->x + a->dx &&
           a->y < b->y + b->dy && b->y < a->y + a->dy &&
           a->z < b->z + b->dz && b->z < a->z + a->dz;
}

int nd_anchor_pack(int n, const int *order, const int *dims,
                   const double *weights, double capacity,
                   const int *container, const int *anchors, Box *out) {
    int placed = 0;
    double load = 0.0;
    for (int step = 0; step < n; ++step) {
        int item = order[step];
        int dx=dims[3*item], dy=dims[3*item+1], dz=dims[3*item+2];
        int pos[3] = {anchors[3*item], anchors[3*item+1], anchors[3*item+2]};
        int edge[3] = {dx,dy,dz};
        int axis = 0, feasible = 1;
        while (axis < 3 && feasible) {
            int lower=0, upper=2147483647;
            for (int p=0; p<placed; ++p) {
                int qpos[3]={out[p].x,out[p].y,out[p].z};
                int qedge[3]={out[p].dx,out[p].dy,out[p].dz};
                int touches=1;
                for (int d=0; d<3; ++d) if (d != axis &&
                    (qpos[d] >= pos[d]+edge[d] || qpos[d]+qedge[d] <= pos[d])) {
                    touches=0; break;
                }
                if (touches) {
                    int far=qpos[axis]+qedge[axis];
                    if (far <= pos[axis]) {
                        if (far > lower) lower=far;
                    } else if (qpos[axis] < upper) upper=qpos[axis];
                }
            }
            if ((long long)upper-lower < edge[axis]) feasible=0;
            else if (pos[axis] > lower) { pos[axis]=lower; axis=0; }
            else ++axis;
        }
        if (!feasible || pos[0]+dx>container[0] || pos[1]+dy>container[1] ||
            pos[2]+dz>container[2] || (capacity>=0 && load+weights[item]>capacity+1e-9))
            continue;
        out[placed++] = (Box){item,pos[0],pos[1],pos[2],dx,dy,dz};
        load += weights[item];
    }
    return placed;
}
