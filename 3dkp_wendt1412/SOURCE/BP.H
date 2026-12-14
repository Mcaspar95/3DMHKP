/*
    BP.H
    Bin Packing Algorithms

*/


/*  Macro Definitions  */

#define YES 1
#define NO 0

#define GRAPHICS    YES              /* enables graphics display */
#define DIM         3               /* dimension of vector space */
#define NORIENT     6               /* number of orientations (= DIM!) */


#define NEW(data,count)             calloc(sizeof(data),count)
#define CLR(addr,data,count)        memset(addr,0,sizeof(data)*count)

/*  Data Structures  */

typedef struct {                    /* parallelepiped (box or container) */
    unsigned edge[ DIM ];
} block;

typedef struct {                    /* location in vector space */
    unsigned coord[ DIM ];
} vector;

typedef struct {                    /* packing structure */
    unsigned nPieces;
    unsigned maxPieces;
    block Container;                /* minimum size of required container */
    block *Piece;                   /* list of piece dimensions */
    vector *Location;               /* list of piece locations */
    unsigned *PcNo;                 /* list of piece numbers */
} packing;

typedef struct {                    /* problem data */
    block Container;                /* container size */
    unsigned nPieces;               /* number of pieces */
    block *Piece;                   /* sizes of pieces */
    unsigned *Revenue;              /* revenues of pieces */
} problem;


/*  Function prototypes  */

int create_packing( packing *, unsigned );
void clear_packing( packing * );
void kill_packing( packing * );
void draw_packing( packing * );
int read_problem( problem *, char * );
int fit_to_packing( packing *, block *, vector *,
 unsigned, block *, vector *, block * );
int add_to_packing( packing *, block *, vector *, unsigned );
int fits( block *Inner, block *Outer );
unsigned volume( block *Blk );
void rotate_piece( block *, unsigned, block * );

static int shift_to_origin( packing *, block *, vector * );
static int parse_line( FILE * );
static void match_string( char * );
static void read_uint( unsigned * );
static void read_block( block * );
static void error_message( char * );
static void draw_box( block *, vector * );
