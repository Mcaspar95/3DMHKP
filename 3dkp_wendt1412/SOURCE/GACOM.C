/*
    GA.C
    A general genetic algorithm for bin packing

*/ 


#include "bp.c"


/*  global constants and compilation options  */

#define ABS 1
#define REL 0

#define GOLDEN      1
#define NOINDIV     150             /* number of individuals */
#define NICHESIZE   0               /* niche sample size (no niches if = 0) */
#define SCALING     YES             /* enables fitness scaling */
#define LOCATION    ABS             /* absolute or relative location code */
#define ANNEAL      NO              /* enables decreasing mutation rates */


double  p_mut =     0.01;          /* random mutation rate */
                                    /* a rate of 0.01 seemed appropriate
                                        for absolute location coding,
                                        whereas 0.001 is sufficient for
                                        relative location coding */
double  p_heu =     0.0001;          /* heuristic mutation rate */
double  p_com =     0.01;          /* combination mutation rate */  
double  p_xov =     0.6;            /* crossing-over rate */
#if SCALING == YES
double  sel_press = 2.0;            /* selective pressure */
#endif


/*  global data  */

problem Prob;                       /* problem data structure */

typedef struct {
    unsigned *PcNo;                 /* packing order of pieces */
    unsigned *Orient;               /* orientation of pieces */
#if LOCATION == ABS
    vector *Loc;                    /* absolute location of pieces */
#elif LOCATION == REL
    unsigned *Support;              /* piece for packing onto */
    unsigned *Side;                 /* side of piece to pack onto */
#endif
} genom;

typedef struct {
    unsigned nIndiv;                /* population size */
    unsigned Best;                  /* number of best individual */
    genom *Indiv;                   /* the actual individuals (gene pool) */
    unsigned *ObjFunc;              /* objective function array */
    double *RepCoeff;               /* reproduction coefficient array */
    genom *RepPool;                 /* reproduction candidates (mating pool) */
    unsigned *RepCandNo;            /* numbers of selected candidates */
} population;

#if GRAPHICS == YES
static fg_box_t TextPort = { 0, 460, 639, 479 };
#endif
static unsigned BestSoFar = 0;
static double Average;


/*  function prototypes  */

void create_pop( population *, unsigned );
void eval_pop( population * );
void print_pop( population *, unsigned );
void select_pop( population * );
void xover_pop( population * );
void mutate_pop( population * );
void heuristic_pop( population * );
void combine_pop( population * );     
void print_indiv( genom * );
unsigned construct( packing *, genom * );
double distance( genom *, genom * );


/*  function definitions  */

void create_pop( population *Pop, unsigned PopSize )
/*
    Creates a population of the given size, allocating memory and
    initializing the individuals' genotypes.
*/
{
    unsigned iIndiv, iPiece, d, jPiece, Tmp;

    /* allocate memory for and initialize population data */
    Pop->nIndiv = PopSize;
    Pop->Indiv = NEW( genom, PopSize );
    Pop->ObjFunc = NEW( unsigned, PopSize );
    Pop->RepCoeff = NEW( double, PopSize );
    Pop->RepCandNo = NEW( unsigned, PopSize * 2 );      /* sic! */
    Pop->RepPool = NEW( genom, PopSize );

    /* initialize gene pool and mating pool */
    for( iIndiv = 0; iIndiv < Pop->nIndiv; iIndiv++ ) {

    /* allocate memory for every individual of the gene pool */
        Pop->Indiv[ iIndiv ].PcNo = NEW( unsigned, Prob.nPieces );
        Pop->Indiv[ iIndiv ].Orient = NEW( unsigned, Prob.nPieces );
#if LOCATION == ABS
        Pop->Indiv[ iIndiv ].Loc = NEW( vector, Prob.nPieces );
#elif LOCATION == REL
        Pop->Indiv[ iIndiv ].Support = NEW( unsigned, Prob.nPieces );
        Pop->Indiv[ iIndiv ].Side = NEW( unsigned, Prob.nPieces );
#endif

    /* initialize order chromosomes with the natural numerical order,
       and allele chromosomes with random data */
        for( iPiece = 0; iPiece < Prob.nPieces; iPiece++ ) {
            Pop->Indiv[ iIndiv ].PcNo[ iPiece ] = iPiece;
            Pop->Indiv[ iIndiv ].Orient[ iPiece ] = random() * NORIENT;
#if LOCATION == ABS
            for( d = 0; d < DIM; d++ ) {
                Pop->Indiv[ iIndiv ].Loc[ iPiece ].coord[ d ] =
                 random() * Prob.Container.edge[ d ];
            }
#elif LOCATION == REL
            Pop->Indiv[ iIndiv ].Support[ iPiece ] = random() * Prob.nPieces;
            Pop->Indiv[ iIndiv ].Side[ iPiece ] = random() * DIM;
#endif
        }

    /* scramble order chromosomes to get a random order */
                                    /* a heuristic order could be generated
                                        here in order to get good solutions
                                        more quickly; however, the heuristic
                                        mutation operator already pursues
                                        exactly this purpose */
        for( iPiece = 0; iPiece < Prob.nPieces; iPiece++ ) {
            jPiece = random() * Prob.nPieces;
            Tmp = Pop->Indiv[ iIndiv ].PcNo[ jPiece ];
            Pop->Indiv[ iIndiv ].PcNo[ jPiece ] =
             Pop->Indiv[ iIndiv ].PcNo[ iPiece ];
            Pop->Indiv[ iIndiv ].PcNo[ iPiece ] = Tmp;
        }

    /* allocate memory for every individual of the mating pool */
        Pop->RepPool[ iIndiv ].PcNo = NEW( unsigned, Prob.nPieces );
        Pop->RepPool[ iIndiv ].Orient = NEW( unsigned, Prob.nPieces );
#if LOCATION == ABS
        Pop->RepPool[ iIndiv ].Loc = NEW( vector, Prob.nPieces );
#elif LOCATION == REL
        Pop->RepPool[ iIndiv ].Support = NEW( unsigned, Prob.nPieces );
        Pop->RepPool[ iIndiv ].Side = NEW( unsigned, Prob.nPieces );
#endif
    }
}

void eval_pop( population *Pop )
/*
    Evaluates the objective function for every individual in the current
    population.
*/
{
    unsigned iIndiv;
    static packing Pck;

    create_packing( &Pck, Prob.nPieces );
    Pop->Best = 0;
    Average = 0.0;
    for( iIndiv = 0; iIndiv < Pop->nIndiv; iIndiv++ ) {
        clear_packing( &Pck );
        Average += Pop->ObjFunc[ iIndiv ] =
         construct( &Pck, &Pop->Indiv[ iIndiv ] );
        if( Pop->ObjFunc[ iIndiv ] > Pop->ObjFunc[ Pop->Best ] )
            Pop->Best = iIndiv;
    }
    Average /= Pop->nIndiv;
    kill_packing( &Pck );
}

void print_pop( population *Pop, unsigned Gen )
/*
    Prints the statistics of the current population.
*/
{
    static char Buffer[ 100 ];
#if GRAPHICS == YES
    static fg_box_t ViewPort;
#endif

    sprintf( Buffer, "Gen.%4u: Avg=%9.2f  Opt=%6u [%6u]",
     Gen, Average, Pop->ObjFunc[ Pop->Best ], BestSoFar );
#if GRAPHICS == YES
    fg_fillbox( 0, FG_MODE_SET, ~0, TextPort );
    fg_puts( 7, FG_MODE_SET, ~0, FG_ROT0, 10, 460, Buffer, TextPort );
#else
    puts( Buffer );
#endif
}

void select_pop( population *Pop )
/*
    Performs the selection operator on the current population, choosing
    adequate candidates for reproduction.
*/
{
    unsigned iIndiv, jIndiv, Tmp;
    genom *TmpPtr;
    double RouletteWheel;
    double *Fitness = NEW( double, Pop->nIndiv ),
     FitMax = HUGE_VAL,
     FitMin = 0.0,
     FitAvg = 0.0;
    double CompPress;
#if SCALING == YES
    double eff_scalf;
#endif

    /* determine (possibly niche dependent) raw fitness values */
    for( iIndiv = 0; iIndiv < Pop->nIndiv; iIndiv++ ) {
        CompPress = 1.0;
        for( jIndiv = 0; jIndiv < NICHESIZE; jIndiv++ )
            CompPress += 1.0 - distance( &Pop->Indiv[ iIndiv ],
             &Pop->Indiv[ (unsigned)( random() * Pop->nIndiv ) ] );
        FitAvg +=
         Fitness[ iIndiv ] = Pop->ObjFunc[ iIndiv ] / CompPress;
        if( Fitness[ iIndiv ] > FitMax )
            FitMax = Fitness[ iIndiv ];
        else if( Fitness[ iIndiv ] < FitMin )
            FitMin = Fitness[ iIndiv ];
    }
    FitAvg /= Pop->nIndiv;

#if SCALING == YES
    /* determine effective fitness scaling factor */
    if( FitMin == FitMax )
        eff_scalf = 1.0;
    else if( ( FitMin - FitAvg ) * ( 1.0 + sel_press ) - FitAvg > 0.0 )
        eff_scalf = 1.0 + sel_press;
    else
        eff_scalf = FitAvg / ( FitAvg - FitMin );

    /* determine reproduction coefficients with scaling */
    for( iIndiv = 0; iIndiv < Pop->nIndiv; iIndiv++ )
        Pop->RepCoeff[ iIndiv ] =
         ( eff_scalf * ( Fitness[ iIndiv ] - FitAvg ) + FitAvg ) * 2.0 / FitAvg;
#else
    /* determine reproduction coefficients without scaling */
    for( iIndiv = 0; iIndiv < Pop->nIndiv; iIndiv++ )
        Pop->RepCoeff[ iIndiv ] = Fitness[ iIndiv ] * 2.0 / FitAvg;
#endif

    /* perform "stochastic universal sampling" for choosing mates */
    iIndiv = jIndiv = 0;
    RouletteWheel = random() - Pop->RepCoeff[ 0 ];
    while( jIndiv < Pop->nIndiv * 2 ) {
        if( RouletteWheel < 0.0 ) {
            Pop->RepCandNo[ jIndiv++ ] = iIndiv;
            RouletteWheel += 1.0;
        }
        else
            RouletteWheel -= Pop->RepCoeff[ ++iIndiv ];
    }

    /* scramble mates (more fun, less incest) */
    for( iIndiv = 0; iIndiv < Pop->nIndiv * 2; iIndiv++ ) {
        jIndiv = random() * Pop->nIndiv * 2;
        Tmp = Pop->RepCandNo[ iIndiv ];
        Pop->RepCandNo[ iIndiv ] = Pop->RepCandNo[ jIndiv ];
        Pop->RepCandNo[ jIndiv ] = Tmp;
    }

    free( Fitness );
}


void xover_pop( population *Pop)
/*
    Creates a new population by recombining the chosen mating candidates.
*/
{
    register unsigned startChild, iChild, iPiece, jPiece, Tmp, d;
    register unsigned XPoint, XPoint2;
    genom *Parent[ 2 ];
    register genom *TmpPtr;
    register int Best = Pop->Best;
    register long nextx = next_event( p_xov );
    int *FromParent0 = NEW( int, Prob.nPieces );

    /* turn gene pool into mating pool (and vice versa, recycling memory) */
    TmpPtr = Pop->RepPool;
    Pop->RepPool = Pop->Indiv;
    Pop->Indiv = TmpPtr;

if (GOLDEN == 1) {
   
        startChild = 1;
        for( iPiece = 0; iPiece < Prob.nPieces; iPiece++ )
          {
            Pop->Indiv[0].Orient[ iPiece ] =
             Pop->RepPool[Best].Orient[ iPiece ];

#if LOCATION == REL
            Pop->Indiv[0].Support[ iPiece ] =
             Pop->RepPool[Best].Support[ iPiece ];
            Pop->Indiv[0].Side[ iPiece ] =
             Pop->RepPool[Best].Side[ iPiece ];


#elif LOCATION == ABS
   
        for( d = 0; d < DIM; d++ ) 
            Pop->Indiv[0].Loc[ iPiece ].coord[ d ] =
             Pop->RepPool[Best].Loc[ iPiece ].coord[ d ];
#endif
            Pop->Indiv[0].PcNo[ iPiece ] =
             Pop->RepPool[Best].PcNo[ iPiece ];
       }
} else {
      startChild = 0;
}

    /* create a child from each successive pair of parents */

    for( iChild = startChild; iChild < Pop->nIndiv; iChild++ ) {
        Parent[ 0 ] = &Pop->RepPool[ Pop->RepCandNo[ iChild * 2 ] ];
        Parent[ 1 ] = &Pop->RepPool[ Pop->RepCandNo[ iChild * 2 + 1 ] ];

    /* perform simple crossover with orientation chromosomes */
                                    /* in an earlier version, simple
                                        crossover was performed with
                                        one and the same XPoint for all
                                        allele chromosomes of an
                                        individual, which however was
                                        not as good as this method */

 
        if( --nextx )
            XPoint = Prob.nPieces;
        else {
            XPoint = random() * ( Prob.nPieces - 1 );
            nextx = next_event( p_xov );
        }
        for( iPiece = 0; iPiece < Prob.nPieces; iPiece++ )
            Pop->Indiv[ iChild ].Orient[ iPiece ] =
             Parent[ iPiece > XPoint ]->Orient[ iPiece ];

#if LOCATION == REL
    /* perform simple crossover with support chromosomes */
        if( --nextx )
            XPoint = Prob.nPieces;
        else {
            XPoint = random() * ( Prob.nPieces - 1 );
            nextx = next_event( p_xov );
        }
        for( iPiece = 0; iPiece < Prob.nPieces; iPiece++ )
            Pop->Indiv[ iChild ].Support[ iPiece ] =
             Parent[ iPiece > XPoint ]->Support[ iPiece ];

    /* perform simple crossover with side chromosomes */
        if( --nextx )
            XPoint = Prob.nPieces;
        else {
            XPoint = random() * ( Prob.nPieces - 1 );
            nextx = next_event( p_xov );
        }
        for( iPiece = 0; iPiece < Prob.nPieces; iPiece++ )
            Pop->Indiv[ iChild ].Side[ iPiece ] =
             Parent[ iPiece > XPoint ]->Side[ iPiece ];

#elif LOCATION == ABS
    /* perform simple crossover with location chromosomes */
        for( d = 0; d < DIM; d++ ) {
            if( --nextx )
                XPoint = Prob.nPieces;
            else {
                XPoint = random() * ( Prob.nPieces - 1 );
                nextx = next_event( p_xov );
            }
            for( iPiece = 0; iPiece < Prob.nPieces; iPiece++ )
                Pop->Indiv[ iChild ].Loc[ iPiece ].coord[ d ] =
                 Parent[ iPiece > XPoint ]->Loc[ iPiece ].coord[ d ];
        }
#endif

    /* perform order crossover with permutation chromosomes */
        CLR( FromParent0, int, Prob.nPieces );
        if( --nextx ) {
            XPoint = 0;
            XPoint2 = Prob.nPieces;
        }
        else {
            XPoint = random() * Prob.nPieces;
            XPoint2 = random() * Prob.nPieces;
            if( XPoint > XPoint2 ) {
                iPiece = XPoint;
                XPoint = XPoint2;
                XPoint2 = iPiece;
            }
            XPoint2++;
            nextx = next_event( p_xov );
        }
    /* copy genes before first crossing point from parent #0 */
        for( iPiece = 0; iPiece < XPoint; iPiece++ ) {
            FromParent0[
             Pop->Indiv[ iChild ].PcNo[ iPiece ] = Parent[ 0 ]->PcNo[ iPiece ]
             ] = 1;
        }
    /* copy genes after second crossing point from parent #0 */
        for( iPiece = XPoint2; iPiece < Prob.nPieces; iPiece++ ) {
            FromParent0[
             Pop->Indiv[ iChild ].PcNo[ iPiece ] = Parent[ 0 ]->PcNo[ iPiece ]
             ] = 1;
        }
    /* rearrange genes between crossing points according to parent #1 */
        jPiece = 0;
        for( iPiece = XPoint; iPiece < XPoint2; iPiece++, jPiece++ ) {
            while( FromParent0[ Tmp = Parent[ 1 ]->PcNo[ jPiece ] ] )
                jPiece++;
            Pop->Indiv[ iChild ].PcNo[ iPiece ] = Tmp;
        }
     
    }

    free( FromParent0 );
}



void mutate_pop( population *Pop )
/*
    Performs the random mutation operator on the population.
*/
{
    unsigned iIndiv, iPiece, d, Tmp;
    long nextm = next_event( p_mut );
    genom *pIndiv;

    for( iIndiv = 0; iIndiv < Pop->nIndiv; iIndiv++ ) {
        pIndiv = &Pop->Indiv[ iIndiv ];

    /* order mutation of order chromosome */
        while( nextm < Prob.nPieces ) {
            iPiece = random() * Prob.nPieces;
            Tmp = pIndiv->PcNo[ iPiece ];
            pIndiv->PcNo[ iPiece ] = pIndiv->PcNo[ nextm ];
            pIndiv->PcNo[ nextm ] = Tmp;
            nextm += next_event( p_mut );
        }
        nextm -= Prob.nPieces;

    /* allele mutation of orientation chromosome */
        while( nextm < Prob.nPieces ) {
            pIndiv->Orient[ nextm ] = random() * NORIENT;
            nextm += next_event( p_mut );
        }
        nextm -= Prob.nPieces;

#if LOCATION == REL
    /* allele mutation of support chromosome */
        while( nextm < Prob.nPieces ) {
            pIndiv->Support[ nextm ] = random() * Prob.nPieces;
            nextm += next_event( p_mut );
        }
        nextm -= Prob.nPieces;

    /* allele mutation of side chromosome */
        while( nextm < Prob.nPieces ) {
            pIndiv->Side[ nextm ] = random() * DIM;
            nextm += next_event( p_mut );
        }
        nextm -= Prob.nPieces;

#elif LOCATION == ABS
    /* allele mutation of location chromosome */
        for( d = 0; d < DIM; d++ ) {
            while( nextm < Prob.nPieces ) {
                pIndiv->Loc[ nextm ].coord[ d ] =
                 random() * Prob.Container.edge[ d ];
                nextm += next_event( p_mut );
            }
            nextm -= Prob.nPieces;
        }
#endif

    }
}

void heuristic_pop( population *Pop )
/*
    Performs the heuristic mutation operator on the population.
*/
{
    unsigned iIndiv, iPiece, Tmp;
    long nexth = next_event( p_heu );
    genom *pIndiv;

    /* so far, only the order chromosome is mutated */
    for( iIndiv = 0; iIndiv < Pop->nIndiv; iIndiv++ ) {
        pIndiv = &Pop->Indiv[ iIndiv ];

        while( nexth < Prob.nPieces ) {
            iPiece = random() * Prob.nPieces;
    /* swap only if this advances the piece with greater revenue */
            if( ( iPiece < nexth ) ==
             ( Prob.Revenue[ pIndiv->PcNo[ iPiece ] ] <
             Prob.Revenue[ pIndiv->PcNo[ nexth ] ] ) ) {
                Tmp = pIndiv->PcNo[ iPiece ];
                pIndiv->PcNo[ iPiece ] = pIndiv->PcNo[ nexth ];
                pIndiv->PcNo[ nexth ] = Tmp;
            }
            nexth += next_event( p_heu );
        }
        nexth -= Prob.nPieces;
    }
}


void combine_pop( population *Pop )
/*
    Performs the combination mutation operator on the population.
*/
{
    unsigned iIndiv, iPiece, Tmp;
    long nexth = next_event( p_com );
    block iBlk, jBlk;
    genom *pIndiv;

    for( iIndiv = 0; iIndiv < Pop->nIndiv; iIndiv++ ) {
        pIndiv = &Pop->Indiv[ iIndiv ];
        
        while( nexth < Prob.nPieces ) {
            iPiece = random() * Prob.nPieces;
              
    /* swap only if this x-dim is equal */
            if( iPiece < nexth ) {
              rotate_piece( &Prob.Piece[ pIndiv->PcNo[ iPiece ]],
                            pIndiv->Orient[ iPiece ], &iBlk);
              rotate_piece( &Prob.Piece[ pIndiv->PcNo[ nexth ]],
                            pIndiv->Orient[ nexth ], &jBlk);
              if( iBlk.edge[0] == jBlk.edge[0] &&
                  iBlk.edge[1] == jBlk.edge[1]) {
           
#if LOCATION == ABS                 
                pIndiv->Loc[ nexth ].coord[0] =
                  pIndiv->Loc[ iPiece ].coord[0];
                pIndiv->Loc[ nexth ].coord[1] =
                  pIndiv->Loc[ iPiece ].coord[1];
                pIndiv->Loc[ nexth ].coord[2] =
                  pIndiv->Loc[ iPiece ].coord[2]
                  + iBlk.edge[2];
#elif LOCATION == REL
                pIndiv->Support[ nexth ] = pIndiv->PcNo[ iPiece ];
                pIndiv->Side [ nexth ] = 2;
#endif                  

              } else {
                if( iBlk.edge[1] == jBlk.edge[1] &&
                    iBlk.edge[2] == jBlk.edge[2]) {
                              
#if LOCATION == ABS                      
                  pIndiv->Loc[ nexth ].coord[1] =
                    pIndiv->Loc[ iPiece ].coord[1];
                  pIndiv->Loc[ nexth ].coord[2] =
                    pIndiv->Loc[ iPiece ].coord[2];
                  pIndiv->Loc[ nexth ].coord[0] =
                    pIndiv->Loc[ iPiece ].coord[0]
                    + iBlk.edge[0];
#elif LOCATION == REL
                  pIndiv->Support[ nexth ] = pIndiv->PcNo[ iPiece ];
                  pIndiv->Side [ nexth ] = 1;
#endif
                } else {
                  if( iBlk.edge[2] == jBlk.edge[2] &&
                      iBlk.edge[0] == jBlk.edge[0]) {
                                 
#if LOCATION == ABS                        
                    pIndiv->Loc[ nexth ].coord[0] =
                      pIndiv->Loc[ iPiece ].coord[0];
                    pIndiv->Loc[ nexth ].coord[2] =
                      pIndiv->Loc[ iPiece ].coord[2];
                    pIndiv->Loc[ nexth ].coord[1] =
                      pIndiv->Loc[ iPiece ].coord[1]
                      + iBlk.edge[1];
#elif LOCATION == REL
                    pIndiv->Support[ nexth ] = pIndiv->PcNo[ iPiece ];
                    pIndiv->Side [ nexth ] = 0;
#endif
                  }
                }
              }
            }
            nexth += next_event( p_com );
        }
        nexth -= Prob.nPieces;
    }
}





void print_indiv( genom *pIndiv )
/*
    Prints the phenotype of a given individual (packing structure).
*/
{
    static packing Pck;
    unsigned Rev;

    create_packing( &Pck, Prob.nPieces );
    Rev = construct( &Pck, pIndiv );
    draw_packing( &Pck );
    kill_packing( &Pck );
}

unsigned construct( packing *Pck, genom *pIndiv )
/*
    Constructs a packing from the given genotype.
    Returns the total revenue from this packing structure.
*/
{
    unsigned iPiece, PcNo;
    unsigned Revenue = 0;
    static block Piece;
    static vector Where;
    static block Cont;

#if LOCATION == REL
    static vector Loc;
    unsigned iPacked, *OrderPacked = NEW( unsigned, Prob.nPieces );

    CLR( OrderPacked, unsigned, Prob.nPieces );
#endif

    for( iPiece = 0; iPiece < Prob.nPieces; iPiece++ ) {
        PcNo = pIndiv->PcNo[ iPiece ];
#if LOCATION == ABS
        if( fit_to_packing( Pck, &Prob.Piece[ PcNo ], &pIndiv->Loc[ PcNo ],
         pIndiv->Orient[ PcNo ], &Piece, &Where, &Cont )
         && fits( &Cont, &Prob.Container ) ) {
            add_to_packing( Pck, &Piece, &Where, PcNo );
            Revenue += Prob.Revenue[ PcNo ];
        }
    }
#elif LOCATION == REL
        if( Pck->nPieces == 0 )
            CLR( &Loc, vector, 1 );
        else {
            iPacked = OrderPacked[ pIndiv->Support[ PcNo ] ];
            if( iPacked == 0 )
                iPacked = Pck->nPieces;
            iPacked--;
            memcpy( &Loc, &Pck->Location[ iPacked ], sizeof( vector ) );
            Loc.coord[ pIndiv->Side[ PcNo ] ] +=
             Pck->Piece[ iPacked ].edge[ pIndiv->Side[ PcNo ] ];
        }
        if( fit_to_packing( Pck, &Prob.Piece[ PcNo ], &Loc,
         pIndiv->Orient[ PcNo ], &Piece, &Where, &Cont )
         && fits( &Cont, &Prob.Container ) ) {
            add_to_packing( Pck, &Piece, &Where, PcNo );
            Revenue += Prob.Revenue[ PcNo ];
            OrderPacked[ PcNo ] = Pck->nPieces;
        }
    }

    free( OrderPacked );
#endif
    return Revenue;
}

double distance( genom *pIndiv1, genom *pIndiv2 )
/*
    Calculates a genotypic distance of two individuals.
*/
{
    unsigned nMatches = 0;
    unsigned iPiece, d;

#if LOCATION == ABS
    for( iPiece = 0; iPiece < Prob.nPieces; iPiece++ ) {
        if( pIndiv1->PcNo[ iPiece ] == pIndiv2->PcNo[ iPiece ] )
            nMatches++;
        if( pIndiv1->Orient[ iPiece ] == pIndiv2->Orient[ iPiece ] )
            nMatches++;
        for( d = 0; d < DIM; d++ )
            if( pIndiv1->Loc[ iPiece ].coord[ d ]
             == pIndiv2->Loc[ iPiece ].coord[ d ] )
                nMatches++;
    }
    return (double)nMatches / ( ( 2 + DIM ) * Prob.nPieces );

#elif LOCATION == REL
    for( iPiece = 0; iPiece < Prob.nPieces; iPiece++ ) {
        if( pIndiv1->PcNo[ iPiece ] == pIndiv2->PcNo[ iPiece ] )
            nMatches++;
        if( pIndiv1->Orient[ iPiece ] == pIndiv2->Orient[ iPiece ] )
            nMatches++;
        if( pIndiv1->Support[ iPiece ] == pIndiv2->Support[ iPiece ] )
            nMatches++;
        if( pIndiv1->Side[ iPiece ] == pIndiv2->Side[ iPiece ] )
            nMatches++;
    }
    return (double)nMatches / ( 4 * Prob.nPieces );

#endif
}


/*  main program  */

main()
{
    population Pop;
    unsigned Gen = 0;
#if ANNEAL == YES
    double p_base = p_mut;
#endif

#if GRAPHICS == YES
    fg_init_vga12();
#endif
    read_problem( &Prob, "prob" );
    create_pop( &Pop, NOINDIV );
    while( !kbhit() ) {
        eval_pop( &Pop );
        if( Pop.ObjFunc[ Pop.Best ] > BestSoFar ) {
            BestSoFar = Pop.ObjFunc[ Pop.Best ];
            print_indiv( &Pop.Indiv[ Pop.Best ] );
        }
        print_pop( &Pop, Gen++ );
        select_pop( &Pop );
        xover_pop( &Pop );
        mutate_pop( &Pop );
        heuristic_pop( &Pop );
        combine_pop( &Pop );
#if ANNEAL
        p_heu *= 0.99;
        if( Pop.ObjFunc[ Pop.Best ] / Average < 1.01 )
            p_mut = p_base *= 0.95;
        else
            p_mut *= 0.99;
#endif
    }
    getch();
#if GRAPHICS == YES
    fg_term();
#endif
}
