/*
    HEUR4.C
    A Heuristic for 3D Bin Packing

    Cf. GEHRING/MENSCHNER/MEYER: A computer-based heuristic for packing
    pooled shipment containers, in: EJOR 44 (1990), p. 277-288.

    Modification: Pieces are sorted and chosen by revenue, not by volume.

    LP 1991
*/


#include "bp.c"


#if DIM != 3
#error This heuristic is suitable only for 3D bin packing.
#endif

/*  global data  */

problem Prob;


/*  function prototypes  */

int comp( void *, void * );
unsigned pack_layer( packing *, unsigned *, unsigned * );
unsigned pack_spare_space( packing *, unsigned *, unsigned *,
 block *, vector * );


/*  function definitions  */

int comp( void *P1, void *P2 )
/*
    Comparison function for quicksorting of pieces.
    Returns > 0, = 0, < 0 according to whether Piece P1 should be
    listed (not necessarily packed) before, in the same place as, or
    after Piece P2.
    Here, the criterion is revenue.
*/
{
    unsigned Rev1, Rev2;

    Rev1 = Prob.Revenue[ *(int *)P1 ];
    Rev2 = Prob.Revenue[ *(int *)P2 ];
    if( Rev1 > Rev2 )
        return -1;
    else if( Rev1 < Rev2 )
        return 1;

    return 0;
}

unsigned pack_layer( packing *Pck, unsigned *PcNo, unsigned *Packed )
/*
    Creates a new layer, using the most valuable possible unpacked piece as
    layer defining block.
    Fills the spare spaces with other unpacked pieces with maximum possible
    revenue.
    Returns the revenue resulting from the pieces in the new layer.
*/
{
    unsigned iPiece, jPiece, d, d_, Tmp;
    unsigned MinDim = 0xffff;       /* smallest edge of any piece */
    unsigned RD;                    /* remaining depth for next layer */
    vector Loc;                     /* spare space or packing location */
    block LDB;                      /* layer defining block */
    block Spare;                    /* spare space */
    unsigned Revenue;

    /* choose the most valuable possible layer determining block */
    RD = Prob.Container.edge[ 1 ] - Pck->Container.edge[ 1 ];
    CLR( &Loc, vector, 1 );
    Loc.coord[ 1 ] = Pck->Container.edge[ 1 ];
    for( iPiece = 0; iPiece < Prob.nPieces; iPiece++ ) {
        if( Packed[ iPiece ] )
            continue;
        memcpy( &LDB, &Prob.Piece[ PcNo [ iPiece ] ], sizeof( block ) );
    /* sort dimensions of candidate LDB, cf. p. 282;
        however, undo this sorting if the LDB would not fit otherwise */
        for( d = DIM-1; d > 0; d-- )
            for( d_ = 0; d_ < d; d_++ )
                if( ( LDB.edge[ d_ ] > LDB.edge[ d ] ||
                 LDB.edge[ d ] + Loc.coord[ d ] > Prob.Container.edge[ d ] )
                 && LDB.edge[ d_ ] + Loc.coord[ d ] <=
                 Prob.Container.edge[ d ] ) {
                    Tmp = LDB.edge[ d_ ];
                    LDB.edge[ d_ ] = LDB.edge[ d ];
                    LDB.edge[ d ] = Tmp;
                }
    /* check if this piece fits at all */
        for( d = 0; d < DIM; d++ )
            if( LDB.edge[ d ] + Loc.coord[ d ] > Prob.Container.edge[ d ] )
                break;
    /* if it fits, it is the new LDB, since no larger pieces remain */
        if( d == DIM )
            break;
    }
    /* check if a new LDB has been found; return if not */
    if( iPiece == Prob.nPieces )
        return 0;

    /* calculate MinDim, the smallest edge of any remaining piece */
    for( jPiece = 0; jPiece < Prob.nPieces; jPiece++ )
        if( !Packed[ jPiece ] && jPiece != iPiece )
            for( d = 0; d < DIM; d++ )
                if( Prob.Piece[ PcNo[ jPiece ] ].edge[ d ] < MinDim )
                    MinDim = Prob.Piece[ PcNo[ jPiece ] ].edge[ d ];

    /* if MinDim cannot be accomodated in the residual depth of the container
        after packing the current layer, then do not pack the LDB, but
        treat the whole residual depth as a spare space to be packed with
        best fitting pairs; cf. p. 282 */
    if( MinDim + LDB.edge[ 1 ] > RD ) {
        memcpy( &Spare, &Prob.Container, sizeof( block ) );
        Spare.edge[ 1 ] = RD;
        return pack_spare_space( Pck, PcNo, Packed, &Spare, &Loc );
    }

    /* otherwise, pack the LDB and fill the resulting spare spaces */
    Packed[ iPiece ]++;
    add_to_packing( Pck, &LDB, &Loc, PcNo[ iPiece ] );
    Revenue = Prob.Revenue[ PcNo[ iPiece ] ];
    printf( "%4u. %4u packed as LDB.\n", Pck->nPieces, PcNo[ iPiece ]+1 );
                                    /* space beside LDB */
    Spare.edge[ 0 ] = Prob.Container.edge[ 0 ] - LDB.edge[ 0 ];
    Spare.edge[ 1 ] = LDB.edge[ 1 ];
    Spare.edge[ 2 ] = LDB.edge[ 2 ];
    Loc.coord[ 0 ] += LDB.edge[ 0 ];
    Revenue += pack_spare_space( Pck, PcNo, Packed, &Spare, &Loc );
    Loc.coord[ 0 ] -= LDB.edge[ 0 ];
                                    /* space above LDB */
    Spare.edge[ 0 ] = Prob.Container.edge[ 0 ];
    Spare.edge[ 1 ] = LDB.edge[ 1 ];
    Spare.edge[ 2 ] = Prob.Container.edge[ 2 ] - LDB.edge[ 2 ];
    Loc.coord[ 2 ] += LDB.edge[ 2 ];
    Revenue += pack_spare_space( Pck, PcNo, Packed, &Spare, &Loc );

    return Revenue;
}

unsigned pack_spare_space( packing *Pck, unsigned *PcNo, unsigned *Packed,
    block *Spare, vector *Loc )
/*
    Fills a spare space with a pair of pieces of maximum revenue, or with a
    single piece if no two will fit. New spare spaces created hereby are
    recursively filled.
    Returns the revenue of all pieces packed into the spare space.
*/
{
    unsigned iPiece, jPiece;
    unsigned Side, d, d_, Or1, Or2, fits_in, Tmp;
    unsigned Revenue;
    block Piece1, Piece2, NewSpare;
    unsigned Rev, MaxRev = 0, jVol, VolSpare;
    unsigned Height, Width, MaxHt, MinWd;
    unsigned Or1Opt, Or2Opt, dOpt, iOpt, jOpt;

    /* skip degenerate spare spaces */
    if( ( VolSpare = volume( Spare ) ) == 0 )
        return 0;

    /* try to find a pair of pieces that will fit in the spare space */
    for( jPiece = 1; jPiece < Prob.nPieces; jPiece++ ) {
        if( Packed[ jPiece ] )
            continue;
    /* trying to fit this piece makes no sense if it is too voluminous */
        if( ( jVol = volume( &Prob.Piece[ PcNo[ jPiece ] ] ) ) > VolSpare )
            continue;
        for( iPiece = 0; iPiece < jPiece; iPiece++ ) {
            if( Packed[ iPiece ] )
                continue;
    /* check if this pair is more valuable than a previously found one */
            Rev = Prob.Revenue[ PcNo[ iPiece ] ] +
             Prob.Revenue[ PcNo[ jPiece ] ];
            if( Rev < MaxRev )
                continue;
    /* check if these two pieces have at least a chance to fit, judging
        by their volumes; otherwise don't bother to perform any more time-
        consuming calculations */
            if( VolSpare < volume( &Prob.Piece[ PcNo[ iPiece ] ] ) + jVol )
                continue;
    /* check depth, then height, then width arrangements; cf. pp. 284-285 */
            for( Side = 0; Side < DIM; Side++ ) {
                d = ( Side+1 == DIM ) ? 0 : Side+1;
                for( Or1 = 0; Or1 < NORIENT; Or1++ ) {
                    rotate_piece( &Prob.Piece[ PcNo[ iPiece ] ],
                     Or1, &Piece1 );
                    for( Or2 = 0; Or2 < NORIENT; Or2++ ) {
                        rotate_piece( &Prob.Piece[ PcNo[ jPiece ] ],
                         Or2, &Piece2 );
                        fits_in = 1;
                        for( d_ = 0; d_ < DIM; d_++ )
                            if( ( d_ == d &&
                             Piece1.edge[ d_ ] + Piece2.edge[ d_ ] >
                             Spare->edge[ d_ ] ) ||
                             Piece1.edge[ d_ ] > Spare->edge[ d_ ] ||
                             Piece2.edge[ d_ ] > Spare->edge[ d_ ] ) {
                                fits_in--;
                                break;
                            }
                                    /* Arrangements are ranked by height,
                                        which should be big, then by depth,
                                        which should be small; cf. p. 285 */
                        if( fits_in ) {
                            if( Rev > MaxRev ) {
                                MaxRev = Rev;
                                MaxHt = 0;
                                MinWd = 0xffff;
                            }
                            Height = ( d == 2 ) ?
                             Piece1.edge[ 2 ] + Piece2.edge[ 2 ] :
                             ( Piece1.edge[ 2 ] > Piece2.edge[ 2 ] ?
                             Piece1.edge[ 2 ] : Piece2.edge[ 2 ] );
                            Width = ( d == 0 ) ?
                             Piece1.edge[ 0 ] + Piece2.edge[ 0 ] :
                             ( Piece1.edge[ 0 ] > Piece2.edge[ 0 ] ?
                             Piece1.edge[ 0 ] : Piece2.edge[ 0 ] );
                            if( Height > MaxHt ||
                             ( Height == MaxHt && Width < MinWd ) ) {
                                Or1Opt = Or1;
                                Or2Opt = Or2;
                                dOpt = d;
                                iOpt = iPiece;
                                jOpt = jPiece;
                                MaxHt = Height;
                                MinWd = Width;
                            }
                        }
                    }
                }
            }
        }
    }

    /* if no pair of pieces fits in the spare space, try a single piece */
    if( MaxRev == 0 ) {
        for( iPiece = 0; iPiece < Prob.nPieces; iPiece++ ) {
            if( Packed[ iPiece ] )
                continue;
            memcpy( &Piece1, &Prob.Piece[ PcNo[ iPiece ] ], sizeof( block ) );
    /* sort dimensions of candidate piece */
            for( d = DIM-1; d > 0; d-- )
                for( d_ = 0; d_ < d; d_++ )
                    if( ( Piece1.edge[ d_ ] > Piece1.edge[ d ] ||
                     Piece1.edge[ d ] > Spare->edge[ d ] ) &&
                     Piece1.edge[ d_ ] <= Spare->edge[ d ] ) {
                        Tmp = Piece1.edge[ d_ ];
                        Piece1.edge[ d_ ] = Piece1.edge[ d ];
                        Piece1.edge[ d ] = Tmp;
                    }
    /* check if this piece fits at all */
            for( d = 0; d < DIM; d++ )
                if( Piece1.edge[ d ] > Spare->edge[ d ] )
                    break;
    /* if it fits, accept it */
            if( d == DIM )
                break;
        }
    /* if no single piece fits either, leave this spare space empty */
        if( iPiece == Prob.nPieces )
            return 0;
    /* otherwise, pack the single piece and any new spare spaces */
        Packed[ iPiece ]++;
        add_to_packing( Pck, &Piece1, Loc, PcNo[ iPiece ] );
        Revenue = Prob.Revenue[ PcNo[ iPiece ] ];
        printf( "%4u. %4u packed alone.\n", Pck->nPieces, PcNo[ iPiece ]+1 );
        memcpy( &NewSpare, &Piece1, sizeof( block ) );
        for( d = 0; d < DIM; d++ ) {
            NewSpare.edge[ d ] = Spare->edge[ d ] - Piece1.edge[ d ];
            Loc->coord[ d ] += Piece1.edge[ d ];
            Revenue += pack_spare_space( Pck, PcNo, Packed, &NewSpare, Loc );
            Loc->coord[ d ] -= Piece1.edge[ d ];
            NewSpare.edge[ d ] += Piece1.edge[ d ];
        }
        return Revenue;
    }

    /* if, however, a suitable pair exists, then pack it */
                                    /* The paper gives no sufficiently
                                        precise info on how to perform this
                                        step in the case of fig. 8.c.2.,
                                        p. 285. In that case, B2 is not
                                        contained in a single spare space
                                        created by B1. */
    /* get order of pieces right, satisfying first conditions in fig. 8 */
    rotate_piece( &Prob.Piece[ PcNo[ iOpt ] ], Or1Opt, &Piece1 );
    rotate_piece( &Prob.Piece[ PcNo[ jOpt ] ], Or2Opt, &Piece2 );
    if( ( dOpt == 2 && Piece1.edge[ 0 ] < Piece2.edge[ 0 ] ) ||
     ( dOpt < 2 && Piece1.edge[ 2 ] < Piece2.edge[ 2 ] ) ) {
        memcpy( &NewSpare, &Piece1, sizeof( vector ) );
        memcpy( &Piece1, &Piece2, sizeof( vector ) );
        memcpy( &Piece2, &NewSpare, sizeof( vector ) );
    }
    /* pack the pair of pieces */
    Packed[ iOpt ]++;
    Packed[ jOpt ]++;
    add_to_packing( Pck, &Piece1, Loc, PcNo[ iOpt ] );
    Loc->coord[ dOpt ] += Piece1.edge[ dOpt ];
    add_to_packing( Pck, &Piece2, Loc, PcNo[ jOpt ] );
    Loc->coord[ dOpt ] -= Piece1.edge[ dOpt ];
    Revenue = Prob.Revenue[ PcNo[ iOpt ] ] + Prob.Revenue[ PcNo[ jOpt ] ];
    printf( "%4u. %4u and\n%4u. %4u packed as a pair.\n",
     Pck->nPieces-1, PcNo[ iOpt ]+1, Pck->nPieces, PcNo[ jOpt ]+1 );
    /* at last, fill spare spaces */
    if( dOpt == 0 && Piece1.edge[ 1 ] < Piece2.edge[ 1 ] ) {
    /* special treatment for width arrangements with Depth2 > Depth1 */
        Loc->coord[ 0 ] += Piece1.edge[ dOpt ];
        memcpy( &NewSpare, &Piece2, sizeof( block ) );
        for( d = 0; d < DIM; d++ ) {
            if( d == 0 )
                NewSpare.edge[ d ] = Spare->edge[ d ] - Piece1.edge[ d ];
            else
                NewSpare.edge[ d ] = Spare->edge[ d ];
            NewSpare.edge[ d ] -= Piece2.edge[ d ];
            Loc->coord[ d ] += Piece2.edge[ d ];
            Revenue += pack_spare_space( Pck, PcNo, Packed, &NewSpare, Loc );
            Loc->coord[ d ] -= Piece2.edge[ d ];
            NewSpare.edge[ d ] += Piece2.edge[ d ];
        }
        Loc->coord[ 0 ] -= Piece1.edge[ dOpt ];
        NewSpare.edge[ 0 ] = Piece1.edge[ 0 ];
        NewSpare.edge[ 1 ] = Spare->edge[ 1 ] - Piece1.edge[ 1 ];
        NewSpare.edge[ 2 ] = Piece1.edge[ 2 ];
        Loc->coord[ 1 ] += Piece1.edge[ 1 ];
        Revenue += pack_spare_space( Pck, PcNo, Packed, &NewSpare, Loc );
        Loc->coord[ 1 ] -= Piece1.edge[ 1 ];
        NewSpare.edge[ 0 ] = Spare->edge[ 0 ];
        NewSpare.edge[ 1 ] = Spare->edge[ 1 ];
        NewSpare.edge[ 2 ] = Spare->edge[ 2 ] - Piece1.edge[ 2 ];
        Loc->coord[ 2 ] += Piece1.edge[ 2 ];
        Revenue += pack_spare_space( Pck, PcNo, Packed, &NewSpare, Loc );
        Loc->coord[ 2 ] -= Piece1.edge[ 2 ];
    }
    else {
    /* regular processing of other types of arrangement */
        Loc->coord[ dOpt ] += Piece1.edge[ dOpt ];
        memcpy( &NewSpare, &Piece2, sizeof( block ) );
        for( d = 0; d < DIM; d++ ) {
            if( d == dOpt )
                NewSpare.edge[ d ] = Spare->edge[ d ] - Piece1.edge[ d ];
            else if( d > dOpt )
                NewSpare.edge[ d ] = Piece1.edge[ d ];
            else
                NewSpare.edge[ d ] = Spare->edge[ d ];
            NewSpare.edge[ d ] -= Piece2.edge[ d ];
            Loc->coord[ d ] += Piece2.edge[ d ];
            Revenue += pack_spare_space( Pck, PcNo, Packed, &NewSpare, Loc );
            Loc->coord[ d ] -= Piece2.edge[ d ];
            NewSpare.edge[ d ] += Piece2.edge[ d ];
        }
        Loc->coord[ dOpt ] -= Piece1.edge[ dOpt ];
        memcpy( &NewSpare, &Piece1, sizeof( block ) );
        for( d = 0; d < DIM; d++ ) {
            NewSpare.edge[ d ] = Spare->edge[ d ];
            if( d == dOpt )
                continue;
            NewSpare.edge[ d ] -= Piece1.edge[ d ];
            Loc->coord[ d ] += Piece1.edge[ d ];
            Revenue += pack_spare_space( Pck, PcNo, Packed, &NewSpare, Loc );
            Loc->coord[ d ] -= Piece1.edge[ d ];
            NewSpare.edge[ d ] += Piece1.edge[ d ];
        }
    }
    return Revenue;
}


/*  main program  */

main()
{
    unsigned iPiece, *PcNo, *Packed;
    packing Pck;
    unsigned LayerRev, Revenue = 0;

    /* read problem data */
    read_problem( &Prob, "prob" );

    /* sort pieces by revenue */
    PcNo = NEW( unsigned, Prob.nPieces );
    for( iPiece = 0; iPiece < Prob.nPieces; iPiece++ )
        PcNo[ iPiece ] = iPiece;
    qsort( PcNo, Prob.nPieces, sizeof( unsigned ), comp );

    /* label all pieces as not yet packed */
    Packed = NEW( unsigned, Prob.nPieces );
    CLR( Packed, unsigned, Prob.nPieces );

    /* pack layer after layer until no more piece will fit */
                                    /* Layers are created depthwise, i. e.
                                        from rear to front. No alternative
                                        orientations of the container are
                                        considered.
                                        This restriction could be abandoned
                                        in order to generate several diff-
                                        erent packing structures. */
                                    /* "width" is the 0-coordinate,
                                        "depth" is the 1-coordinate,
                                        and "height" is the 2-coordinate */
    create_packing( &Pck, Prob.nPieces );
    while( ( LayerRev = pack_layer( &Pck, PcNo, Packed ) ) > 0 ) {
        Revenue += LayerRev;
    }
    printf( "Total Revenue: %5u.\nPress any key to display structure...\n",
     Revenue );
    while( !kbhit() )
        ;
    getch();
#if GRAPHICS == YES
    fg_init_vga12();
#endif
    draw_packing( &Pck );
    kill_packing( &Pck );
#if GRAPHICS == YES
    while( !kbhit() )
        ;
    getch();
    fg_term();
#endif
}
