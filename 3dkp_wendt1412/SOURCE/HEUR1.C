/*
    HEUR1.C
    A Simple Heuristic for Bin Packing
    Packs the pieces in decreasing order of revenue density

    LP 1991
*/


#include "bp.c"


/*  global data  */

problem Prob;


/*  comparison function for quicksorting of pieces  */
int comp( void *P1, void *P2 )
/*
    Returns > 0, = 0, < 0 according to whether Piece P1 should be
    packed before, at the same time as, or after Piece P2.
    Here, the criterion is revenue density.
*/
{
    double RevDens1, RevDens2;

    RevDens1 = ( (double)Prob.Revenue[ *(int *)P1 ]
     / volume( &Prob.Piece[ *(int *)P1 ] ) );
    RevDens2 = ( (double)Prob.Revenue[ *(int *)P2 ]
     / volume( &Prob.Piece[ *(int *)P2 ] ) );
    if( RevDens1 > RevDens2 )
        return -1;
    else if( RevDens1 < RevDens2 )
        return 1;

    return 0;
}


/*  main program  */

main()
{
    unsigned iPiece, jPiece;
    unsigned *PcNo;
    unsigned Or, OptOr;
    unsigned Support;
    unsigned Side;
    unsigned Vol, MinVol;
    vector Loc, Where, OptLoc;
    block Piece, OptPiece;
    block Cont;
    packing Pck;
    unsigned Revenue = 0;

    /* read problem data */
    read_problem( &Prob, "prob" );

    /* sort pieces according to heuristic */
    PcNo = NEW( unsigned, Prob.nPieces );
    for( iPiece = 0; iPiece < Prob.nPieces; iPiece++ )
        PcNo[ iPiece ] = iPiece;
    qsort( PcNo, Prob.nPieces, sizeof( unsigned ), comp );

    /* pack pieces in given order */
    create_packing( &Pck, Prob.nPieces );
    for( iPiece = 0; iPiece < Prob.nPieces; iPiece++ ) {
    /* determine optimal orientation and location such as to minimize the
        volume of the smallest container surrounding the packing structure */
        MinVol = 0xffff;
        for( Or = 0; Or < 6; Or++ )
            if( Pck.nPieces )
                for( Support = 0; Support < Pck.nPieces; Support++ )
                    for( Side = 0; Side < DIM; Side++ ) {
                        memcpy( &Loc, &Pck.Location[ Support ],
                         sizeof( block ) );
                        Loc.coord[ Side ] +=
                         Pck.Piece[ Support ].edge[ Side ];
                        if( fit_to_packing( &Pck,
                         &Prob.Piece[ PcNo[ iPiece ] ], &Loc, Or,
                         &Piece, &Where, &Cont ) ) {
                            Vol = volume( &Cont );
                            if( fits( &Cont, &Prob.Container ) &&
                             Vol < MinVol ) {
                                memcpy( &OptLoc, &Where, sizeof( vector ) );
                                memcpy( &OptPiece, &Piece, sizeof( block ) );
                                OptOr = Or;
                                MinVol = Vol;
                            }
                        }
                    }
            else {
                CLR( &Loc, block, 1 );
                if( fit_to_packing( &Pck,
                 &Prob.Piece[ PcNo[ iPiece ] ], &Loc, Or,
                 &Piece, &Where, &Cont ) ) {
                    Vol = volume( &Cont );
                    if( fits( &Cont, &Prob.Container ) &&
                     Vol < MinVol ) {
                        memcpy( &OptLoc, &Where, sizeof( vector ) );
                        memcpy( &OptPiece, &Piece, sizeof( block ) );
                        OptOr = Or;
                        MinVol = Vol;
                    }
                }
            }

    /* pack selected piece at optimal location  */
        printf( "%4u. %4u ", iPiece+1, PcNo[ iPiece ]+1 );
        if( MinVol < 0xffff ) {
            add_to_packing( &Pck, &OptPiece, &OptLoc, PcNo[ iPiece ] );
            Revenue += Prob.Revenue[ PcNo[ iPiece ] ];
            printf( " packed; cum. revenue: %5u.\n", Revenue );
        }
        else
            printf( " not packed.\n" );
    }
    printf( "Press any key to display packing structure...\n" );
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