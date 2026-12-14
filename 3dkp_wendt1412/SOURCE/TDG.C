/*
    TDG.C
    Test data generator for bin packing problems

    LP 1991
*/

#include <stdlib.h>
#include <stdio.h>

#include <random.h>

#include "bp.c"

main( int argc, char **argv )
{
    unsigned N, n, n_, d, d_;
    long int Rev, RevCum;
    block *box;
    unsigned *EdgeSum, EdgeSumCum, BrkPt;

    if( argc != DIM+2 ) {
        printf( "usage:\ttdg (n) (l1) ... (l%u)\n" \
         "where:\t(n) = number of pieces\n" \
         "\t(l1) ... (l%u) = edges of container", DIM, DIM );
        exit( 1 );
    }

    N = atoi( argv[ 1 ] );
    EdgeSum = NEW( unsigned, N );
    EdgeSum[ 0 ] = 0;
    box = NEW( block, N );
    for( d = 0; d < DIM; d++ ) {
        box[ 0 ].edge[ d ] = atoi( argv[ d+2 ] );
        EdgeSum[ 0 ] += box[ 0 ].edge[ d ] - 1;
    }
    EdgeSumCum = EdgeSum[ 0 ];

    printf( "[Problem]\nC =" );
    for( d = 0; d < DIM; d++ )
        printf( "%c%u", d ? ',' : ' ', box[ 0 ].edge[ d ] );
    printf( "\nN = %u\n[Pieces]\n", N );

    for( n_ = 1; n_ < N; n_++ ) {
        BrkPt = random() * EdgeSumCum + 1;
        for( n = 0; BrkPt > EdgeSum[ n ]; n++ )
            BrkPt -= EdgeSum[ n ];
        for( d = 0; BrkPt > box[ n ].edge[ d ] - 1; d++ )
            BrkPt -= box[ n ].edge[ d ] - 1;
        EdgeSum[ n_ ] = 0;
        for( d_ = 0; d_ < DIM; d_++ ) {
            if( d_ == d ) {
                box[ n_ ].edge[ d_ ] = box[ n ].edge[ d_ ] - BrkPt;
                box[ n ].edge[ d_ ] = BrkPt;
                EdgeSum[ n ] -= box[ n_ ].edge[ d_ ];
                EdgeSumCum -= box[ n_ ].edge[ d_ ];
                EdgeSum[ n_ ] += box[ n_ ].edge[ d_ ] - 1;
            }
            else {
                box[ n_ ].edge[ d_ ] = box[ n ].edge[ d_ ];
                EdgeSum[ n_ ] += box[ n_ ].edge[ d_ ] - 1;
            }
        }
        EdgeSumCum += EdgeSum[ n_ ];
    }

    for( n = 0; n < N; n++ ) {
        printf( "%u =", n+1 );
        for( d = 0; d < DIM; d++ )
            printf( "%c%u", d ? ',' : ' ', box[ n ].edge[ d ] );
        printf( "\n" );
    }
    printf( "[Revenues]\n" );
    RevCum = 0;
    for( n = 0; n < N; n++ ) {
        Rev = norm_random( 1.0, 0.1 ) * volume( &box[ n ] );
        if( Rev < 1 )
            Rev = 1;
        RevCum += Rev;
        printf( "%u = %ld\n", n+1, Rev );
    }
    printf( "; total revenue = %ld\n", RevCum );
}
