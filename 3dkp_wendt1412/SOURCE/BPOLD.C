/*
    BP.C
    Bin Packing Algorithms

    LP 1991
*/

#include <ctype.h>
#include <math.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <random.h>                 /* non-standard C header file for
                                        user defined library functions */


/*  global data  */

#include "bp.h"

#if GRAPHICS == YES
#include <fg.h>
#endif

static char Buf[ 128 ];             /* buffer for file input */
static int Pos;                     /* position in input buffer */
static int LN;                      /* line number in input file */

#if GRAPHICS == YES
static double Th = 35, Ph = 70, D = 200, VD = 1000;
static fg_box_t ViewPort = { 0, 0, 639, 459 };
                                    /* data for graphics display,
                                        suitable for 640 x 480 SVGA mode */
#endif


/*  function definitions  */

int create_packing( packing *NewPacking, unsigned maxPcs )
/*
    Creates a new packing structure, allocating and initializing memory.
    Returns 0 if allocation fails.
*/
{
    NewPacking->maxPieces = maxPcs;
    NewPacking->nPieces = 0;
    CLR( &NewPacking->Container, block, 1 );
    if( ( NewPacking->Piece = NEW( block, maxPcs ) ) == NULL )
        return 0;
    if( ( NewPacking->Location = NEW( vector, maxPcs ) ) == NULL )
        return 0;
    if( ( NewPacking->PcNo = NEW( unsigned, maxPcs ) ) == NULL )
        return 0;
    return 1;
}

void clear_packing( packing *OldPacking )
/*
    Clears a previously created and used packing structure.
*/
{
    OldPacking->nPieces = 0;
    CLR( &OldPacking->Container, block, 1 );
}

void kill_packing( packing *OldPacking )
/*
    Deallocates a previously created packing structure.
*/
{
    free( OldPacking->Piece );
    free( OldPacking->Location );
    free( OldPacking->PcNo );
}

void draw_packing( packing *Packing )
/*
    Displays a packing structure as a 3D-graph or as a textual list.
*/
{

#if GRAPHICS == YES
    unsigned *Sorted, n, m, walkthrus, Tmp, d;
    int m_hides_n;

    /* clear the display screen */
    fg_fillbox( 0, FG_MODE_SET, ~0, ViewPort );

    /* sort pieces in order to avoid hidden lines as far as possible */
                                    /* it is not always possible to
                                        completely avoid hidden lines with
                                        this simple sorting algorithm, since
                                        surfaces can overlap each other
                                        cyclically, so that a more complex
                                        approach (e.g. z-buffer checks)
                                        would be required to handle
                                        those cases */
    Sorted = NEW( unsigned, Packing->nPieces );
    for( n = 0; n < Packing->nPieces; n++ )
        Sorted[ n ] = n;
    m = 0;
    walkthrus = 0;
    while( m+1 < Packing->nPieces ) {
        for( n = m+1; n < Packing->nPieces; n++ ) {
            m_hides_n = 1;
    /* piece m could hide piece n if m's RFT corner is RFT of n's LRB corner */
            for( d = 0; d < DIM; d++ )
                if( Packing->Location[ Sorted[ n ] ].coord[ d ] >=
                 Packing->Location[ Sorted[ m ] ].coord[ d ] +
                 Packing->Piece[ Sorted[ m ] ].edge[ d ] ) {
                    m_hides_n--;
                    break;
                }
    /* if the piece drawn earlier would hide the one drawn later, swap them */
            if( m_hides_n ) {
                Tmp = Sorted[ m ];
                Sorted[ m ] = Sorted[ n ];
                Sorted[ n ] = Tmp;
                break;
            }
        }
        if( !m_hides_n || walkthrus > Packing->nPieces - m ) {
            m++;
            walkthrus = 0;
        }
        else
            walkthrus++;            /* used to avoid endless sorting
                                        in case of cyclic overlaps */
    }

    /* now draw pieces */
    for( n = 0; n < Packing->nPieces; n++ )
        draw_box( &Packing->Piece[ Sorted[ n ] ],
            &Packing->Location[ Sorted[ n ] ] );
#else
    /* simply print a list of packed pieces */
    unsigned n, d;
    for( n = 0; n < Packing->nPieces; n++ ) {
        printf( "%4u. %4u = ", n+1, Packing->PcNo[ n ]+1 );
        for( d = 0; d < DIM; d++ )
            printf( "%c%3u", d ? ',' : '(', Packing->Piece[ n ].edge[ d ] );
        printf( ") at " );
        for( d = 0; d < DIM; d++ )
            printf( "%c%3u", d ? ',' : '(', Packing->Location[ n ].coord[ d ] );
        printf( ")\n" );
    }
#endif
}

int read_problem( problem *NewProblem, char *FileName )
/*
    Reads the problem data from a file.
    Returns the number of pieces to be packed, or 0 if an error occurs.
*/
{
    unsigned n, PcNo;
    FILE *ProbFile = fopen( FileName, "r" );
    if( ProbFile == NULL )
        return 0;
    LN = 0;

    parse_line( ProbFile );
    match_string( "[Problem]" );

    parse_line( ProbFile );
    match_string( "C=" );
    read_block( &NewProblem->Container );

    parse_line( ProbFile );
    match_string( "N=" );
    read_uint( &NewProblem->nPieces );

    NewProblem->Piece = NEW( block, NewProblem->nPieces );
    NewProblem->Revenue = NEW( unsigned, NewProblem->nPieces );

    parse_line( ProbFile );
    match_string( "[Pieces]" );

    for( n = 0; n < NewProblem->nPieces; n++ ) {
        parse_line( ProbFile );
        read_uint( &PcNo );
        if( --PcNo >= NewProblem->nPieces )
            error_message( "piece index out of range" );
        match_string( "=" );
        read_block( &NewProblem->Piece[ PcNo ] );
    }

    parse_line( ProbFile );
    match_string( "[Revenues]" );

    for( n = 0; n < NewProblem->nPieces; n++ ) {
        parse_line( ProbFile );
        read_uint( &PcNo );
        if( --PcNo >= NewProblem->nPieces )
            error_message( "piece index out of range" );
        match_string( "=" );
        read_uint( &NewProblem->Revenue[ PcNo ] );
    }

    fclose( ProbFile );
}

int fit_to_packing( packing *Pck, block *OrigPiece, vector *OrigLocation,
 unsigned Orientation, block *NewPiece, vector *Where, block *NewCont )
/*
    Tries to fit a new piece into a packing structure, shifting it towards
    the origin as far as possible (Left-Rear-Bottom fit). The rotated
    piece dimensions and the final (LRB) location of the piece are calculated
    if possible, as well as the size of the minimum required container.
    Returns 0 if the piece cannot be fitted at the desired location.
*/
{
    unsigned d;
    unsigned EndPoint;

    /* check if piece limit exceeded */
    if( Pck->nPieces == Pck->maxPieces )
        return 0;

    /* rotate original piece into its desired position */
    rotate_piece( OrigPiece, Orientation, NewPiece );

    /* shift piece so that it satisfies the LRB condition, if possible */
    memcpy( Where, OrigLocation, sizeof( vector ) );
    if( !shift_to_origin( Pck, NewPiece, Where ) )
        return 0;

    /* calculate the new container size */
    memcpy( NewCont, &Pck->Container, sizeof( block ) );
    for( d = 0; d < DIM; d++ )
        if( ( EndPoint = Where->coord[ d ] + NewPiece->edge[ d ] )
         > NewCont->edge[ d ] )
            NewCont->edge[ d ] = EndPoint;

    /* return successfully */
    return 1;
}

int add_to_packing( packing *Pck, block *NewPiece, vector *Where,
 unsigned PcNo )
/*
    Adds a new piece to a packing structure, assuming that it has been
    preprocessed by fit_to_packing; no further consistency checking is
    performed on input data.
    Returns 0 if allocated memory is insufficient for another piece.
*/
{
    unsigned d;
    unsigned EndPoint;

    /* check if piece limit exceeded */
    if( Pck->nPieces == Pck->maxPieces )
        return 0;

    /* store auxiliary information */
    Pck->PcNo[ Pck->nPieces ] = PcNo;

    /* store piece location and dimensions and update container size */
    for( d = 0; d < DIM; d++ )
        if( ( EndPoint =
         ( Pck->Piece[ Pck->nPieces ].edge[ d ] = NewPiece->edge[ d ] ) +
         ( Pck->Location[ Pck->nPieces ].coord[ d ] = Where->coord[ d ] ) )
         > Pck->Container.edge[ d ] )
            Pck->Container.edge[ d ] = EndPoint;
    Pck->nPieces++;

    /* return successfully */
    return 1;
}

int fits( block *Inner, block *Outer )
/*
    Checks if Inner will fit into Outer without rotation.
*/
{
    unsigned d;

    for( d = 0; d < DIM; d++ )
        if( Inner->edge[ d ] > Outer->edge[ d ] )
            return 0;
    return 1;
}

unsigned volume( block *Blk )
/*
    Calculates the volume of a piece or a container.
*/
{
    unsigned Vol = 1, d;

    for( d = 0; d < DIM; d++ )
        Vol *= Blk->edge[ d ];
    return Vol;
}

void rotate_piece( block *OldPiece, unsigned Orientation, block *NewPiece )
/*
    Creates a permutation of the DIM coordinates of OldPiece, where
    Orientation is an integer from 0 .. (NORIENT - 1); for Orientation == 0
    the coordinates remain unchanged.
*/
{
    unsigned d, d_;
    static block TmpPiece;
    memcpy( &TmpPiece, OldPiece, sizeof( block ) );
    for( d = 0; d < DIM; d++ ) {
        d_ = d + Orientation % ( DIM - d );
        NewPiece->edge[ d ] = TmpPiece.edge[ d_ ];
        if( d_ > d )
            TmpPiece.edge[ d_ ] = TmpPiece.edge[ d ];
        Orientation /= ( DIM - d );
    }
}


/*  Local auxiliary functions  */

static int shift_to_origin( packing *Pck, block *Piece, vector *Where )
/*
    Shifts a piece as far as possible towards the origin, returns TRUE
    if and only if the piece fits in its final position.
*/
{
    unsigned d, d_, pieceno;
    unsigned lower, upper, extreme;
    int touches;

    d = 0;
    while( d < DIM ) {
        lower = 0;
        upper = 0xffff;     /* max. signed integer */
        for( pieceno = 0; pieceno < Pck->nPieces; pieceno++ ) {
            touches = 1;
            for( d_ = 0; d_ < DIM && touches; d_++ ) {
                if( d == d_ )
                    continue;
                if( Pck->Location[ pieceno ].coord[ d_ ] >=
                 Where->coord[ d_ ] + Piece->edge[ d_ ] ||
                 Pck->Location[ pieceno ].coord[ d_ ] +
                 Pck->Piece[ pieceno ].edge[ d_ ] <= Where->coord[ d_ ] )
                    touches = 0;
            }
            if( touches ) {
                if( ( extreme = Pck->Location[ pieceno ].coord[ d ] +
                 Pck->Piece[ pieceno ].edge[ d ] ) <= Where->coord[ d ] ) {
                    if( extreme > lower )
                        lower = extreme;
                }
                else {
                    extreme = Pck->Location[ pieceno ].coord[ d ];
                    if( extreme < upper )
                        upper = extreme;
                }
            }
        }   /* next piece */
        if( (long)upper - lower < Piece->edge[ d ] )
            return 0;
        if( Where->coord[ d ] > lower ) {
            Where->coord[ d ] = lower;
            d = 0;
        }
        else
            d++;
    }   /* next dimension */
    return 1;
}

static int parse_line( FILE *Input )
/*
    Reads a line from the problem file, leaving out blanks and comments
    (preceded by a semicolon) and returns 0 when the end of the file is
    reached.
*/
{
    char C;
    int comment;

    Pos = 0;
    while( Pos == 0 ) {
        if( feof( Input ) )
            return 0;
        comment = 0;
        do {
            C = fgetc( Input );
            if( !comment ) {
                if( C == ';' )
                    comment++;      /* skip rest of line after ';' */
                else if( isspace( C ) )
                    continue;
                else
                    Buf[ Pos++ ] = C;
            }
        }
        while( C != '\n' && !feof( Input ) );
        LN++;
        Buf[ Pos ] = '\0';
    }
    Pos = 0;
    return 1;
}

static void match_string( char *Str )
/*
    Skips the given string in the input line, generating an error
    message if it is not found at the current position.
*/
{
    int StrPos = 0;
    while( Str[ StrPos ] )
        if( Buf[ Pos++ ] != Str[ StrPos++ ] )
            error_message( "incorrect syntax" );
}

static void read_uint( unsigned *UI )
/*
    Reads an unsigned integer from the input line, generating an error
    message if none is found.
*/
{
    int End = Pos;

    while( isdigit( Buf[ End ] ) )
        End++;
    if( End == Pos )
        error_message( "incorrect integer format" );
    *UI = atoi( Buf + Pos );
    Pos = End;
}

static void read_block( block *Bl )
/*
    Reads DIM unsigned integers, separated by commas, into the block
    structure, generating an error message if they are not found.
*/
{
    unsigned d;
    for( d = 0; d < DIM; d++ ) {
        if( d )
            match_string( "," );
        read_uint( &Bl->edge[ d ] );
    }
}

static void error_message( char *Msg )
/*
    Prints the error message and the corresponding line number. Exits to DOS.
*/
{
    fprintf( stderr, "\nError in line #%d: %s\n", LN, Msg );
    exit( 1 );
}

#if GRAPHICS == YES
static void draw_box( block *Blk, vector *Loc )
/*
    Draws a 3D-box at the given location.
*/
{
    static int init = 0;
    static double CosTh, SinTh, CosPh, SinPh, Pi_180 = PI / 180.0;
    static fg_coord_t Polygon[ 5 ][ 2 ];
    double xe, ye, ze, xs[ 7 ], ys[ 7 ];
    fg_coord_t x, y, z;
    unsigned vertex, side;
    static unsigned Point[ 3 ][ 5 ] = {
        { 7, 6, 4, 5, 7 }, /* top */
        { 1, 3, 7, 5, 1 }, /* right */
        { 3, 2, 6, 7, 3 }  /* front */
    };
    static fg_color_t Color[ 3 ] = { 15, 8, 7 };

    /*  When called for the first time, calculate some constants  */
    if( !init ) {
        init++;
        Th *= Pi_180;
        Ph *= Pi_180;
        CosTh = cos( Th );
        SinTh = sin( Th );
        CosPh = cos( Ph );
        SinPh = sin( Ph );
    }
    /*  Calculate eye and screen coordinates of visible vertices  */
    for( vertex = 1; vertex < 8; vertex++ ) {
        x = Loc->coord[ 1 ] + ( vertex & 1 ? Blk->edge[ 1 ] : 0 );
        y = Loc->coord[ 0 ] + ( vertex & 2 ? Blk->edge[ 0 ] : 0 );
#if DIM == 3
        z = Loc->coord[ 2 ] + ( vertex & 4 ? Blk->edge[ 2 ] : 0 );
#elif DIM == 2
        z = ( vertex & 4 ? 1 : 0 );
#else
#error GRAPHICS display only allowed in 2 or 3 dimensions
#endif
        xe = -x * SinTh + y * CosTh;
        ye = -x * CosTh * CosPh - y * SinTh * CosPh + z * SinPh;
        ze = -x * CosTh * SinPh - y * SinTh * SinPh - z * CosPh + D;
        xs[ vertex-1 ] = fg.displaybox[ FG_X2 ] / 2 + VD * xe / ze;
        ys[ vertex-1 ] = fg.displaybox[ FG_Y2 ] / 2 + VD * ye / ze;
    }
    /*  Draw right hand side, front, and top of the box  */
    for( side = 0; side < 3; side++ ) {
        for( vertex = 0; vertex < 5; vertex++ ) {
            Polygon[ vertex ][ 0 ] = xs[ Point[ side ][ vertex ]-1 ];
            Polygon[ vertex ][ 1 ] = ys[ Point[ side ][ vertex ]-1 ];
        }
        fg_fillpolygon( Color[ side ], FG_MODE_SET, ~0, 4,
            (fg_coord_t far *)Polygon, ViewPort );
        fg_drawpolygon( 0, FG_MODE_SET, ~0, FG_LINE_SOLID, 4,
            (fg_coord_t far *)Polygon, ViewPort );
    }
}
#endif
