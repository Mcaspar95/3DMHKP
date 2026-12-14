/*
    RANDOM.C
    double-Zufallsgenerator
    LP 03/1991
*/

#include <limits.h>
#include <math.h>
#include <time.h>

#include <random.h>

/*  random() gibt eine double-Zufallszahl im Intervall [0;1[ zur…k, die
    auf der Basis des ANSI-Integer-ZZG berechnet wird                       */

double random()
{
    static time_t now = 0;
    static unsigned long int ul1, ul2;

/*  Generiere die erste Zufallszahl aus der Systemzeit                      */
    if( !now ) {
        ul1 = time( &now );
        ul2 = ~ul1;
    }
/*  Mische das Ganze mit dem ANSI-ZZG auf                                   */
    ul1 = ul1 * 1103515245 + 12345;
    ul2 = ul2 * 1103515245 + 12345;
/*  Gib das Ergebnis im Intervall [0;1[ zur…k                              */
    return ( ( ( ul1 >> 8 ) & INT_MAX ) / ( 1.0+INT_MAX )
        + ( ( ul2 >> 8 ) & INT_MAX ) ) / ( 1.0+INT_MAX );
}

/*  next_event( p ) gibt eine ganze Zufallszahl zur…k, die so verteilt
    ist wie die Anzahl der Experimente vor dem n�chsten Eintreten des Er-
    eignisses in einer Bernoullikette mit Eintrittswahrscheinlichkeit p     */

unsigned int next_event( const double prob )
{
    double next;
    if( prob == 1.0 )
        return 1U;
    if( prob == 0.0 )
        return 60000U;
    next = log( random() ) / log( 1.0 - prob ) + 1.0;
    return ( next > 60000.0 ) ? 60000U : (unsigned int)next;
}

/*  exp_random( alpha ) gibt eine exponentialverteilte Zufallszahl mit dem
    Parameter alpha zur…k
    Vgl. HILLIER/LIEBERMAN: Operations Research, 1988, S. 784               */

double exp_random( const double alpha )
{
    return log( random() ) / -alpha;
}

/*  norm_random( my, sigma ) gibt eine nach N(my, sigma) verteilte
    Zufallszahl zur…k
    Vgl. HILLIER/LIEBERMAN: Operations Research, 1988, S. 785               */

double norm_random( const double my, const double sigma )
{
    double rnd = 0.0;
    int n;

    for( n = 0; n < 12; n++ )
        rnd += random();
    return sigma * ( rnd - 6.0 ) + my;
}
