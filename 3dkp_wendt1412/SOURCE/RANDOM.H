/*
    RANDOM.H
    double-Zufallsgenerator
    LP 03/1991
*/

#ifndef __RANDOM_H
#define __RANDOM_H  1

#if __cplusplus
extern "C" {
#endif

double random( void );
unsigned int next_event( const double );
double exp_random( const double );
double norm_random( const double, const double );

#if __cplusplus
}
#endif

#endif /* __RANDOM_H */
