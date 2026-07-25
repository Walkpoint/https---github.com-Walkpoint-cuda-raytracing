#ifndef MATH_URILS_H
#define MATH_URILS_H

#include <cmath>
#include "vec3.cuh"

const float pi = 3.1415926535897932385;

float degrees_to_radians(float degress)
{
    return degress * pi / 180;
}

#endif