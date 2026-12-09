"""Wilson score interval for a binomial proportion"""

import math


def wilson(k, n, z=1.96):
    #error message to avoid dividing by 0, negative values for n
    if n <= 0:
        raise ValueError("n <= 0")

    #error message to avoid negative values for k
    if k<0:
        raise ValueError("k < 0")

    #prevent more successes than attempts
    if k > n:
        raise ValueError("k > n")
    
    denom = 1 + z**2 / n
    p_hat = k/n
    center = (p_hat+z**2/(2*n))/denom
    half = z*math.sqrt((p_hat*(1-p_hat)/n + z**2/(4*(n**2))))/denom

    #bounds clamped to [0,1]
    lower = center - half
    lower = max(0.0, lower)

    upper = center + half
    upper = min(1.0, upper)

    return (lower,upper)
