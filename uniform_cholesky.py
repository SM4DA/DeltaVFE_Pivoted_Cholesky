import numpy as np

# TODO: integrate into RPCholesky

def uniform_pivots(n: int, m: int, seed: int = 0):
    """
    Uniform Nystrom sampling: m pivots drawn uniformly at random without replacement from n training points
    (Williams & Seeger, 2001). 

    :param n: number of training points.
    :param m: target rank (clipped to n).
    :param seed: seed of the random permutation.
    :return: list of m pivot indices.
    """
    rng = np.random.default_rng(seed)
    return [int(i) for i in rng.permutation(n)[:min(int(m), int(n))]]