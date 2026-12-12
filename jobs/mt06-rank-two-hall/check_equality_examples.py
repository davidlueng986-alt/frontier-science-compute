"""Exactly reproduce the single-direction and two-direction trace minimizers."""
from fractions import Fraction as F

r, p = F(3), F(3, 4)
normal_k = 1 / ((1 - p) + p / r)
tangent_k = 1 - p + r * p
tangent_R = p * normal_k / r  # High-phase normal field from current continuity.


def stack(orientations):
    """Outer normal e_3; active child normals e_1 or e_2."""
    layers = [(F(1, 3), (1, 1, 1), (0, 0, 0))]
    for axis, weight in orientations:
        K = [tangent_k] * 3
        R = [tangent_R] * 3
        K[axis], R[axis] = normal_k, p
        layers.append((weight, K, R))
    h = sum(w / K[2] for w, K, R in layers)
    K_eff = tuple(sum(w * K[d] for w, K, R in layers) for d in (0, 1)) + (1 / h,)
    R_eff = tuple(sum(w * R[d] / (h * K[2]) for w, K, R in layers)
                  for d in (0, 1)) + (sum(w * R[2] for w, K, R in layers),)
    return K_eff, R_eff


if __name__ == "__main__":
    K1, R1 = stack([(0, F(2, 3))])
    K2, R2 = stack([(0, F(1, 3)), (1, F(1, 3))])
    assert K1 == (F(5, 3), F(2), F(5, 3))
    assert K2 == (F(11, 6), F(11, 6), F(5, 3))
    assert R1 == (F(1, 3), F(2, 9), F(1, 3))
    assert R2 == (F(5, 18), F(5, 18), F(1, 3))
    assert sum(R1) == sum(R2) == F(8, 9)
    print("Both trace-minimizing Hall-conductivity spectra verified exactly.")
