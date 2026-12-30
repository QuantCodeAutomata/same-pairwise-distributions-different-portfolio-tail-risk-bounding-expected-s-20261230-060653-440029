"""Exact rational polynomials in the deficit budget b and the operators I and J."""

from fractions import Fraction
from math import factorial
from typing import Sequence

from sympy.polys.domains import QQ
from sympy.polys.rings import PolyElement, ring

RING, B = ring("b", QQ)

# 10 g(1 - u) / 3 = 1 + 2u - u^2 (operator I) and (1 - u)(1 + 2u - u^2) (operator J).
I_KERNEL = (1, 2, -1)
J_KERNEL = (1, 1, -3, 1)


def to_qq(value: Fraction | int):
    """Fraction to the rational type of the polynomial ring."""
    value = Fraction(value)
    return QQ(value.numerator, value.denominator)


def to_fraction(value) -> Fraction:
    """Ring coefficient to Fraction."""
    return Fraction(int(value.numerator), int(value.denominator))


def from_coefficients(coefficients: Sequence[Fraction | int]) -> PolyElement:
    """Polynomial with the given coefficients in ascending powers of b."""
    return RING.from_dict({(n,): to_qq(c) for n, c in enumerate(coefficients) if c})


def coefficients(poly: PolyElement) -> list[Fraction]:
    """Dense ascending coefficients of a polynomial."""
    if not poly:
        return [Fraction(0)]
    dense = [Fraction(0)] * (poly.degree() + 1)
    for (power,), value in poly.items():
        dense[power] = to_fraction(value)
    return dense


def evaluate(poly: PolyElement, point: Fraction) -> Fraction:
    """Exact value of the polynomial at a rational point."""
    result = Fraction(0)
    for value in reversed(coefficients(poly)):
        result = result * point + value
    return result


def apply_operator(poly: PolyElement, kernel: Sequence[int], times: int = 1) -> PolyElement:
    """Apply p -> (3/10) int_0^b kernel(u) p(b - u) du the given number of times.

    Uses the beta integral int_0^b u^i (b-u)^n du = i! n! b^(i+n+1) / (i+n+1)!.
    """
    for _ in range(times):
        image: dict[tuple[int], Fraction] = {}
        for (n,), value in poly.items():
            scale = Fraction(3, 10) * to_fraction(value)
            for i, weight in enumerate(kernel):
                beta = Fraction(factorial(i) * factorial(n), factorial(i + n + 1))
                image[(i + n + 1,)] = image.get((i + n + 1,), 0) + scale * weight * beta
        poly = RING.from_dict({key: to_qq(c) for key, c in image.items() if c})
    return poly


def apply_i(poly: PolyElement, times: int = 1) -> PolyElement:
    """Operator I of section 6.3."""
    return apply_operator(poly, I_KERNEL, times)


def apply_j(poly: PolyElement, times: int = 1) -> PolyElement:
    """Operator J of Proposition 6.2 (extra factor 1 - u in the integrand of I)."""
    return apply_operator(poly, J_KERNEL, times)


def mobius_coefficients(
    poly: PolyElement, lower: Fraction, upper: Fraction, degree: int
) -> list[Fraction]:
    """Coefficients of (1 + x)^m F((l + u x) / (1 + x)), m = degree.

    All of them positive implies F > 0 on [lower, upper] (proof of Proposition 6.2).
    """
    dense = coefficients(poly)
    if len(dense) - 1 > degree:
        raise ValueError(f"degree {len(dense) - 1} exceeds the bound {degree}")
    numerator = RING.from_dict({(0,): to_qq(lower), (1,): to_qq(upper)})
    powers_numerator, powers_denominator = [RING(1)], [RING(1)]
    for _ in range(degree):
        powers_numerator.append(powers_numerator[-1] * numerator)
        powers_denominator.append(powers_denominator[-1] * (RING(1) + B))
    total = RING(0)
    for n, value in enumerate(dense):
        total += powers_numerator[n] * powers_denominator[degree - n] * to_qq(value)
    image = coefficients(total)
    return image + [Fraction(0)] * (degree + 1 - len(image))
