"""Pure longest-kinematic-word symbols of regulated ordered Mellin seeds.

For F_{n,m}=J_{0,m}, the coefficient [eps^r] has at most n+r
kinematic symbol slots.  This module recursively obtains that longest
symbol from the exact boundary differential in Section 3.  It does not
claim to compute shorter finite words of shifted graph integrals.
"""
from __future__ import annotations

from collections import defaultdict
from fractions import Fraction
from functools import lru_cache


def add_word(out, word, coeff):
    out[word] += coeff
    if not out[word]:
        del out[word]


def lift_letter(letter, j):
    """Undo merger of ordered coordinates j,j+1 (zero-based)."""
    return letter[:j] + (letter[j], letter[j]) + letter[j+1:]


@lru_cache(None)
def longest_symbol(m, r):
    """Return exact longest-word tensor of [eps^r] F_{len(m),m}.

    Letters are coefficient vectors in the original ordered rates a_i.
    The empty word represents the leading eps pole's rational residue.
    """
    m = tuple(m)
    n = len(m)
    if r < -n:
        return {}
    if r == -n:
        partial = 0
        residue = Fraction(1)
        for multiplicity in m:
            partial += multiplicity
            residue /= partial
        return {(): residue}
    if n == 1:
        # Gamma(m eps) a^{-m eps}: its longest logarithmic word at
        # eps^r has logarithmic coefficient (-m)^(r+1)/(m (r+1)!).
        # The symbol of log(a)^weight is weight! repeated letters.
        weight = r + 1
        coeff = Fraction((-m[0])**weight, m[0])
        return {((1,),)*weight: coeff} if coeff else {}

    out = defaultdict(Fraction)
    for j in range(n-1):
        merged = m[:j] + (m[j]+m[j+1],) + m[j+2:]
        for word, coeff in longest_symbol(merged, r).items():
            raised = tuple(lift_letter(letter, j) for letter in word)
            for k, sign in ((j, 1), (j+1, -1)):
                last = tuple(int(h == k) for h in range(n))
                add_word(out, raised+(last,), sign*coeff)
    for word, coeff in longest_symbol(m, r-1).items():
        for j, multiplicity in enumerate(m):
            last = tuple(int(h == j) for h in range(n))
            add_word(out, word+(last,), -multiplicity*coeff)
    return dict(out)


if __name__ == '__main__':
    expected = {
        ((0,1),(0,1)): Fraction(1),
        ((0,1),(1,0)): Fraction(1),
        ((1,1),(1,0)): Fraction(-1),
        ((1,1),(0,1)): Fraction(1),
    }
    assert longest_symbol((1,1), 0) == expected
    for n in range(1,5):
        tensor = longest_symbol((1,)*n, 0)
        letters = {q for word in tensor for q in word}
        print(f'n={n}: {len(tensor)} words; {len(letters)} letters')
