"""Conformal triangle symbols and the cyclic rolling-spectator witnesses."""
from collections import defaultdict
from fractions import Fraction
from itertools import permutations, combinations
from functools import cache
import json
import re

from energy_letters import canonical, text
from longest_words import longest_symbol
from ordered_rates import rates, mapword
from paths import DATA

NAMES = ('x1', 'x2', 'x3', 'y1', 'y2', 'y3')
EDGES = ((0, 1), (1, 2), (2, 0))
K = 'x1+x2+x3'


def vector(expression):
    terms = re.findall(r'([+-]?)([xy][123])', expression)
    if ''.join(sign + label for sign, label in terms) != expression:
        raise ValueError(expression)
    values = [0] * len(NAMES)
    for sign, label in terms:
        values[NAMES.index(label)] += -1 if sign == '-' else 1
    return canonical(values)


@cache
def sector(images):
    tensor = defaultdict(Fraction)
    for order in permutations(range(3)):
        physical = rates(3, EDGES, images, order)
        for word, coefficient in longest_symbol((1, 1, 1), 0).items():
            tensor[mapword(word, physical)] += coefficient
    return tensor


def main():
    direct = sector(())
    wave = defaultdict(Fraction)
    for size in range(4):
        for images in combinations(range(3), size):
            for word, coefficient in sector(images).items():
                wave[word] += (-1)**size * coefficient
    wave = {w: c for w, c in wave.items() if c}
    alphabet = {letter for word in wave for letter in word}
    assert (len(wave), len(alphabet)) == (336, 28)
    words = [
        (K, 'x3-y3-y2', 'x2-y1+y2'),
        ('x3+y3+y2', 'x1+x2-y3-y2', 'x2-y1-y2'),
        ('x2+y1+y2', 'x1+x3-y1-y2', 'x3-y3-y2'),
        ('x3+y3+y2', 'x2+y1-y2', 'x1-y1-y3'),
        ('x1+y1+y3', 'x2+x3-y1-y3', 'x3-y3-y2'),
        ('x3+y3+y2', 'x1+y1-y3', 'x2-y1-y2'),
        ('x2+y1+y2', 'x1-y1+y3', 'x3-y3-y2'),
    ]
    appendix = []
    for labels, expected in zip(words, (-1, 1, 1, -1, 1, -1, -1)):
        word = tuple(map(vector, labels))
        assert direct[word] == expected and wave[word] != 0
        appendix.append(dict(word=labels, direct=int(direct[word]), wavefunction=int(wave[word])))

    # An endpoint removes one independent external energy. It cannot supply
    # these first entries, which contain all three external energies.
    rolling = []
    restored = set()
    for j in range(3):
        x, y = NAMES[:3], NAMES[3:]
        k, m = (j+1) % 3, (j-1) % 3
        B = f'{x[k]}+{x[m]}-{y[m]}-{y[j]}'
        C = f'{K}+{y[j]}+{y[j]}'
        D = f'{x[k]}+{x[m]}+{y[j]}-{y[m]}'
        E_next = f'{x[m]}+{x[j]}-{y[k]}+{y[j]}'
        F = f'{x[m]}-{y[m]}-{y[k]}'
        for labels, expected in [((K,B,F),3), ((C,D,F),-3), ((C,E_next,F),-3)]:
            word = tuple(map(vector, labels))
            value = 3 * (sum(sector((e,))[word] for e in range(3)) - direct[word])
            assert value == expected
            rolling.append(dict(j=j+1, word=[text(L,NAMES) for L in word], coefficient=int(value)))
            restored.update(word)
    assert len(restored) == 16 and restored <= alphabet
    data = dict(variables=NAMES, appendix_D=appendix, rolling_witnesses=rolling,
                restored_letters=sorted(text(L,NAMES) for L in restored),
                wavefunction_words=[dict(word=[text(L,NAMES) for L in w], coefficient=int(c))
                                    for w,c in sorted(wave.items())])
    (DATA/'triangle-witnesses.json').write_text(json.dumps(data, indent=2)+'\n')
    print('336 wavefunction words, 28 letters, seven Appendix D rows and 16 rolling letters verified.')


if __name__ == '__main__':
    main()
