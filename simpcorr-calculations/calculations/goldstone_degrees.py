"""Read the physical folded-letter coefficient samples and check the contour phase."""
from collections import defaultdict
import json
import gzip
from pathlib import Path
from energy_letters import canonical
from paths import DATA, ROOT


def target_terms(rows, target, prime):
    result = defaultdict(int)
    for row in rows:
        word = tuple(canonical(letter) for letter in row['vectors'])
        if target in word:
            periods = (row['EulerGamma_power'], *row['period_powers_zeta2_to_5'])
            result[word, periods] += row['coefficient_mod_prime']
    return {word: c % prime for word, c in result.items() if c % prime}


def main():
    results = []
    for r in (1,2):
        with gzip.open(ROOT / 'inputs' / f'goldstone-r{r}.json.gz','rt') as source:
            d = json.load(source)
        target, prime = canonical(d['letter_vector']), d['prime']
        for profile in ('balanced','unbalanced'):
            terms = {}
            for side in ('W','C'):
                terms[side] = {tuple(map(int, label.split(':')[1].split(','))):
                               target_terms(rows, target, prime)
                               for label,rows in d[side].items() if label.startswith(profile+':')}
            degrees = [min(sum(order) for order, words in terms[side].items() if words) for side in ('W','C')]
            assert degrees == [r+1,r+2]
            for h in range(r+3):
                a = r+2-h
                predicted = defaultdict(int)
                for word,c in terms['W'].get((h-1,a),{}).items():
                    predicted[word] += c
                if profile == 'unbalanced':
                    for word,c in terms['W'].get((h,a-1),{}).items():
                        predicted[word] += c
                assert {w:c % prime for w,c in predicted.items() if c % prime} == terms['C'][h,a]
            results.append(dict(r=r,profile=profile,wavefunction_degree=degrees[0],
                                correlator_degree=degrees[1],prime=prime,leading_coefficients_checked=r+3))
    (DATA/'goldstone-degrees.json').write_text(json.dumps(results, indent=2)+'\n')
    print('Folded-letter degrees and leading contour coefficients verified.')


if __name__ == '__main__':
    main()
