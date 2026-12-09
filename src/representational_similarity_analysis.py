import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'output/pilota/hidden_states'
OUT = ROOT / 'output/pilota/rsa'
MODALITIES = ('audio', 'video')
N_PERM = 2000
SEED = 42


def unit(x):
    # Centro e normalizzo i ranghi: il prodotto scalare equivale a Pearson sui ranghi.
    x = x - x.mean()
    norm = np.linalg.norm(x)
    return x / norm if norm > 1e-10 else np.full_like(x, np.nan)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(DATA / 'metadata.csv')
    states = {m: np.load(DATA / f'{m}.npy') for m in MODALITIES}
    shape = states['audio'].shape
    if len(shape) != 3 or shape != states['video'].shape or shape[0] != len(meta):
        raise ValueError('Shape incompatibili con i metadata.')
    if not meta.event_id.is_unique or not all(np.isfinite(x).all() for x in states.values()):
        raise ValueError('Eventi duplicati o attivazioni non finite.')

    n, layers, _ = shape
    y = meta.numerosity.to_numpy(dtype=float)
    groups = meta.event_id.str.replace(r'\.\d+$', '', regex=True)
    i, j = np.triu_indices(n, k=1)
    keep = groups.to_numpy()[i] != groups.to_numpy()[j]
    i, j = i[keep], j[keep]

    # RDM numerica e RDM rappresentazionali: stesso ordine degli eventi per entrambe le modalità.
    numerical = squareform(pdist(y[:, None], metric='cityblock'))
    rdms = {m: np.stack([squareform(pdist(states[m][:, l].astype(float), metric='cosine'))
                         for l in range(layers)]) for m in MODALITIES}
    np.save(OUT / 'numerical_rdm.npy', numerical)
    for m in MODALITIES:
        np.save(OUT / f'{m}_rdm.npy', rdms[m])
    meta.assign(source_group=groups).to_csv(OUT / 'metadata.csv', index=False)

    # Controllo sia la differenza sia la lunghezza media dei due input, in entrambe le modalità.
    controls = []
    for m in MODALITIES:
        tokens = np.log1p(meta[f'{m}_tokens'].to_numpy(dtype=float))
        controls.extend([np.abs(tokens[i] - tokens[j]), (tokens[i] + tokens[j]) / 2])
    design = np.column_stack([np.ones(len(i)), rankdata(np.column_stack(controls), axis=0)])

    def ranked(matrix):
        v = matrix[i, j]
        # Una RDM costante (es. embedding iniziale) non ha correlazione definita.
        return rankdata(v) if np.isfinite(v).all() and np.ptp(v) > 1e-10 else np.full(len(v), np.nan)

    def residual(ranks):
        if not np.isfinite(ranks).all():
            return ranks
        return ranks - design @ np.linalg.lstsq(design, ranks, rcond=None)[0]

    rows = []
    for layer in range(layers):
        ranks = {m: ranked(rdms[m][layer]) for m in MODALITIES}
        ranks['numerical'] = ranked(numerical)
        raw = {k: unit(v) for k, v in ranks.items()}
        partial = {k: unit(residual(v)) for k, v in ranks.items()}
        for a, b in [('audio', 'numerical'), ('video', 'numerical'), ('audio', 'video')]:
            rows.append({'layer': layer, 'comparison': f'{a}-{b}',
                         'rho': raw[a] @ raw[b], 'partial_rho': partial[a] @ partial[b]})
    results = pd.DataFrame(rows)
    results.to_csv(OUT / 'metrics.csv', index=False)

    # Test esplorativo sulla RSA non controllata: un segmento per gruppo, scelto per ID.
    # Permuto le etichette a livello di evento, non le singole celle della RDM.
    idx = meta.assign(source_group=groups).sort_values('event_id').drop_duplicates('source_group').index.to_numpy()
    u, v = np.triu_indices(len(idx), k=1)
    target = y[idx]
    matrices = np.stack([unit(rankdata(r[idx[u], idx[v]]))
                         if np.isfinite(r[idx[u], idx[v]]).all() and np.ptp(r[idx[u], idx[v]]) > 1e-10
                         else np.full(len(u), np.nan)
                         for m in MODALITIES for r in rdms[m]])
    good = np.isfinite(matrices).all(axis=1)
    if not good.any():
        raise ValueError('Nessuna RDM variabile per il test di permutazione.')
    observed = matrices[good] @ unit(rankdata(np.abs(target[u] - target[v])))
    rng = np.random.default_rng(SEED)
    null_max = np.empty(N_PERM)
    # Max statistic: correzione congiunta per tutti i layer e le due modalità.
    with threadpool_limits(limits=2):
        for start in range(0, N_PERM, 100):
            permuted = np.stack([rng.permutation(target) for _ in range(min(100, N_PERM - start))])
            distances = np.abs(permuted[:, u] - permuted[:, v])
            ranks = rankdata(distances, axis=1)
            ranks -= ranks.mean(axis=1, keepdims=True)
            ranks /= np.linalg.norm(ranks, axis=1, keepdims=True)
            null_max[start:start + len(ranks)] = np.abs(matrices[good] @ ranks.T).max(axis=0)
    p = (1 + (null_max[:, None] >= np.abs(observed)).sum(axis=0)) / (N_PERM + 1)
    tests = pd.DataFrame([(m, l) for m in MODALITIES for l in range(layers)], columns=['modality', 'layer'])
    tests.loc[good, 'rho_subset'] = observed
    tests.loc[good, 'p_fwer'] = p
    tests.to_csv(OUT / 'permutation.csv', index=False)
    meta.iloc[idx].to_csv(OUT / 'permutation_subset.csv', index=False)

    for column in ('rho', 'partial_rho'):
        ax = results.pivot(index='layer', columns='comparison', values=column).plot(figsize=(9, 4))
        ax.axhline(0, color='gray', linewidth=0.8)
        ax.set(xlabel='Layer index', ylabel='Spearman rho' if column == 'rho' else 'Partial Spearman rho', ylim=(-1, 1))
        plt.tight_layout()
        plt.savefig(OUT / f'{column}.png', dpi=200)
        plt.close()

    config = {'shape': list(shape), 'n_source_groups': int(groups.nunique()), 'n_distances': len(i),
              'group_rule': r'remove trailing \.\d+$ from event_id', 'distance': 'cosine / absolute numerical difference',
              'controls': 'ranked absolute difference and pair mean of log1p token counts, both modalities',
              'n_permutations': N_PERM, 'seed': SEED, 'permutation_subset_n': len(idx),
              'permutation': 'unadjusted numerical RSA; one lexicographically first event per source; two-sided max abs rho'}
    (OUT / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    print(results.loc[results.groupby('comparison').rho.idxmax()].to_string(index=False))
    print('\nSaved to', OUT)


if __name__ == '__main__':
    main()
