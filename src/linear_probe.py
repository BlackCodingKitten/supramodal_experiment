import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'output/pilota/hidden_states'
OUT = ROOT / 'output/pilota/linear_probe'
MODALITIES = ('audio', 'video')
N_SPLITS = 5


def score(y, pred):
    # La correlazione non è definita per una predizione costante.
    rho = spearmanr(y, pred).statistic if np.ptp(pred) and np.ptp(y) else np.nan
    return {'mae': mean_absolute_error(y, pred), 'r2': r2_score(y, pred), 'spearman': rho}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(DATA / 'metadata.csv')
    states = {m: np.load(DATA / f'{m}.npy', mmap_mode='r') for m in MODALITIES}
    shape = states['audio'].shape
    if len(shape) != 3 or shape != states['video'].shape or shape[0] != len(meta):
        raise ValueError('Shape delle hidden states e metadata incompatibili.')
    if not meta.event_id.is_unique or not all(np.isfinite(x).all() for x in states.values()):
        raise ValueError('Eventi duplicati o attivazioni non finite.')

    y = meta.numerosity.to_numpy(dtype=float)
    # Ipotesi conservativa: .00, .01 ecc. indicano segmenti dello stesso video sorgente.
    groups = meta.event_id.str.replace(r'\.\d+$', '', regex=True)
    if groups.nunique() < N_SPLITS:
        raise ValueError('Numero insufficiente di gruppi per la cross-validation.')
    splits = list(GroupKFold(n_splits=N_SPLITS).split(meta, y, groups))
    fold_id = np.empty(len(meta), dtype=int)
    for fold, (train, test) in enumerate(splits):
        fold_id[test] = fold
    meta.assign(source_group=groups, fold=fold_id).to_csv(OUT / 'splits.csv', index=False)

    # Alpha fissato prima dell'analisi: stessa penalizzazione per tutti i layer.
    # Lo scaling viene stimato esclusivamente sugli esempi di training.
    alpha = float(shape[2])
    rows = []
    predictions = []

    def save(layer, source, target, pred, kind):
        rows.append({'layer': layer, 'train': source, 'test': target, 'kind': kind,
                     **score(y, pred)})
        predictions.append(pd.DataFrame({'event_id': meta.event_id, 'fold': fold_id,
                            'layer': layer, 'train': source, 'test': target, 'kind': kind,
                            'numerosity': y, 'prediction': pred}))

    # Baseline senza hidden states, stimata soltanto sul training di ogni fold.
    for name, statistic in [('median', np.median), ('mean', np.mean)]:
        pred = np.empty_like(y)
        for train, test in splits:
            pred[test] = statistic(y[train])
        save(-1, 'none', 'both', pred, name)

    with threadpool_limits(limits=2):
        # Controllo: la lunghezza dell'input da sola predice la numerosità?
        # Valutazione intra-modale, perché i token audio e video hanno scale diverse.
        for modality in MODALITIES:
            x = np.log1p(meta[[f'{modality}_tokens']].to_numpy(dtype=float))
            pred = np.empty_like(y)
            for train, test in splits:
                model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
                model.fit(x[train], y[train])
                pred[test] = model.predict(x[test])
            save(-1, modality, modality, pred, 'token_count')

        for layer in tqdm(range(shape[1]), desc='Linear probing', unit='layer'):
            x = {m: np.asarray(states[m][:, layer, :], dtype=np.float64) for m in MODALITIES}
            for source in MODALITIES:
                pred = {m: np.empty_like(y) for m in MODALITIES}
                for train, test in splits:
                    model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
                    model.fit(x[source][train], y[train])
                    # Il decoder e lo scaler rimangono identici nei due test.
                    for target in MODALITIES:
                        pred[target][test] = model.predict(x[target][test])
                for target in MODALITIES:
                    save(layer, source, target, pred[target], 'hidden_state')

    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUT / 'metrics.csv', index=False)
    pd.concat(predictions, ignore_index=True).to_csv(OUT / 'predictions.csv', index=False)
    config = {'shape': list(shape), 'n_source_groups': int(groups.nunique()),
              'n_splits': N_SPLITS, 'alpha': alpha, 'token_count_alpha': 1.0,
              'group_rule': r'remove trailing \.\d+$ from event_id',
              'metrics': 'pooled out-of-fold predictions; no rounding'}
    (OUT / 'config.json').write_text(json.dumps(config, indent=2))

    print(f'\nCoppie: {len(meta)} | Gruppi sorgente stimati: {groups.nunique()} | Stati: {shape[1]}')
    print('\nBaseline e controllo token count:')
    print(metrics[metrics.kind != 'hidden_state'].to_string(index=False))
    print('\nMiglior layer per MAE (esplorativo):')
    hidden = metrics[metrics.kind == 'hidden_state']
    print(hidden.loc[hidden.groupby(['train', 'test']).mae.idxmin()].to_string(index=False))
    print(f'\nRisultati: {OUT}')


if __name__ == '__main__':
    main()
