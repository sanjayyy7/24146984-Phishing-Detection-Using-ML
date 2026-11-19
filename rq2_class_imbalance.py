"""Rq2 class imbalance."""
from __future__ import annotations
from settings import Path, SEED, np, pd
from evaluation import evaluate, save_plot


def sample_ratio(y: pd.Series, size: int, fraction: float, seed: int) -> np.ndarray:

    rng = np.random.default_rng(seed)

    pos = np.flatnonzero(y.to_numpy() == 1)

    neg = np.flatnonzero(y.to_numpy() == 0)

    n_pos = round(size * fraction)

    n_neg = size - n_pos

    if len(pos) < n_pos or len(neg) < n_neg:

        raise ValueError(f'Insufficient examples for ratio {fraction}: '

                         f'need {n_pos} phishing and {n_neg} legitimate.')

    indices = np.concatenate([rng.choice(pos, n_pos, replace=False),

                              rng.choice(neg, n_neg, replace=False)])

    rng.shuffle(indices)

    return indices


# Keep sample size fixed; vary phishing proportion; repeat three times.
def rq2(X_train, y_train, X_val, y_val, output: Path, selected_models):

    print('\nRQ2 — Class imbalance')

    pos_count = int(y_train.sum())

    neg_count = len(y_train) - pos_count

    max_feasible = min(int(pos_count / 0.5), int(neg_count / 0.9))

    size = min(4000, max_feasible)

    size = (size // 10) * 10

    if size < 100:

        raise ValueError('Not enough training rows for class imbalance experiment.')

    print(f'  Fixed training size: {size} rows; validation distribution unchanged')

    records = []

    for fraction in [0.50, 0.30, 0.10]:

        for repeat in range(1, 4):

            indices = sample_ratio(y_train, size, fraction, SEED + repeat)

            for name, estimator in selected_models.items():

                result = evaluate(estimator, X_train.iloc[indices], y_train.iloc[indices],

                                  X_val, y_val)

                records.append({'model': name, 'phishing_fraction': fraction,

                                'repeat': repeat, 'train_rows': size, **result})

                print(f'  {name:20s} phishing={fraction:.0%} repeat={repeat} '

                      f'recall={result["recall"]:.3f} FPR={result["false_positive_rate"]:.4f}')

    df = pd.DataFrame(records)

    df.to_csv(output / 'rq2_imbalance_runs.csv', index=False)

    summary = df.groupby(['model', 'phishing_fraction']).agg(

        recall_mean=('recall', 'mean'), recall_std=('recall', 'std'),

        f1_mean=('f1', 'mean'), f1_std=('f1', 'std'),

        fpr_mean=('false_positive_rate', 'mean'),

        fpr_std=('false_positive_rate', 'std'),

        precision_mean=('precision', 'mean'),

        precision_std=('precision', 'std'),

    ).reset_index()

    summary.to_csv(output / 'rq2_imbalance_summary.csv', index=False)

    save_plot(summary.rename(columns={'recall_mean': 'recall'}), 'phishing_fraction',

              'recall', 'RQ2: Phishing recall by training class ratio',

              output / 'rq2_recall.png')

    save_plot(summary.rename(columns={'fpr_mean': 'false_positive_rate'}),

              'phishing_fraction', 'false_positive_rate',

              'RQ2: False-positive rate by class ratio', output / 'rq2_fpr.png')

    save_plot(summary.rename(columns={'f1_mean': 'f1'}), 'phishing_fraction', 'f1',

              'RQ2: F1-score by class ratio', output / 'rq2_f1.png')
