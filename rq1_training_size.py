"""Rq1 training size."""
from __future__ import annotations
from settings import Path, SEED, np, pd, train_test_split
from evaluation import evaluate, save_plot


def group_aware_subsample(groups: pd.Series, y: pd.Series, fraction: float,

                          seed: int) -> np.ndarray:

    """Select whole hostname groups, approximately matching a target row fraction.



    No group is partially included. The actual row count may differ from the

    target; RQ1 records that count in ``train_rows``. Retry deterministic group

    orders if the first selection contains only one class.

    """

    if not 0 < fraction <= 1:

        raise ValueError('Training fraction must be in (0, 1].')

    if len(groups) != len(y):

        raise ValueError('groups and y must have the same length.')

    if fraction == 1.0:

        return np.arange(len(y))



    group_array = groups.to_numpy()

    labels = y.to_numpy()

    unique_groups, inverse = np.unique(group_array, return_inverse=True)

    group_indices = [np.flatnonzero(inverse == i)

                     for i in range(len(unique_groups))]

    target = max(1, round(len(y) * fraction))

    for attempt in range(100):

        rng = np.random.default_rng(seed + attempt)

        order = rng.permutation(len(group_indices))

        selected = []

        count = 0

        for group_id in order:

            idx = group_indices[group_id]

            # Stop before adding a whole group only when that is closer to target.

            if selected and abs(count - target) <= abs(count + len(idx) - target):

                break

            selected.append(idx)

            count += len(idx)

            if count >= target:

                break

        indices = np.sort(np.concatenate(selected))

        if np.unique(labels[indices]).size < 2:

            chosen_ids = set(int(i) for i in order[:len(selected)])

            for group_id in order:

                if int(group_id) in chosen_ids:

                    continue

                candidate = np.concatenate([indices, group_indices[group_id]])

                if np.unique(labels[candidate]).size == 2:

                    indices = np.sort(candidate)

                    break

        if np.unique(labels[indices]).size == 2:

            return indices

    raise ValueError('Could not select whole hostname groups containing both classes.')


# Try each training size; train all four models; save results and three graphs.
def rq1(X_train, y_train, X_val, y_val, output: Path, selected_models,

        g_train=None):

    print('\nRQ1 — Training dataset size')

    records = []

    for fraction in [0.10, 0.25, 0.50, 0.75, 1.0]:

        if fraction == 1.0:

            indices = np.arange(len(y_train))

        elif g_train is not None:

            indices = group_aware_subsample(g_train.reset_index(drop=True),

                                             y_train.reset_index(drop=True),

                                             fraction, SEED)

        else:

            indices, _ = train_test_split(np.arange(len(y_train)), train_size=fraction,

                                          stratify=y_train, random_state=SEED)

        for name, estimator in selected_models.items():

            result = evaluate(estimator, X_train.iloc[indices], y_train.iloc[indices],

                              X_val, y_val)

            records.append({'model': name, 'train_fraction': fraction,

                            'train_rows': len(indices), **result})

            print(f'  {name:20s} {fraction:.0%} F1={result["f1"]:.3f}')

    df = pd.DataFrame(records)

    df.to_csv(output / 'rq1_training_size.csv', index=False)

    save_plot(df, 'train_fraction', 'recall',

              'RQ1: Phishing recall by training size', output / 'rq1_recall.png')

    save_plot(df, 'train_fraction', 'f1',

              'RQ1: F1-score by training size', output / 'rq1_f1.png')

    save_plot(df, 'train_fraction', 'train_seconds',

              'RQ1: Training time by training size', output / 'rq1_training_time.png')
