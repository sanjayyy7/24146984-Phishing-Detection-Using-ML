"""Rq3 cross validation."""
from __future__ import annotations
from settings import Path, SEED, StratifiedGroupKFold, StratifiedKFold, pd
from evaluation import evaluate, save_plot


# Train and evaluate the four models across five folds.
def rq3(X_dev, y_dev, output: Path, selected_models, groups=None):

    print('\nRQ3 — Five-fold CV of previously selected configurations (not nested CV)')

    cv = (StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)

          if groups is not None else StratifiedKFold(n_splits=5, shuffle=True,

                                                     random_state=SEED))

    records = []

    split_iter = cv.split(X_dev, y_dev, groups) if groups is not None else cv.split(X_dev, y_dev)

    for fold, (train_idx, val_idx) in enumerate(split_iter, start=1):

        for name, estimator in selected_models.items():

            result = evaluate(estimator, X_dev.iloc[train_idx], y_dev.iloc[train_idx],

                              X_dev.iloc[val_idx], y_dev.iloc[val_idx])

            records.append({'model': name, 'fold': fold, **result})

            print(f'  Fold {fold} {name:20s} recall={result["recall"]:.3f} '

                  f'F1={result["f1"]:.3f}')

    df = pd.DataFrame(records)

    df.to_csv(output / 'rq3_cv_folds.csv', index=False)

    summary = df.groupby('model').agg(

        precision_mean=('precision', 'mean'), precision_std=('precision', 'std'),

        recall_mean=('recall', 'mean'), recall_std=('recall', 'std'),

        f1_mean=('f1', 'mean'), f1_std=('f1', 'std'),

        accuracy_mean=('accuracy', 'mean'), accuracy_std=('accuracy', 'std'),

        fn_mean=('fn', 'mean'), fp_mean=('fp', 'mean'),

    ).reset_index()

    summary.to_csv(output / 'rq3_cv_summary.csv', index=False)

    save_plot(df, 'fold', 'recall',

              'RQ3: Phishing recall across five folds', output / 'rq3_fold_recall.png')

    save_plot(df, 'fold', 'f1',

              'RQ3: F1-score across five folds', output / 'rq3_fold_f1.png')

    print('\nCross-validation summary (sample standard deviation):')

    print(summary[['model', 'precision_mean', 'precision_std', 'recall_mean',

                   'recall_std', 'f1_mean', 'f1_std']].to_string(index=False))
