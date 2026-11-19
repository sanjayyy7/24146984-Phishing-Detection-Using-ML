"""Final evaluation."""
from __future__ import annotations
from settings import PHIUSIIL_ATTACKER_CONTROLLABLE, Path, RESULTS_DIR, SEED, WEBSITES_ATTACKER_CONTROLLABLE, clone, pd, permutation_importance, plt, time
from evaluation import scores, save_confusion_matrix


def attacker_controllability(dataset: str, feature: str):

    """Return True/False for attacker-controllability; None if unknown."""

    if dataset == 'phiusiil':

        return PHIUSIIL_ATTACKER_CONTROLLABLE.get(feature)

    if dataset == 'websites':

        return WEBSITES_ATTACKER_CONTROLLABLE.get(feature)

    return None


def save_feature_importance(X_dev, y_dev, X_train, y_train, X_val, y_val, dataset: str,

                            output: Path, selected_models):

    """Impurity + permutation importance for Random Forest, with controllability."""

    forest = clone(selected_models['Random Forest'])

    forest.fit(X_dev, y_dev)

    impurity = pd.DataFrame({'feature': X_dev.columns,

                             'importance': forest.feature_importances_})

    impurity['attacker_controllable'] = impurity['feature'].map(

        lambda f: attacker_controllability(dataset, f))

    impurity = impurity.sort_values('importance', ascending=False)

    impurity.to_csv(output / 'random_forest_feature_importance.csv', index=False)



    # Validation-only permutation importance: model has never seen X_val labels.

    validation_forest = clone(selected_models['Random Forest'])

    validation_forest.fit(X_train, y_train)

    perm = permutation_importance(validation_forest, X_val, y_val, scoring='f1',

                                  n_repeats=5, random_state=SEED, n_jobs=1)

    perm_df = pd.DataFrame({

        'feature': X_dev.columns,

        'importance_mean': perm.importances_mean,

        'importance_std': perm.importances_std,

    })

    perm_df['attacker_controllable'] = perm_df['feature'].map(

        lambda f: attacker_controllability(dataset, f))

    perm_df = perm_df.sort_values('importance_mean', ascending=False)

    perm_df.to_csv(output / 'random_forest_permutation_importance.csv', index=False)



    # Bar chart of top permutation importances, coloured by controllability

    top = perm_df.head(12).iloc[::-1]

    colours = ['#dc2626' if v is True else

               '#16a34a' if v is False else '#6b7280'

               for v in top['attacker_controllable']]

    fig, ax = plt.subplots(figsize=(9.5, 5.5))

    ax.barh(top['feature'], top['importance_mean'], xerr=top['importance_std'],

            color=colours, capsize=3)

    ax.set_xlabel('Permutation importance (mean F1 drop, 5 repeats)')

    ax.set_title('Top 12 permutation importances (red = attacker-controlled, '

                 'green = not freely controllable)', fontweight='bold', fontsize=10)

    fig.tight_layout()

    fig.savefig(output / 'permutation_importance.png', dpi=200, bbox_inches='tight')

    plt.close(fig)

    print('\nTop 5 impurity importances:')

    print(impurity.head(5).to_string(index=False))

    print('Top 5 permutation importances:')

    print(perm_df.head(5).to_string(index=False))


def final_evaluation(X_dev, y_dev, X_test, y_test, X_train, y_train, X_val, y_val, dataset: str, output: Path,

                     selected_models):

    print('\nIndependent final held-out test')

    records = []

    for name, estimator in selected_models.items():

        fitted = clone(estimator)

        started = time.perf_counter()

        fitted.fit(X_dev, y_dev)

        elapsed = time.perf_counter() - started

        predicted = fitted.predict(X_test)

        records.append({'model': name, 'train_seconds': elapsed,

                        **scores(y_test, predicted)})

        safe_name = name.lower().replace(' ', '_')

        save_confusion_matrix(y_test, predicted,

                              f'Final test confusion matrix: {name}',

                              output / f'confusion_matrix_{safe_name}.png')

    df = pd.DataFrame(records)

    df.to_csv(output / 'final_test.csv', index=False)

    print(df[['model', 'precision', 'recall', 'f1', 'accuracy',

              'fn', 'fp', 'false_positive_rate']].to_string(index=False))

    save_feature_importance(X_dev, y_dev, X_train, y_train, X_val, y_val, dataset, output,

                            selected_models)


def cross_dataset_summary():

    """Compare independently trained models; NOT cross-dataset transfer."""

    rows = []

    for dataset in ('phiusiil', 'websites'):

        path = RESULTS_DIR / dataset / 'final_test.csv'

        if not path.exists():

            continue

        df = pd.read_csv(path)

        for _, r in df.iterrows():

            rows.append({'dataset': dataset, 'model': r['model'],

                         'recall': r['recall'], 'precision': r['precision'],

                         'f1': r['f1'], 'fpr': r['false_positive_rate'],

                         'fn': int(r['fn']), 'fp': int(r['fp'])})

    if not rows:

        return

    out = pd.DataFrame(rows)

    out.to_csv(RESULTS_DIR / 'cross_dataset_comparison.csv', index=False)

    print('\nWithin-dataset final-test comparison (not cross-dataset transfer):')

    print(out.to_string(index=False))
