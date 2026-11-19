"""Rq4 missed phishing."""
from __future__ import annotations
from settings import Path, clone, np, pd, plt



# Identify missed phishing rows, calculate feature-group rates and compare model mistakes.
def rq4_false_negative_features(X_dev, y_dev, X_test, y_test,

                                dataset: str, output: Path, selected_models):

    """Descriptive, held-out-test false-negative analysis; no model selection.



    All four classifiers use the identical held-out samples. Feature strata

    are fixed using development data only. Report FNR = FN/(FN+TP) within

    each stratum; small groups are flagged and should not be over-interpreted.

    This is association, not causation, and is not cross-dataset transfer.

    """

    print('\nRQ4 — Features associated with false-negative phishing predictions')

    positive = (y_test.to_numpy() == 1)

    n_positive = int(positive.sum())

    if n_positive == 0:

        raise ValueError('RQ4 needs phishing examples in the held-out test set.')



    # Only the 18 locally extracted lexical URL features are available on

    # PhiUSIIL. Websites provides coded website features, not original URLs.

    binary = {'uses_https', 'host_is_ipv4'}

    # The UCI Websites features are encoded as discrete -1/0/+1 values.

    # Treat them as categorical; do not impose a continuous interpretation.

    features = list(X_test.columns)

    strata = {}

    definitions = []

    for feature in features:

        train_values = pd.to_numeric(X_dev[feature], errors='coerce')

        test_values = pd.to_numeric(X_test[feature], errors='coerce')

        if dataset == 'websites' or feature in binary:

            observed = sorted(train_values.dropna().unique().tolist())

            labels = test_values.map(lambda v: f'value={v:g}' if pd.notna(v) else 'missing')

            method = 'coded feature value' if dataset == 'websites' else 'binary feature value'

            definition = ', '.join(f'{v:g}' for v in observed)

        else:

            # Cutpoints are computed from development phishing URLs, without

            # using test outcomes. Duplicate quantiles are handled gracefully.

            reference = train_values[y_dev.to_numpy() == 1].dropna()

            edges = np.unique(np.quantile(reference.to_numpy(), [1/3, 2/3]))

            if len(edges) == 2:

                a, b = map(float, edges)

                labels = pd.Series(np.select(

                    [test_values <= a, test_values <= b],

                    [f'low (<= {a:.3g})', f'mid ({a:.3g}, {b:.3g}]'],

                    default=f'high (> {b:.3g})'), index=X_test.index)

                definition = f'development phishing terciles: {a:.8g}, {b:.8g}'

            elif len(edges) == 1:

                a = float(edges[0])

                labels = pd.Series(np.where(test_values <= a,

                    f'low (<= {a:.3g})', f'high (> {a:.3g})'), index=X_test.index)

                definition = f'development phishing median/quantile: {a:.8g}'

            else:

                labels = pd.Series('constant', index=X_test.index)

                definition = 'constant development phishing feature'

            labels.loc[test_values.isna()] = 'missing'

            method = 'development-phishing quantile bin'

        strata[feature] = labels.reset_index(drop=True)

        definitions.append({'feature': feature, 'method': method,

                            'definition': definition, 'dataset': dataset})

    pd.DataFrame(definitions).to_csv(output / 'rq4_feature_strata_definitions.csv', index=False)



    prediction_table = pd.DataFrame({'test_row_id': np.arange(len(X_test)),

                                     'actual_is_phishing': y_test.to_numpy(dtype=int)})

    # No raw URL strings are exported: row IDs refer only to this test partition.

    # Feature values can be joined with test_row_id if needed for local review.

    feature_table = X_test.copy().reset_index(drop=True)

    feature_table.insert(0, 'test_row_id', np.arange(len(X_test)))

    feature_table.to_csv(output / 'rq4_test_feature_values.csv', index=False)



    records, overall, missed_by_model = [], [], {}

    for name, estimator in selected_models.items():

        model = clone(estimator)

        model.fit(X_dev, y_dev)

        predicted = np.asarray(model.predict(X_test), dtype=int)

        missed = positive & (predicted == 0)

        missed_by_model[name] = missed

        safe = name.lower().replace(' ', '_')

        prediction_table[f'prediction_{safe}'] = predicted

        prediction_table[f'false_negative_{safe}'] = missed.astype(int)

        fn_count = int(missed.sum())

        overall.append({'dataset': dataset, 'model': name,

                        'phishing_test_samples': n_positive,

                        'false_negatives': fn_count,

                        'false_negative_rate': fn_count / n_positive})

        for feature in features:

            label_array = strata[feature].to_numpy()

            for level in sorted(pd.unique(label_array)):

                in_stratum = positive & (label_array == level)

                total = int(in_stratum.sum())

                if total == 0:

                    continue

                fn = int((missed & in_stratum).sum())

                rate = fn / total

                # Wilson 95% CI; intervals describe uncertainty within the

                # held-out sample, not population-level causal effects.

                z = 1.959963984540054

                denominator = 1 + z*z/total

                center = (rate + z*z/(2*total))/denominator

                half = z*np.sqrt(rate*(1-rate)/total + z*z/(4*total*total))/denominator

                records.append({'dataset': dataset, 'model': name,

                                'feature': feature, 'stratum': level,

                                'phishing_in_stratum': total,

                                'false_negatives': fn,

                                'correctly_detected_phishing': total - fn,

                                'false_negative_rate': rate,

                                'fnr_wilson95_lower': max(0., center-half),

                                'fnr_wilson95_upper': min(1., center+half),

                                'small_stratum_under_20': total < 20})

    prediction_table.to_csv(output / 'rq4_test_predictions.csv', index=False)

    overall_df = pd.DataFrame(overall)

    overall_df.to_csv(output / 'rq4_overall_false_negatives.csv', index=False)

    rates_df = pd.DataFrame(records)

    rates_df.to_csv(output / 'rq4_feature_false_negative_rates.csv', index=False)



    # Compare patterns across classifiers on exactly the same phishing URLs.

    pairwise = []

    names = list(missed_by_model)

    for i, left in enumerate(names):

        for right in names[i+1:]:

            both = int((missed_by_model[left] & missed_by_model[right]).sum())

            either = int((missed_by_model[left] | missed_by_model[right]).sum())

            pairwise.append({'dataset': dataset, 'model_a': left,

                             'model_b': right, 'both_missed': both,

                             'either_missed': either,

                             'missed_set_jaccard': both / either if either else np.nan})

    pd.DataFrame(pairwise).to_csv(output / 'rq4_shared_false_negatives.csv', index=False)



    # Ranked descriptive table: highest stratum FNR, restricted to >=20

    # phishing test cases, so a one-case stratum does not dominate the chart.

    eligible = rates_df.loc[~rates_df['small_stratum_under_20']].copy()

    if not eligible.empty:

        top = eligible.sort_values(['false_negative_rate', 'phishing_in_stratum'],

                                   ascending=[False, False]).head(20)

        top.to_csv(output / 'rq4_highest_fnr_strata.csv', index=False)

        # Plot only the most informative, high-sample-size strata for PhiUSIIL.

        if dataset == 'phiusiil':

            subset = eligible[eligible['feature'].isin([

                'url_length', 'hostname_length', 'digit_count',

                'hyphen_count', 'suspicious_word_count'])]

            if not subset.empty:

                subset = subset.copy()

                subset['category'] = subset['feature'] + ': ' + subset['stratum']

                pivot = subset.pivot_table(index='category', columns='model',

                                           values='false_negative_rate', aggfunc='first')

                if not pivot.empty:

                    fig, ax = plt.subplots(figsize=(12, max(5, len(pivot)*0.40)))

                    pivot.mul(100).plot(kind='barh', ax=ax, width=.82)

                    ax.set_xlabel('False-negative rate within phishing stratum (%)')

                    ax.set_ylabel('URL feature category')

                    ax.set_title('RQ4: Missed phishing by URL characteristics')

                    ax.grid(axis='x', alpha=.2)

                    fig.tight_layout()

                    fig.savefig(output / 'rq4_url_feature_fnr.png', dpi=180,

                                bbox_inches='tight')

                    plt.close(fig)

    print(overall_df.to_string(index=False))

    print('RQ4 outputs: rq4_feature_false_negative_rates.csv, '

          'rq4_test_predictions.csv, rq4_shared_false_negatives.csv')

    if dataset == 'websites':

        print('NOTE: Websites has coded features but no raw URLs. '

              'Interpret RQ4 results as coded-feature associations.')

    print('NOTE: Descriptive held-out associations, not causal effects. '

          'Feature bins are defined from development data.')
