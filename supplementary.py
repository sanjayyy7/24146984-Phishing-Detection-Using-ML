"""Supplementary."""
from __future__ import annotations
from settings import Path, RQ4_MAX_VALIDATION_FPR, RQ4_THRESHOLDS, clone, np, pd, plt
from evaluation import scores, save_plot


def phishing_probabilities(fitted_model, X):

    if not hasattr(fitted_model, 'predict_proba'):

        raise TypeError('RQ4 requires classifiers that support predict_proba().')

    classes = list(fitted_model.classes_)

    if 1 not in classes:

        raise ValueError('Phishing-positive class 1 not found in model classes_.')

    return np.asarray(fitted_model.predict_proba(X)[:, classes.index(1)], dtype=float)


def threshold_metrics(y_true, probabilities, threshold):

    predicted = (probabilities >= threshold).astype(int)

    return scores(y_true, predicted)


def select_threshold(validation_rows):

    eligible = [r for r in validation_rows

                if r['false_positive_rate'] <= RQ4_MAX_VALIDATION_FPR]

    if eligible:

        chosen = sorted(eligible, key=lambda r: (-r['recall'], -r['f1'],

                                                  r['false_positive_rate'],

                                                  -r['threshold']))[0]

        rule = 'maximum_validation_recall_subject_to_fpr_at_most_0.05'

    else:

        chosen = sorted(validation_rows,

                        key=lambda r: (r['false_positive_rate'], -r['recall'],

                                       -r['f1'], -r['threshold']))[0]

        rule = 'fallback_lowest_validation_fpr_no_candidate_met_0.05'

    return chosen['threshold'], rule


def supplementary_threshold_analysis(X_train, y_train, X_val, y_val, X_dev, y_dev, X_test, y_test,

        output: Path, selected_models):

    print('\nSUPPLEMENTARY — Decision threshold: recall versus false-positive rate')

    validation_records = []

    selected_records = []

    test_records = []

    calibration_records = []

    for name, estimator in selected_models.items():

        val_model = clone(estimator)

        val_model.fit(X_train, y_train)

        val_probs = phishing_probabilities(val_model, X_val)

        candidate_rows = []

        for threshold in RQ4_THRESHOLDS:

            record = {'model': name, 'threshold': threshold,

                      **threshold_metrics(y_val, val_probs, threshold)}

            validation_records.append(record)

            candidate_rows.append(record)

        selected_threshold, rule = select_threshold(candidate_rows)

        selected_val = next(r for r in candidate_rows

                            if r['threshold'] == selected_threshold)

        selected_records.append({

            'model': name, 'selected_threshold': selected_threshold,

            'selection_rule': rule, 'max_validation_fpr': RQ4_MAX_VALIDATION_FPR,

            'validation_recall': selected_val['recall'],

            'validation_fpr': selected_val['false_positive_rate'],

            'validation_f1': selected_val['f1'],

        })

        # Evaluate on the untouched test set using the SAME training-fitted

        # model whose validation probabilities selected the threshold.

        # This avoids threshold transfer to a refitted model with potentially

        # different probability calibration.

        test_probs = phishing_probabilities(val_model, X_test)

        for threshold, label in ((0.50, 'default_0.50'),

                                 (selected_threshold, 'validation_selected')):

            test_records.append({

                'model': name, 'evaluation': label, 'threshold': threshold,

                'selection_rule': rule if label == 'validation_selected' else 'default',

                **threshold_metrics(y_test, test_probs, threshold),

            })



        # Retain the existing diagnostic CSV for compatibility. These rows

        # compare in-sample predictions from a separately refitted dev model;

        # they are NOT an independent validation or a calibration estimate.

        dev_model = clone(estimator)

        dev_model.fit(X_dev, y_dev)

        dev_fit_probs_on_val = phishing_probabilities(dev_model, X_val)

        for threshold, label in ((0.50, 'default_0.50'),

                                 (selected_threshold, 'validation_selected')):

            calibration_records.append({

                'model': name, 'evaluation': label, 'threshold': threshold,

                'diagnostic_type': 'in_sample_refit_comparison_not_independent',

                'train_fitted_validation_recall': threshold_metrics(

                    y_val, val_probs, threshold)['recall'],

                'train_fitted_validation_fpr': threshold_metrics(

                    y_val, val_probs, threshold)['false_positive_rate'],

                'dev_refitted_in_sample_recall': threshold_metrics(

                    y_val, dev_fit_probs_on_val, threshold)['recall'],

                'dev_refitted_in_sample_fpr': threshold_metrics(

                    y_val, dev_fit_probs_on_val, threshold)['false_positive_rate'],

            })

        print(f'  {name}: selected {selected_threshold:.2f} on validation; '

              f'validation recall={selected_val["recall"]:.3f}, '

              f'FPR={selected_val["false_positive_rate"]:.4f}')



    validation_df = pd.DataFrame(validation_records)

    validation_df.to_csv(output / 'supplementary_threshold_validation_thresholds.csv', index=False)

    pd.DataFrame(selected_records).to_csv(

        output / 'supplementary_threshold_selected_thresholds.csv', index=False)

    test_df = pd.DataFrame(test_records)

    test_df.to_csv(output / 'supplementary_threshold_heldout_test_comparison.csv', index=False)

    pd.DataFrame(calibration_records).to_csv(

        output / 'supplementary_threshold_calibration_drift.csv', index=False)



    save_plot(validation_df, 'threshold', 'recall',

              'Supplementary threshold: Validation phishing recall by threshold',

              output / 'supplementary_threshold_threshold_recall.png')

    save_plot(validation_df, 'threshold', 'false_positive_rate',

              'Supplementary threshold: Validation false-positive rate by threshold',

              output / 'supplementary_threshold_threshold_fpr.png')



    # Recall vs FPR trade-off plot

    plt.figure(figsize=(8, 6))

    for name, part in validation_df.groupby('model'):

        part = part.sort_values('threshold')

        plt.plot(part['false_positive_rate'], part['recall'], marker='o', label=name)

        for _, row in part.iterrows():

            plt.annotate(f'{row["threshold"]:.1f}',

                         (row['false_positive_rate'], row['recall']),

                         xytext=(3, 3), textcoords='offset points', fontsize=7)

    plt.xlabel('False-positive rate on validation data')

    plt.ylabel('Phishing recall on validation data')

    plt.title('Supplementary threshold: Recall / false-positive trade-off')

    plt.legend(fontsize=8)

    plt.grid(alpha=.25)

    plt.tight_layout()

    plt.savefig(output / 'supplementary_threshold_recall_vs_fpr.png', dpi=200, bbox_inches='tight')

    plt.close()



    fig, ax = plt.subplots(figsize=(10, 5.5))

    names = list(selected_models)

    x = np.arange(len(names))

    w = 0.35

    baseline = test_df[test_df['evaluation'] == 'default_0.50'].set_index('model')

    selected = test_df[test_df['evaluation'] == 'validation_selected'].set_index('model')

    ax.bar(x - w/2, [baseline.loc[n, 'recall'] * 100 for n in names], w,

           label='Default 0.50', color='#2563eb')

    ax.bar(x + w/2, [selected.loc[n, 'recall'] * 100 for n in names], w,

           label='Validation-selected', color='#059669')

    ax.set_xticks(x, names, rotation=12, ha='right')

    ax.set_ylabel('Held-out test phishing recall (%)')

    ax.set_title('Supplementary threshold: Default vs validation-selected threshold', fontweight='bold')

    ax.legend()

    ax.grid(axis='y', alpha=.2)

    fig.tight_layout()

    fig.savefig(output / 'supplementary_threshold_test_recall_comparison.png', dpi=200, bbox_inches='tight')

    plt.close(fig)

    print('\nSupplementary threshold final test comparison (0.50 versus validation-selected):')

    print(test_df[['model', 'evaluation', 'threshold', 'recall',

                   'false_positive_rate', 'f1', 'fn', 'fp']].to_string(index=False))
