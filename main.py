"""Main."""
from __future__ import annotations
from settings import PHI_MAX_ROWS, RESULTS_DIR, SEED, argparse, np, pd, train_test_split
from data_preparation import locate_file, load_phiusiil, load_phishing_websites, group_split, software_provenance
from model_setup import tune_models
from rq1_training_size import rq1
from rq2_class_imbalance import rq2
from rq3_cross_validation import rq3
from rq4_missed_phishing import rq4_false_negative_features
from final_evaluation import final_evaluation, cross_dataset_summary
from supplementary import supplementary_threshold_analysis


# Load and split one dataset, tune models, then run the experiments in order.
def run_one(dataset: str):

    output = RESULTS_DIR / dataset

    output.mkdir(parents=True, exist_ok=True)

    print(f'\n{"=" * 65}\nDataset: {dataset}\n{"=" * 65}')

    if dataset == 'phiusiil':

        X, y, groups, reg_domains = load_phiusiil()

    else:

        X, y, groups, reg_domains = load_phishing_websites()

    if y.nunique() != 2:

        raise ValueError('Dataset must contain both phishing and legitimate examples.')

    if groups is not None:

        dev_idx, test_idx = group_split(X, y, groups, .20, SEED)

        X_dev = X.iloc[dev_idx].reset_index(drop=True)

        X_test = X.iloc[test_idx].reset_index(drop=True)

        y_dev = y.iloc[dev_idx].reset_index(drop=True)

        y_test = y.iloc[test_idx].reset_index(drop=True)

        g_dev = groups.iloc[dev_idx].reset_index(drop=True)

        r_dev = reg_domains.iloc[dev_idx].reset_index(drop=True)

        r_test = reg_domains.iloc[test_idx].reset_index(drop=True)

        train_idx, val_idx = group_split(X_dev, y_dev, g_dev, .20, SEED + 1)

        overlap = len(set(g_dev.iloc[train_idx]) & set(g_dev.iloc[val_idx]))

        assert overlap == 0

        assert not (set(g_dev) & set(groups.iloc[test_idx]))

        shared_domains = len(set(r_dev) & set(r_test))

        split_type = 'hostname-group-disjoint (not registered-domain-disjoint)'

    else:

        dev_idx, test_idx = train_test_split(np.arange(len(y)), test_size=.20,

                                             stratify=y, random_state=SEED)

        X_dev = X.iloc[dev_idx].reset_index(drop=True)

        X_test = X.iloc[test_idx].reset_index(drop=True)

        y_dev = y.iloc[dev_idx].reset_index(drop=True)

        y_test = y.iloc[test_idx].reset_index(drop=True)

        g_dev = None

        r_dev = r_test = None

        train_idx, val_idx = train_test_split(np.arange(len(y_dev)), test_size=.20,

                                             stratify=y_dev, random_state=SEED)

        shared_domains = 0

        split_type = 'stratified row-level (dataset has no URL/domain identifiers)'

    X_train = X_dev.iloc[train_idx].reset_index(drop=True)

    X_val = X_dev.iloc[val_idx].reset_index(drop=True)

    y_train = y_dev.iloc[train_idx].reset_index(drop=True)

    y_val = y_dev.iloc[val_idx].reset_index(drop=True)

    g_train = g_dev.iloc[train_idx].reset_index(drop=True) if g_dev is not None else None



    # Diagnostic only: shared feature vectors between development and test.

    # This does not use test labels and does not change the existing split.

    if dataset == 'websites':

        dev_patterns = pd.util.hash_pandas_object(X_dev, index=False)

        test_patterns = pd.util.hash_pandas_object(X_test, index=False)

        repeated_test_rows = int(test_patterns.isin(set(dev_patterns)).sum())

        pd.DataFrame([{'test_rows_with_feature_vector_seen_in_development': repeated_test_rows,

                       'test_rows': len(X_test),

                       'fraction': repeated_test_rows / len(X_test)}]).to_csv(

            output / 'websites_feature_vector_overlap_diagnostic.csv', index=False)

        print(f'Websites repeated feature vectors in held-out test: '

              f'{repeated_test_rows}/{len(X_test)}')



    print(f'Loaded {len(y):,} rows; {X.shape[1]} features; '

          f'phishing={int(y.sum()):,}; legitimate={int((1-y).sum()):,}')

    print(f'Split: {split_type}; development={len(y_dev)}, test={len(y_test)}')

    print(f'Registered domains shared between train/dev and test: {shared_domains}')



    summary_row = {

        'dataset': dataset,

        'source_file': str(locate_file(dataset)),

        'rows': len(y),

        'features': X.shape[1],

        'phishing': int(y.sum()),

        'legitimate': int((1-y).sum()),

        'split_type': split_type,

        'development_rows': len(y_dev),

        'test_rows': len(y_test),

        'rq_train_rows': len(y_train),

        'rq_validation_rows': len(y_val),

        'phiusiil_row_cap': str(PHI_MAX_ROWS) if dataset == 'phiusiil' else 'not applicable',

        'shared_registered_domains_train_test': shared_domains,

        'seed': SEED,

    }

    summary_row.update(software_provenance())

    pd.DataFrame([summary_row]).to_csv(output / 'dataset_summary.csv', index=False)



    print('Hyperparameter tuning (RQ training partition only; no validation/test labels)...')

    selected_models = tune_models(X_train, y_train, g_train, output)

    rq1(X_train, y_train, X_val, y_val, output, selected_models, g_train=g_train)

    rq2(X_train, y_train, X_val, y_val, output, selected_models)

    rq3(X_dev, y_dev, output, selected_models, g_dev)

    final_evaluation(X_dev, y_dev, X_test, y_test, X_train, y_train, X_val, y_val, dataset, output, selected_models)

    rq4_false_negative_features(X_dev, y_dev, X_test, y_test,

                                dataset, output, selected_models)

    supplementary_threshold_analysis(X_train, y_train, X_val, y_val, X_dev, y_dev, X_test, y_test, output,

        selected_models)

    print(f'Completed {dataset}. Saved outputs to {output}')


def main():

    parser = argparse.ArgumentParser(

        description='Run RQ1-RQ4 plus supplementary threshold analysis.')

    parser.add_argument('--dataset', choices=['both', 'phiusiil', 'websites'],

                        default='both', help='Which UCI dataset to evaluate.')

    args = parser.parse_args()

    datasets = ['phiusiil', 'websites'] if args.dataset == 'both' else [args.dataset]

    for dataset in datasets:

        run_one(dataset)

    cross_dataset_summary()

    print('\nALL REQUESTED EXPERIMENTS COMPLETED. '

          'See results/ for outputs.')

if __name__ == "__main__":
    main()
