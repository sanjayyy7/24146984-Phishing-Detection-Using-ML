"""Model setup."""
from __future__ import annotations
from settings import DecisionTreeClassifier, GridSearchCV, LogisticRegression, RandomForestClassifier, SEED, StandardScaler, StratifiedGroupKFold, StratifiedKFold, XGBClassifier, clone, make_pipeline, pd



def models() -> dict:

    return {

        'Logistic Regression': make_pipeline(

            StandardScaler(), LogisticRegression(max_iter=1500, random_state=SEED)),

        'Decision Tree': DecisionTreeClassifier(

            max_depth=12, min_samples_leaf=3, random_state=SEED),

        'Random Forest': RandomForestClassifier(

            n_estimators=100, min_samples_leaf=2, n_jobs=-1, random_state=SEED),

        'XGBoost': XGBClassifier(

            n_estimators=120, max_depth=5, learning_rate=0.1,

            subsample=0.9, colsample_bytree=0.9, n_jobs=4,

            eval_metric='logloss', random_state=SEED),

    }


def tuning_grids():

    return {

        'Logistic Regression': {'logisticregression__C': [0.1, 1.0]},

        'Decision Tree': {'max_depth': [8, 12], 'min_samples_leaf': [3, 5]},

        'Random Forest': {'max_depth': [12, None], 'min_samples_leaf': [2]},

        'XGBoost': {'max_depth': [3, 5], 'learning_rate': [0.1]},

    }


def tune_models(X_dev, y_dev, groups, output):

    cv = (StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)

          if groups is not None else StratifiedKFold(n_splits=3, shuffle=True,

                                                     random_state=SEED))

    chosen = {}

    rows = []

    for name, estimator in models().items():

        print(f'  Tuning {name} (3-fold CV)...')

        search = GridSearchCV(estimator, tuning_grids()[name], scoring='f1',

                              cv=cv, n_jobs=1, refit=False, error_score='raise')

        if groups is not None:

            search.fit(X_dev, y_dev, groups=groups)

        else:

            search.fit(X_dev, y_dev)

        best = clone(estimator).set_params(**search.best_params_)

        chosen[name] = best

        rows.append({'model': name, 'best_params': str(search.best_params_),

                     'tuning_cv_f1': search.best_score_, 'tuning_folds': 3})

    pd.DataFrame(rows).to_csv(output / 'hyperparameter_tuning.csv', index=False)

    return chosen
