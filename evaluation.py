"""Evaluation."""
from __future__ import annotations
from settings import Path, accuracy_score, clone, confusion_matrix, f1_score, matplotlib, pd, plt, precision_score, recall_score, time



def scores(y_true, pred) -> dict:

    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()

    return {

        'precision': precision_score(y_true, pred, pos_label=1, zero_division=0),

        'recall': recall_score(y_true, pred, pos_label=1, zero_division=0),

        'f1': f1_score(y_true, pred, pos_label=1, zero_division=0),

        'accuracy': accuracy_score(y_true, pred),

        'false_positive_rate': fp / (fp + tn) if fp + tn else 0.0,

        'false_negative_rate': fn / (fn + tp) if fn + tp else 0.0,

        'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp),

    }


def evaluate(estimator, X_train, y_train, X_eval, y_eval) -> dict:

    model = clone(estimator)

    start = time.perf_counter()

    model.fit(X_train, y_train)

    seconds = time.perf_counter() - start

    return {'train_seconds': seconds, **scores(y_eval, model.predict(X_eval))}


def save_plot(df: pd.DataFrame, x: str, y: str, title: str, destination: Path):

    fig, ax = plt.subplots(figsize=(9, 5.4))

    palette = {'Logistic Regression': '#2563eb', 'Decision Tree': '#d97706',

               'Random Forest': '#059669', 'XGBoost': '#7c3aed'}

    for name, part in df.groupby('model'):

        part = part.sort_values(x)

        vals = part[y].to_numpy(dtype=float)

        is_rate = y in ('recall', 'precision', 'f1', 'false_positive_rate')

        ax.plot(part[x], vals * (100 if is_rate else 1), marker='o', linewidth=2,

                markersize=5, label=name, color=palette.get(name))

    labels = {'train_fraction': 'Fraction of available training data',

              'phishing_fraction': 'Phishing proportion in training sample',

              'fold': 'Cross-validation fold', 'threshold': 'Decision threshold',

              'recall': 'Phishing recall (%)', 'f1': 'F1-score (%)',

              'false_positive_rate': 'False-positive rate (%)',

              'train_seconds': 'Training time (seconds)'}

    ax.set_xlabel(labels.get(x, x.replace('_', ' ').title()))

    ax.set_ylabel(labels.get(y, y.replace('_', ' ').title()))

    ax.set_title(title, fontweight='bold', pad=12)

    if x in ('train_fraction', 'phishing_fraction', 'threshold'):

        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(xmax=1.0))

    if y in ('recall', 'f1', 'false_positive_rate'):

        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(xmax=100))

    if x == 'fold':

        ax.set_xticks([1, 2, 3, 4, 5])

    ax.grid(alpha=0.22)

    ax.legend(fontsize=9, loc='best', frameon=True)

    fig.tight_layout()

    fig.savefig(destination, dpi=200, bbox_inches='tight')

    plt.close(fig)


def save_confusion_matrix(y_true, y_pred, title: str, destination: Path):

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    fig, ax = plt.subplots(figsize=(6.5, 5.5))

    image = ax.imshow(cm, cmap='Blues')

    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label='Number of websites')

    ax.set_xticks([0, 1], labels=['Legitimate', 'Phishing'])

    ax.set_yticks([0, 1], labels=['Legitimate', 'Phishing'])

    ax.set_xlabel('Predicted class')

    ax.set_ylabel('Actual class')

    ax.set_title(title, fontweight='bold', pad=12)

    for i in range(2):

        for j in range(2):

            value = int(cm[i, j])

            ax.text(j, i, f'{value:,}', ha='center', va='center', fontsize=15,

                    color='white' if value > cm.max() / 2 else 'black', fontweight='bold')

    fig.tight_layout()

    fig.savefig(destination, dpi=200, bbox_inches='tight')

    plt.close(fig)
