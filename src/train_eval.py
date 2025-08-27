import argparse, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from feature_selection import select_kbest, select_rfe, select_model_importance

def encode_target(y: pd.Series) -> tuple[np.ndarray, dict]:
    cats = y.astype('category').cat
    return cats.codes.values, dict(enumerate(cats.categories))

def plot_confusion(cm: np.ndarray, labels: list[str], out_path: Path):
    fig = plt.figure()
    plt.imshow(cm, interpolation='nearest')
    plt.title('Matriz de confusión')
    plt.colorbar()
    tick_marks = np.arange(len(labels))
    plt.xticks(tick_marks, labels, rotation=45)
    plt.yticks(tick_marks, labels)
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], 'd'),
                     horizontalalignment="center",
                     color="white" if cm[i, j] > thresh else "black")
    plt.ylabel('Real')
    plt.xlabel('Predicho')
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=str, required=True, help='Ruta a CSV de datos')
    ap.add_argument('--model', type=str, default='random_forest', choices=['random_forest','logistic'])
    ap.add_argument('--test-size', type=float, default=0.3)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--fs-method', type=str, default=None, choices=[None, 'kbest', 'rfe', 'model_importance'])
    ap.add_argument('--k', type=int, default=3, help='# de características a seleccionar')
    ap.add_argument('--rfe-estimator', type=str, default='logistic', choices=['logistic','rf'])
    ap.add_argument('--save-prefix', type=str, default='outputs/run')
    args = ap.parse_args()

    df = pd.read_csv(args.data)
    X = df.drop('Rock_Type', axis=1)
    y = df['Rock_Type']
    y_enc, mapping = encode_target(y)

    selected_names = list(X.columns)
    if args.fs_method is not None:
        if args.fs_method == 'kbest':
            res = select_kbest(X, y_enc, args.k)
        elif args.fs_method == 'rfe':
            res = select_rfe(X, y_enc, args.k, estimator=args.rfe_estimator)
        else:
            res = select_model_importance(X, y_enc, args.k)
        X = pd.DataFrame(res.X_sel, columns=res.selected_names)
        selected_names = res.selected_names

    X_train, X_test, y_train, y_test = train_test_split(X, y_enc, test_size=args.test_size, random_state=args.seed, stratify=y_enc)

    if args.model == 'random_forest':
        clf = RandomForestClassifier(random_state=args.seed)
    else:
        clf = LogisticRegression(max_iter=1000)

    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    if hasattr(clf, "predict_proba"):
        proba = clf.predict_proba(X_test)
        auc_ovr = roc_auc_score(y_test, proba, multi_class='ovr')
    else:
        from sklearn.preprocessing import label_binarize
        scores = clf.decision_function(X_test)
        y_bin = label_binarize(y_test, classes=np.unique(y_enc))
        auc_ovr = roc_auc_score(y_bin, scores, multi_class='ovr')

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "recall_weighted": float(recall_score(y_test, y_pred, average='weighted')),
        "f1_weighted": float(f1_score(y_test, y_pred, average='weighted')),
        "auc_ovr": float(auc_ovr),
        "selected_features": selected_names,
        "class_mapping": mapping
    }

    save_prefix = Path(args.save_prefix)
    save_prefix.parent.mkdir(parents=True, exist_ok=True)
    (save_prefix.parent / 'artifacts.txt').write_text('Resultados generados con train_eval.py\n')

    with open(f"{save_prefix}_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    cm = confusion_matrix(y_test, y_pred)
    labels = [mapping[i] for i in range(len(mapping))]
    plot_confusion(cm, labels, Path(f"{save_prefix}_confusion_matrix.png"))

    if hasattr(clf, "feature_importances_"):
        fim = {name: float(val) for name, val in zip(X.columns, clf.feature_importances_)}
        with open(f"{save_prefix}_feature_importances.json", "w") as f:
            json.dump(fim, f, indent=2, ensure_ascii=False)

    print("Guardado:")
    print(f"- {save_prefix}_metrics.json")
    print(f"- {save_prefix}_confusion_matrix.png")
    if hasattr(clf, "feature_importances_"):
        print(f"- {save_prefix}_feature_importances.json")

if __name__ == "__main__":
    main()
