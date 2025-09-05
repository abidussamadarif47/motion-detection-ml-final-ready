import argparse
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import joblib

FEATURES = ["changed_ratio","diff_mean","diff_std","flow_mean","flow_p95","bbox_count","bbox_area_sum","bbox_area_max"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--model_path", required=True)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    X = df[FEATURES].values
    y = df["label"].values

    clf = joblib.load(args.model_path)
    yhat = clf.predict(X)
    yproba = clf.predict_proba(X)[:,1]

    print(confusion_matrix(y, yhat))
    print(classification_report(y, yhat, digits=3))
    try:
        print("ROC-AUC:", roc_auc_score(y, yproba))
    except Exception as e:
        print("ROC-AUC unavailable:", e)

if __name__ == "__main__":
    main()
