import argparse
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import joblib
import os

FEATURES = ["changed_ratio","diff_mean","diff_std","flow_mean","flow_p95","bbox_count","bbox_area_sum","bbox_area_max"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="Path to dataset CSV")
    ap.add_argument("--model_path", default="models/model.pkl", help="Where to save the trained model")
    ap.add_argument("--test_size", type=float, default=0.2)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    X = df[FEATURES].values
    y = df["label"].values

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=args.test_size, random_state=42, stratify=y)
    clf = RandomForestClassifier(n_estimators=120, max_depth=8, random_state=42, n_jobs=-1)
    clf.fit(Xtr, ytr)

    ypred = clf.predict(Xte)
    print("Accuracy:", accuracy_score(yte, ypred))
    print(classification_report(yte, ypred, digits=3))

    os.makedirs(os.path.dirname(args.model_path), exist_ok=True)
    joblib.dump(clf, args.model_path)
    print("[OK] Saved:", args.model_path)

if __name__ == "__main__":
    main()
