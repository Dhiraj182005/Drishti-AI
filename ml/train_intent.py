"""Train the intent classifier and report how well it works.

Usage:
    python -m ml.train_intent                 # train, evaluate, save to models/intent_classifier.joblib
    python -m ml.train_intent --compare       # also compare against the keyword rules alone

Model: TF-IDF on character n-grams (2-5 chars, within word boundaries) + Logistic Regression.
Character n-grams cope well with speech-recognition errors ("drishti" -> "dristi", "rupee" -> "rupay").
"""

import argparse
import sys
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline

from app.config import get_settings
from app.core.intent_router import IntentRouter, normalize, route_by_rules
from ml.intent_data import TEST, build_train


def build_model() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=1)),
        ("clf", LogisticRegression(max_iter=2000, C=5.0, class_weight="balanced")),
    ])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=Path(get_settings().intent_model))
    parser.add_argument("--compare", action="store_true", help="also score the keyword rules alone")
    args = parser.parse_args()

    train = build_train()
    x_train = [normalize(t) for t, _ in train]
    y_train = [label for _, label in train]
    x_test = [normalize(t) for t, _ in TEST]
    y_test = [label for _, label in TEST]
    print(f"Training examples: {len(train)} | test examples (hand-written): {len(TEST)}\n")

    model = build_model().fit(x_train, y_train)
    predictions = model.predict(x_test)

    labels = sorted(set(y_train))
    print(classification_report(y_test, predictions, labels=labels, zero_division=0))
    print("Confusion matrix (rows = true, columns = predicted):")
    print("".ljust(16) + "".join(name[:10].rjust(11) for name in labels))
    for name, row in zip(labels, confusion_matrix(y_test, predictions, labels=labels)):
        print(name[:15].ljust(16) + "".join(str(v).rjust(11) for v in row))

    mistakes = [(t, y, p) for t, y, p in zip(x_test, y_test, predictions) if y != p]
    if mistakes:
        print("\nMistakes:")
        for text, true, pred in mistakes:
            print(f"  '{text}'  true={true}  predicted={pred}")

    model_acc = accuracy_score(y_test, predictions)
    print(f"\nModel accuracy on test set: {model_acc:.1%}")

    if args.compare:
        rule_preds = [(r.intent.value if (r := route_by_rules(t)) else "ask_question") for t in x_test]
        print(f"Keyword rules alone:        {accuracy_score(y_test, rule_preds):.1%}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.output)

    # The number that matters: the router the app actually uses (rules first, then this model).
    router = IntentRouter(str(args.output))
    router_preds = [router.route(t).intent.value for t in x_test]
    print(f"App router (rules + model): {accuracy_score(y_test, router_preds):.1%}")
    print(f"\nSaved to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
