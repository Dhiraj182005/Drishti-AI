# Currency model results

Test set: 581 images (original photos never seen in training).

**Top-1 accuracy: 97.8%**  ·  median CPU time per image: 43 ms

## Per note

```
              precision    recall  f1-score   support

          10      0.973     0.973     0.973        75
          20      0.987     1.000     0.993        75
          50      0.990     0.981     0.985       103
         100      0.972     0.963     0.968       109
         200      0.975     0.975     0.975        81
         500      0.941     0.985     0.962        65
        2000      1.000     0.973     0.986        73

    accuracy                          0.978       581
   macro avg      0.977     0.979     0.978       581
weighted avg      0.978     0.978     0.978       581

```

## Confusion matrix (rows = true note, columns = predicted)

| true \ pred | ₹10 | ₹20 | ₹50 | ₹100 | ₹200 | ₹500 | ₹2000 |
|---|---|---|---|---|---|---|---|
| ₹10 | 73 | 1 | 0 | 0 | 1 | 0 | 0 |
| ₹20 | 0 | 75 | 0 | 0 | 0 | 0 | 0 |
| ₹50 | 1 | 0 | 101 | 1 | 0 | 0 | 0 |
| ₹100 | 0 | 0 | 1 | 105 | 0 | 3 | 0 |
| ₹200 | 0 | 0 | 0 | 1 | 79 | 1 | 0 |
| ₹500 | 0 | 0 | 0 | 1 | 0 | 64 | 0 |
| ₹2000 | 1 | 0 | 0 | 0 | 1 | 0 | 71 |

## Confidence threshold

Below the threshold the app says "I'm not sure" instead of naming a note.

| Threshold | Answers given | Accuracy of given answers |
|---|---|---|
| 0.0 | 100.0% | 97.8% |
| 0.5 | 99.0% | 98.1% |
| 0.6 | 98.1% | 98.4% |
| 0.7 | 97.2% | 98.4% |
| 0.8 | 95.0% | 99.1% |
| 0.9 | 94.1% | 99.3% |

Dataset: Veeramsetty, Singal & Badal (2020), *Indian Currency Dataset*, Mendeley Data, https://doi.org/10.17632/48ympv8jjf.1 (CC BY 4.0).