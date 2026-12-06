# Digit Review

A Python machine learning project that classifies handwritten digits and shows exactly which examples the model gets wrong. The generated HTML report includes a confusion matrix and a gallery of every misclassified image with its actual and predicted label.

## Run locally

Use Python 3.11 or later. From this directory:

```bash
python -m pip install -r requirements.txt
python evaluate.py
```

Open **report.html** in a browser. The dataset ships with scikit-learn. Report generation runs locally without an API key.

## Experiment

The scikit-learn digits dataset contains 1,797 grayscale images, each represented by 64 pixel intensities from 0 to 16. A stratified split reserves 25% of the data for evaluation (seed 42). A majority-class baseline and an RBF support vector classifier train on the same 1,347 examples.

| Held-out measure | Result |
| --- | ---: |
| Majority-class accuracy | 10.2% |
| SVM accuracy | 99.1% (446/450) |
| SVM macro F1 | 0.991 |
| Misclassified images | 4 |

Macro F1 gives each digit equal weight. To investigate an error, find an off-diagonal count in the matrix and inspect the corresponding actual/predicted pair in the gallery. Results describe one fixed split of small, centered images. Performance on phone photos or handwriting from new sources requires separate evaluation.
