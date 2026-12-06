"""Evaluate digit recognition and export an HTML review of held-out errors."""
from pathlib import Path

from sklearn.datasets import load_digits
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC


def pixel_grid(pixels):
    cells = []
    for intensity in pixels:
        shade = round(255 * intensity / 16)
        cells.append(f'<i style="background:rgb({shade},{shade},{shade})"></i>')
    return '<div class="pixels">' + ''.join(cells) + '</div>'


def main():
    features, labels = load_digits(return_X_y=True)
    train, test, y_train, y_test = train_test_split(
        features, labels, test_size=0.25, random_state=42, stratify=labels
    )
    baseline = DummyClassifier(strategy="most_frequent").fit(train, y_train)
    model = SVC().fit(train, y_train)
    predictions = model.predict(test)
    summary = (
        f"{len(test)} held-out samples | "
        f"Baseline accuracy {baseline.score(test, y_test):.1%} | "
        f"SVM accuracy {accuracy_score(y_test, predictions):.1%} | "
        f"Macro F1 {f1_score(y_test, predictions, average='macro'):.3f}"
    )
    matrix = confusion_matrix(y_test, predictions, labels=range(10))
    rows = []
    for digit, counts in enumerate(matrix):
        cells = ''.join(f'<td>{count}</td>' for count in counts)
        rows.append(f'<tr><th scope="row">{digit}</th>{cells}</tr>')
    headers = ''.join(f'<th>{digit}</th>' for digit in range(10))
    errors = []
    for pixels, actual, predicted in zip(test, y_test, predictions):
        if actual != predicted:
            errors.append(f'<figure>{pixel_grid(pixels)}<figcaption>Actual {actual}'
                          f' · Predicted {predicted}</figcaption></figure>')
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Digit Review</title>
<style>body{{font:16px system-ui;max-width:850px;margin:auto;padding:18px;color:#18243a}}
table{{border-collapse:collapse}}th,td{{padding:.28em;text-align:center;border:1px solid #ccc}}
section{{display:flex;flex-wrap:wrap;gap:16px}}figure{{margin:0}}.pixels{{display:grid;
grid-template-columns:repeat(8,12px);width:96px}}i{{height:12px}}</style>
<h1>Digit Review</h1><p>{summary}</p><h2>Confusion matrix</h2>
<table><caption>Rows show actual digits. Columns show predictions.</caption>
<tr><th>Digit</th>{headers}</tr>{''.join(rows)}</table>
<h2>Misclassified samples ({len(errors)})</h2><section>{''.join(errors)}</section></html>"""
    Path("report.html").write_text(html, encoding="utf-8")
    print(summary)
    print(f"{len(errors)} errors saved to report.html")


if __name__ == "__main__":
    main()
