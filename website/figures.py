"""Render project results and code excerpts as static SVG figures."""
import csv
from html import escape
from statistics import mean


def svg(path, width, height, body):
    path.write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'font-family="system-ui, sans-serif">{body}</svg>\n',
        encoding="utf-8",
    )


def label(x, y, text, color="#192b28", size=15, extra=""):
    return f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" {extra}>{escape(text)}</text>'


def line(x1, y1, x2, y2, color, extra=""):
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" {extra}/>'


def rectangle(x, y, width, height, fill, radius=0):
    return f'<rect x="{x}" y="{y}" width="{width}" height="{height}" rx="{radius}" fill="{fill}"/>'


def rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def axis(start, width, top, bottom):
    marks = []
    for index in range(6):
        x = start + width * index / 5
        marks.append(line(x, top, x, bottom, "#dfe7e0"))
        marks.append(label(x, bottom + 23, f"{index / 5:.1f}", extra='text-anchor="middle"'))
    return marks


def benchmark(root, output, research):
    start, width = 210, 490
    body = axis(start, width, 40, 297)
    original = {row["model"]: float(row["humor_f1"]) for row in rows(root / "results/benchmark.csv")}
    tuned = next(row for row in rows(research["baselines_tuned.csv"])
                 if row["model"] == "naive_bayes_dev_tuned")
    transformer = rows(research["extras_main_5seeds.csv"])
    models = [
        ("Majority baseline", original["majority"]),
        ("Default Naive Bayes", original["naive_bayes"]),
        ("Tuned Naive Bayes", float(tuned["test_humor_f1"])),
        ("DistilBERT LoRA", mean(float(r["humor_f1"]) for r in transformer if r["method"] == "lora")),
        ("DistilBERT full", mean(float(r["humor_f1"]) for r in transformer if r["method"] == "full")),
    ]
    for index, (name, score) in enumerate(models):
        y = 54 + index * 47
        body.append(label(14, y + 18, name))
        body.append(rectangle(start, y, width * score, 25, "#2c6553", 3))
        body.append(label(start + width * score + 10, y + 18, f"{score:.3f}", size=14))
    reference = start + width * .884
    body.append(line(reference, 40, reference, 282, "#8364a9", 'stroke-width="2" stroke-dasharray="5 4"'))
    body.append(label(reference, 27, "Paper baseline 0.884", "#654784", 14, 'text-anchor="middle"'))
    svg(output / "benchmark.svg", 760, 348, "".join(body))


def pilot(root, output):
    start, width = 210, 490
    body = axis(start, width, 37, 264)
    cutoff = start + width * .5
    body.append(line(cutoff, 37, cutoff, 264, "#8364a9", 'stroke-width="2" stroke-dasharray="5 4"'))
    body.append(label(cutoff, 24, "0.50 cutoff", "#654784", 14, 'text-anchor="middle"'))
    for index, row in enumerate(rows(root / "results/paired-pilot.csv")):
        y = 65 + index * 42
        comparison = start + width * float(row["comparison_score"])
        joke = start + width * float(row["joke_score"])
        body.append(label(14, y + 5, row["topic"]))
        body.append(line(comparison, y, joke, y, "#a5b9ae", 'stroke-width="3"'))
        body.append(rectangle(comparison - 6, y - 6, 12, 12, "#8061a6", 1))
        body.append(f'<circle cx="{joke}" cy="{y}" r="7" fill="#2c6553"/>')
    svg(output / "pilot.svg", 760, 318, "".join(body))


def code_card(output, filename, title, excerpt, height):
    body = [
        rectangle(0, 0, 900, height, "#182925", 9),
        rectangle(0, 0, 900, 42, "#263d36", 9),
        rectangle(0, 33, 900, 9, "#263d36"),
        label(22, 28, title, "#f2f8f1", 16),
    ]
    for index, text in enumerate(excerpt.splitlines()):
        y = 72 + index * 22
        body.append(label(22, y, str(index + 1), "#aac6b8", 14))
        body.append(label(55, y, text, "#f2f8f1", 16, 'font-family="monospace" xml:space="preserve"'))
    svg(output / filename, 900, height, "".join(body))


def render(root, output, research):
    output.mkdir(parents=True, exist_ok=True)
    benchmark(root, output, research)
    pilot(root, output)
    training = (root / "code/train.py").read_text(encoding="utf-8")
    excerpt = training[training.index("    models = {"):training.index("    args.output.mkdir")]
    code_card(output, "training.svg", "code/train.py · model setup", excerpt.strip("\n"), 320)
    code_card(output, "model.svg", "Local inspection · tfidf_logistic.joblib", """Pipeline
  TfidfVectorizer(min_df=2, ngram_range=(1, 2), sublinear_tf=True)
  LogisticRegression(max_iter=1000, random_state=42)
  Solver: lbfgs   |   C: 1.0   |   Regularization: L2

Vocabulary size: 23,073
Coefficient array shape: (1, 23073)
Classes: 0 = non-humorous, 1 = humorous""", 276)
    code_card(output, "scoring.svg", "Local inference · sample sentence", """text = "The grocery store closes at nine."
index = list(model.classes_).index(1)
score = model.predict_proba([text])[0, index]

Humor score: 0.647
Predicted label at 0.50: humorous""", 232)
