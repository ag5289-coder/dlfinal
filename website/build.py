"""Build the static site and bundle only the files listed for public download."""
from pathlib import Path
from shutil import copy2
from zipfile import ZIP_DEFLATED, ZipFile

from figures import render

root = Path(__file__).resolve().parent.parent
source = root / "website"
output = source / "dist"
downloads = output / "downloads"
downloads.mkdir(parents=True, exist_ok=True)

for name in ("index.html", "style.css", "explore.js"):
    copy2(source / name, output / name)

files = (
    "README.md", "requirements.txt", "Humor Model.ipynb", "code/train.py",
    "code/pilot.py", "data/README.md", "data/demo-jokes.csv",
    "results/benchmark.csv", "results/paired-pilot.csv",
)
research = {
    "score_matched_tweets.py": "code/score_matched_tweets.py",
    "baselines_tuned.csv": "results/baselines_tuned.csv",
    "extras_main_5seeds.csv": "results/extras_A/extras_main_5seeds.csv",
    "twitter-matched-pairs.csv": "results/twitter-matched-pairs.csv",
    "twitter-matched-summary.csv": "results/twitter-matched-summary.csv",
}
# Prefer the repository's result files, with a local snapshot for older checkouts.
research_inputs = {
    name: root / destination if (root / destination).is_file() else source / "research" / name
    for name, destination in research.items()
}
render(root, output / "figures", research_inputs)

with ZipFile(downloads / "project.zip", "w", ZIP_DEFLATED) as bundle:
    for name in files:
        bundle.write(root / name, name)
    for name, destination in research.items():
        bundle.write(research_inputs[name], destination)

for name in ("code/train.py", "Humor Model.ipynb", "results/benchmark.csv", "results/paired-pilot.csv"):
    copy2(root / name, downloads / Path(name).name)

for name, path in research_inputs.items():
    copy2(path, downloads / name)

print(f"Built {output}")
