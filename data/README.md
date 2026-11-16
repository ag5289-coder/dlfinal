# Data

Download the official HaHackathon ZIP from the [University of Edinburgh SMASH Research Group](https://smash.inf.ed.ac.uk/resources/). Extract the three CSVs directly into `data/raw/`. The benchmark uses `train.csv` and `test.csv`, with `text` as input and `is_humor` as the binary target. The transformer notebook (`code/finetune_transformer.ipynb`) also uses `dev.csv` to pick the best training epoch, so the test set is only scored once per run.

`demo-jokes.csv` contains one batch of five campus one-liners drafted by the assistant to check the ballot workflow. Use fresh prompts and joke batches for the human evaluation.
