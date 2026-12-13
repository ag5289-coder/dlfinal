# Can a model tell a joke from an ordinary sentence?

[Open the project website](https://dist-ashy-rho-puysblp9vs.vercel.app)

We trained classical text models and fine-tuned a small transformer to predict whether a short text is humorous. The main question is whether fine-tuning a pretrained transformer beats well-tuned bag-of-words baselines, and how much of that gain is real. We also ran a few exploratory checks on what the models are using (see [What the models learn](#what-the-models-learn-exploratory)). These checks are descriptive and are not confirmatory tests.

## About the data

We use the HaHackathon data ([Meaney et al., SemEval-2021 Task 7](https://aclanthology.org/2021.semeval-1.9.pdf)), subtask 1a: given a short English text, predict whether it is humorous. Counts and lengths below are computed from the three CSV files by [code/dataset_stats.py](code/dataset_stats.py) (tables in [results/analysis](results/analysis/), prefixed `dataset_`). Facts about how the data was collected and labeled are from Section 3 of the task paper.

**Size and balance.** 10,000 texts split 80/10/10 (the paper's split):

| Split | Texts | Humorous | Not humorous | Humorous share |
| --- | ---: | ---: | ---: | ---: |
| Train | 8,000 | 4,932 | 3,068 | 61.6% |
| Dev | 1,000 | 632 | 368 | 63.2% |
| Test | 1,000 | 615 | 385 | 61.5% |
| All | 10,000 | 6,179 | 3,821 | 61.8% |

Always guessing "humorous" therefore scores 61.5% on the test set. There are no empty or duplicate texts, and no test text appears in the training set.

**Length.** The texts are short, about 20 words:

| | Humorous | Not humorous |
| --- | ---: | ---: |
| Words per text, mean (SD) | 20.2 (8.6) | 22.3 (11.4) |
| Words, median | 19 | 20 |
| Words, shortest to longest | 2 to 58 | 1 to 63 |
| Words, 90th percentile | 31 | 41 |
| Characters, median | 100 | 115 |

The longest text has 63 words, so our 64-token limit cuts almost nothing. Non-humorous texts have a second group of longer texts at about 40 to 55 words ([histogram](results/analysis/dataset_length_hist.png)), which is why a length-only model beats the majority baseline.

**Where the texts come from (not all are tweets).** According to the task paper, about 80% of the data is tweets and about 20% comes from the Kaggle Short Jokes collection (jokes from the /r/jokes and /r/cleanjokes subreddits). The tweets were collected from chosen accounts: accounts that post almost only jokes (for example `@humurous1liners`, `@conanobrien`) for the humorous side, and celebrity, organization (for example `@BlkMentalHealth`), trivia (`@UberFacts`) and movie-quote accounts for the non-humorous side. The authors avoided news accounts, removed retweets and texts with links, dropped tweets about US politics, the pandemic and TV characters, and removed or split hashtags such as #joke. Our counts agree: no text has a hashtag, retweet marker or link. The files have no column saying which source a text came from. The paper does not give the share of Kaggle jokes among the humorous texts, and it reports that the Kaggle texts are nearly always judged humorous, so we estimate (not from the paper) that the non-humorous texts are almost all tweets and the humorous texts are a mix of joke-account tweets and Kaggle jokes.

**How the labels were made.** Each text was rated by 20 annotators (five from each of four age groups; US-based native English speakers recruited on Prolific). A text is labeled humorous if the majority of the 20 said it was **intended to be humorous**, which asks about the genre of the text, not how funny it is; ties went to humorous. Annotators who were not following the instructions were replaced. Agreement among annotators (Krippendorff's alpha) was 0.74 for this label, 0.52 for offense ratings and only 0.12 for humor ratings, so the funniness ratings are very noisy.

**Ratings and style differences between the classes.**

| | Humorous | Not humorous |
| --- | ---: | ---: |
| Has a humor rating (mean 2.25 on a 0.1 to 4.0 scale) | all | none |
| Marked controversial (humor ratings vary more than the median) | 49% | not defined |
| Mean offense rating (0 to 5) | 0.90 | 0.08 |
| Offense rating at least 1.5 | 24% | 0.3% |
| Contains `?` | 37.6% | 11.4% |
| Contains `...` | 10.4% | 5.1% |
| Contains a digit | 12.9% | 19.6% |
| Contains a double quote | 12.3% | 21.9% |

Offense is closely tied to the class by design: the authors selected some jokes because they target groups that hate speech often targets. The data contains offensive text, which matters for demos (see [Limitations](#limitations)).

**What this means for our results.** The source and the style of a text are partly built into the data (non-humorous texts come from specific accounts, humorous ones from joke accounts plus Kaggle), so a model can score well by recognizing the kind of text as well as its humor. For context, the task paper's baselines on this test set are 85.7% accuracy (F1 0.884) for a Naive Bayes bag-of-words model and 91.1% (F1 0.928) for BERT-base trained for one epoch, and the best of 58 competing systems reached 98.2% (F1 0.985). Our tuned Naive Bayes (87.8%) and DistilBERT (92.0%) are above the paper's two baselines and well below the best systems.

## Data and results

We used HaHackathon Task 1a, which has human humor labels. We trained on 8,000 examples and evaluated on the official 1,000-example test split. We used only the text as input. Hyperparameters of the tuned baselines and the best epoch of every transformer were chosen on the official `dev.csv` (1,000 examples), never on the test set.

| Model | Accuracy (95% CI) | Humor F1 |
| --- | --- | ---: |
| Always predicts humorous | 61.5% (58.4 to 64.3) | 0.762 |
| Length only (characters and words) | 69.9% (67.1 to 72.7) | 0.790 |
| Naive Bayes, default settings | 84.0% (81.6 to 86.2) | 0.872 |
| TF-IDF logistic regression, default settings | 83.0% (80.6 to 85.4) | 0.865 |
| Naive Bayes, tuned on dev (alpha 0.3, bigrams) | 87.8% (85.7 to 89.8) | 0.901 |
| TF-IDF logistic regression, tuned on dev (C 3, unigrams) | 81.7% (79.3 to 84.0) | 0.853 |
| DistilBERT, full fine-tuning (mean of 3 seeds) | 92.3% (90.6 to 93.9, seed 0) | 0.938 |
| DistilBERT, LoRA r=8 (mean of 3 seeds) | 91.4% (89.7 to 93.1, seed 0) | 0.930 |

The strongest baseline is the dev-tuned Naive Bayes model. We report DistilBERT against it, not only against the default-settings models, because the default Naive Bayes understates what a bag-of-words model can do. Tuning helped Naive Bayes by about 4 points. Tuning did not help logistic regression on the test set (81.7% against 83.0%, well within the interval width). Confidence intervals are bootstrap intervals over the 1,000 test examples. A model that only looks at text length already reaches 69.9%, so length alone carries some signal.

**How strong is the best baseline?** It depends on the search. We also ran a wider dev-only search over four model families ([results/analysis/wide_sweep_selected.csv](results/analysis/wide_sweep_selected.csv), script [code/baseline_training_extra.py](code/baseline_training_extra.py)). The configuration with the best dev F1 in each family scored on test: word Naive Bayes 84.0%, word logistic regression 81.1%, **character n-gram logistic regression 85.6%**, linear SVM 82.1%. In this wider search the dev-selected Naive Bayes (trigrams) scored 3.8 points lower on test than the smaller-grid Naive Bayes in the table above, so the 87.8% is at the favorable end. Five-fold cross-validation on train+dev, with the hyperparameters fixed from the smaller sweep, gives 86.2% ± 0.5 for Naive Bayes and 84.4% ± 1.1 for logistic regression ([cv_baselines.csv](results/analysis/cv_baselines.csv); slightly optimistic because the settings were chosen on dev). Taken together, a well-tuned bag-of-words baseline lands between about 81% and 88% on this test set, so we read the advantage of full fine-tuning (92.3%, seed 0) as **roughly 4 to 8 points**, not a single number.

Our default Naive Bayes result is close to the 0.884 F1 reported for the linear baseline in [Table 5 of the HaHackathon paper](https://aclanthology.org/2021.semeval-1.9.pdf). The default baseline scores are in [results/benchmark.csv](results/benchmark.csv) and the tuned baselines are in [results/baselines_tuned.csv](results/baselines_tuned.csv) (script: [code/baselines_extra.py](code/baselines_extra.py)). The transformer scores are in [results/transformer_results](results/transformer_results/) and the extra analyses (predictions, confidence intervals, learning curve, rank sweep) are in [results/transformer_results_extended](results/transformer_results_extended/).

## Fine-tuning a small transformer

We fine-tuned `distilbert-base-uncased` (67M parameters) in two ways, as taught in the course: full fine-tuning, which updates every weight, and LoRA, which freezes the model and trains small low-rank matrices on the attention query and value layers (`r=8`, `lora_alpha=32`, `lora_dropout=0.05`) plus the classification head. Both use 3 epochs, batch size 32, and the official `dev.csv` to pick the best epoch. The test set is scored once per run. We ran 3 seeds per method.

| | Full fine-tuning | LoRA |
| --- | ---: | ---: |
| Trainable parameters | 66,955,010 | 739,586 (1.1%) |
| Saved model size | 267.8 MB | 3.0 MB |
| Training time per run | about 66 s | about 34 s |

- Fine-tuning beats the best bag-of-words model, the dev-tuned Naive Bayes, by about 4.5 accuracy points (full fine-tuning, seed 0: 92.3% against 87.8%, 95% CI 2.4 to 6.7) and 3.7 humor-F1 points. Against the default-settings Naive Bayes the gap is 8.3 points, but about half of that gap comes from the default baseline being untuned. The gain is much larger than the spread across seeds (0.0003 humor F1 for full fine-tuning, 0.002 for LoRA).
- LoRA comes within about 1 point of full fine-tuning (0.6 points on average over five seeds) while training 1.1% of the parameters. With 1,000 test examples, the sampling noise is also about 1 point, so we don't read the gap between the two as a real difference.
- The learning rate of each method was checked on dev (see [Did the learning rates matter?](#did-the-learning-rates-matter)). Epochs and batch size were also checked, one factor at a time (see [Epochs and batch size](#epochs-and-batch-size)). The main tables use three seeds per method (five in [More seeds](#more-seeds)); the results are for one dataset of short, crowd-labeled texts and a 1,000-example test set.

### Is the improvement real?

We bootstrapped the test set and ran McNemar's exact test on the paired predictions (seed 0 shown; predictions averaged over the three seeds give +4.6 points, 95% CI 2.5 to 6.8, for full fine-tuning against the tuned Naive Bayes). Scores are in [results/analysis/paired_vs_tuned_nb.csv](results/analysis/paired_vs_tuned_nb.csv) and [the earlier paired tests](results/transformer_results_extended2/transformer_paired_tests.csv).

| Comparison | Accuracy difference | 95% CI | p-value |
| --- | ---: | --- | ---: |
| Full fine-tuning vs tuned Naive Bayes | +4.5 points | 2.4 to 6.7 | 0.0001 |
| LoRA vs tuned Naive Bayes | +3.6 points | 1.3 to 6.0 | 0.003 |
| Full fine-tuning vs default Naive Bayes | +8.3 points | 6.1 to 10.7 | < 0.001 |
| Full fine-tuning vs default TF-IDF logistic regression | +9.3 points | 7.0 to 11.7 | < 0.001 |
| Full fine-tuning vs LoRA | +0.9 points | −0.4 to 2.2 | 0.23 |

Against the tuned Naive Bayes, full fine-tuning is right on 85 test examples where Naive Bayes is wrong, and wrong on 40 where Naive Bayes is right. The gap between full fine-tuning and LoRA is not statistically distinguishable (p between 0.13 and 0.28 across the three seeds). The bootstrap intervals and p-values treat the 1,000 test examples as independent draws and do not account for the choice of baseline or for seed-to-seed variation beyond what is shown, so we read them as rough guides.

### Learning curve

Test accuracy when training on a subset of the 8,000 training examples (2 seeds for the transformers below 8,000). The Naive Bayes and logistic regression columns use the default settings, not the dev-tuned ones, so the bag-of-words curves here are somewhat pessimistic (the tuned Naive Bayes gains about 4 points at 8,000 examples).

| Training examples | Full fine-tuning | LoRA | Naive Bayes | TF-IDF logistic |
| ---: | ---: | ---: | ---: | ---: |
| 250 | 0.820 | 0.839 | 0.761 | 0.713 |
| 500 | 0.847 | 0.856 | 0.786 | 0.757 |
| 1,000 | 0.868 | 0.877 | 0.812 | 0.777 |
| 2,000 | 0.895 | 0.884 | 0.809 | 0.807 |
| 8,000 | 0.923 | 0.914 | 0.840 | 0.830 |

With dev-tuned baselines trained on random subsets (mean of 5 subsets, [learning_curve_baselines.csv](results/analysis/learning_curve_baselines.csv)), the lead over Naive Bayes is about 8 points at 500 to 2,000 examples (DistilBERT 84.7 to 89.5% against 76.6 to 81.6%) and 4.5 points at 8,000. The subsets are not the same ones the transformers used, so read this as a trend. DistilBERT trained on 250 examples scores about the same as or above the default bag-of-words models trained on 2,000. The default bag-of-words models level off, while the transformers keep improving. LoRA is level with or slightly ahead of full fine-tuning at small sizes. The differences of about one point are within test-set noise, so we don't claim more than that. See [the plot](results/transformer_results_extended/transformer_learning_curve.png).

### More seeds

The tables above use three seeds. We reran the default settings with five seeds ([results/extras_A](results/extras_A/), notebook [code/finetune_extras.ipynb](code/finetune_extras.ipynb)).

| | Test accuracy (mean ± std, 5 seeds) | Humor F1 |
| --- | ---: | ---: |
| Full fine-tuning | 91.96% ± 0.47 | 0.935 |
| LoRA, r = 8 | 91.38% ± 0.23 | 0.930 |

The mean gap between full fine-tuning and LoRA is 0.6 points (std 0.5), with full ahead in 4 of the 5 seeds (the gap per seed is +0.9, +0.8, +1.1, −0.1 and +0.2 points). Over all five seeds the improvement over the dev-tuned Naive Bayes (87.8%) is about 4.2 points. We read full fine-tuning and LoRA as close, with full fine-tuning slightly ahead.

### LoRA rank

We varied the LoRA rank with `lora_alpha = 4r`, three seeds per rank (mean accuracy ± std).

| Rank r | Trainable parameters | Accuracy | Humor F1 |
| ---: | ---: | ---: | ---: |
| 1 | 610,562 | 0.895 ± 0.006 | 0.915 |
| 2 | 628,994 | 0.906 ± 0.003 | 0.923 |
| 4 | 665,858 | 0.907 ± 0.004 | 0.924 |
| 8 | 739,586 | 0.914 ± 0.003 | 0.930 |
| 16 | 887,042 | 0.917 ± 0.006 | 0.933 |
| 32 | 1,181,954 | 0.911 ± 0.006 | 0.928 |

Rank 1 is about 2 points lower. From r = 8 up the differences are within noise. Most of the trainable parameters are the new classification head (about 590k), not the adapter. See [the plot](results/extras_A/extras_rank_sweep_3seeds.png) and [the data](results/extras_A/extras_rank_sweep_3seeds.csv).

### Did the learning rates matter?

We tried four learning rates for full fine-tuning and five for LoRA (3 seeds each) and chose each method's best by dev humor F1, not by test accuracy.

| Method | Learning rate | Dev humor F1 | Test accuracy |
| --- | ---: | ---: | ---: |
| Full | 1e-5 | 0.911 | 0.912 |
| Full | **2e-5** (default, chosen by dev) | 0.919 | 0.923 |
| Full | 5e-5 | 0.912 | 0.912 |
| Full | 1e-4 | 0.912 | 0.912 |
| LoRA | 5e-5 | 0.886 | 0.894 |
| LoRA | 1e-4 | 0.896 | 0.899 |
| LoRA | 2e-4 (default) | 0.906 | 0.914 |
| LoRA | 5e-4 | 0.912 | 0.912 |
| LoRA | **1e-3** (chosen by dev) | 0.914 | 0.909 |

Full fine-tuning is flat across the grid, and our default was already the best on dev. LoRA improves on dev at higher rates, but the dev-chosen rate does not beat the default on test (0.909 against 0.914, within noise). The gap between full fine-tuning and LoRA stays at about one point after tuning (+0.9 before, +1.4 after), so the comparison doesn't depend on our untuned learning rates. Data: [results/extras_A](results/extras_A/extras_lr_sweep_3seeds.csv).

### LoRA on all linear layers

The default LoRA adapts only the attention query and value matrices. We also tried adapting the key and output matrices and both feed-forward layers (1,255,682 trainable parameters), at learning rates 2e-4, 5e-4 and 1e-3 with 3 seeds, choosing each variant's rate on dev ([results/extras_B](results/extras_B/extras_lora_all_linear.csv)).

| LoRA variant | Dev-chosen learning rate | Test accuracy |
| --- | ---: | ---: |
| Query and value only | 1e-3 | 0.909 |
| All linear layers | 5e-4 | 0.911 (spread about 1 point across seeds) |
| Full fine-tuning (default) | 2e-5 | 0.923 |

Adapting all layers did not close the gap to full fine-tuning beyond noise, and its seed-to-seed spread was larger.

### Epochs and batch size

One factor at a time from the default (3 epochs, batch 32), 2 seeds, learning rates at their defaults, best epoch within a run chosen on dev ([results/extras_C](results/extras_C/extras_epochs_batch.csv)).

| Epochs, batch | Full: dev F1 | Full: test acc | LoRA: dev F1 | LoRA: test acc |
| --- | ---: | ---: | ---: | ---: |
| 3, 32 (default) | **0.922** | **0.924** | 0.904 | 0.915 |
| 2, 32 | 0.918 | 0.915 | 0.898 | 0.905 |
| 5, 32 | 0.915 | 0.912 | 0.911 | 0.915 |
| 3, 16 | 0.918 | 0.912 | **0.911** | **0.912** |
| 3, 64 | 0.914 | 0.917 | 0.902 | 0.905 |

The default was best on dev for full fine-tuning. For LoRA the dev-chosen setting (3 epochs, batch 16, essentially tied with 5 epochs on dev) scored 0.912 on test against 0.915 at the default. Neither method gains from changing epochs or batch size beyond noise (2 seeds, test-set noise about 1 point).

### Where it still fails

[`transformer_confident_errors.csv`](results/transformer_results_extended/transformer_confident_errors.csv) lists the 50 test examples where the full model is most confidently wrong, next to the Naive Bayes score. Many of the confident false positives are casual, opinionated or social-media-style texts that annotators labeled non-humorous, and Naive Bayes makes most of the same mistakes. Some of the labels may be noisy.

The notebook is [code/finetune_transformer.ipynb](code/finetune_transformer.ipynb). It is written for Google Colab with a GPU. Upload `train.csv`, `dev.csv` and `test.csv` from `data/raw/` when it asks.

## What the models learn (exploratory)

The checks in this section are **exploratory**. They describe what the models do on the HaHackathon test set. We ran them after seeing the main results, did not pre-register them, and give no p-values for them. They are in [results/analysis](results/analysis/) and come from [code/analysis_local.py](code/analysis_local.py).

**The bag-of-words models mostly learn topic and source words.** The largest logistic regression weights for "humorous" include *wife*, *my*, *why*, *fat*, *call*, *girlfriend* and *lady*, which are joke-setup and relationship words. The largest weights for "not humorous" include *health*, *matter* and *episode*. The data was built from different sources (see [About the data](#about-the-data)): non-humorous texts are tweets from chosen accounts such as celebrity, trivia, movie-quote and mental-health accounts, and humorous texts are tweets from joke accounts plus Kaggle jokes. So a model can score well by recognizing the kind of text as well as its humor. The files have no source column, so we could not measure this directly. See [top_ngrams.csv](results/analysis/top_ngrams.csv).

**Word order and punctuation matter a little.** We re-scored the test set after corrupting the text (shuffled words, mean of 5 shuffles; first or last half of the words only; punctuation removed). DistilBERT numbers are seed 0, from [code/finetune_transformer_corruption_calibration.ipynb](code/finetune_transformer_corruption_calibration.ipynb):

| Corruption | DistilBERT full | DistilBERT LoRA | Tuned Naive Bayes | Tuned logistic regression |
| --- | ---: | ---: | ---: | ---: |
| Original | 92.3% | 91.4% | 87.8% | 81.7% |
| Shuffled words | 88.2% | 85.6% | 84.0% | 81.7% |
| Punctuation removed | 89.2% | 86.9% | 86.4% | 81.5% |
| First half only | 80.1% | 79.6% | 79.8% | 75.9% |
| Last half only | 82.6% | 81.3% | 81.4% | 76.4% |

Shuffling the words costs full fine-tuning 4.1 points and LoRA 5.8, against 3.8 for Naive Bayes and nothing for the unigram logistic regression, which cannot use word order. So DistilBERT does use order and punctuation somewhat, but most of the signal is which words appear: DistilBERT on scrambled text (88.2%) is about as accurate as the tuned Naive Bayes on intact text (87.8%). A drop under corruption can also be distribution shift, since the models never saw scrambled text, so this does not show that they model joke structure on intact text. One seed per transformer; differences under about 2 points are within noise. See [transformer_corruption.csv](results/transformer_results_extended_3/transformer_corruption.csv) and [corruption_baselines.csv](results/analysis/corruption_baselines.csv).

**DistilBERT's scores are reasonably calibrated.** Expected calibration error on the test set is 0.035 for full fine-tuning and 0.031 for LoRA (seed 0), so the scores are slightly overconfident. A single temperature fit on dev only (T = 1.55 and 1.40) lowers it to 0.025 and 0.030 and lowers log loss from 0.235 to 0.224 (full) and 0.249 to 0.245 (LoRA), with accuracy unchanged. With 1,000 test examples an ECE difference of about 0.01 is within noise, so the 0.5 cutoff is a sensible threshold for the DistilBERT scores. We did not check calibration of the baselines. See [transformer_calibration.csv](results/transformer_results_extended_3/transformer_calibration.csv).

**Model scores do not follow how funny annotators found a joke.** Among the 615 humorous test items, the rank correlation between a model's humor score and the mean human `humor_rating` is near zero for DistilBERT (−0.02 to 0.02) and small for the bag-of-words models (0.05 to 0.09). The models detect "humor-like" text, not degrees of funniness. The scores of the Naive Bayes, logistic regression and DistilBERT models do correlate with the `offense_rating` across all 1,000 items (0.35 to 0.43; 0.09 for the length-only baseline). This is partly because the labels themselves are related to offensiveness, so we do not read it as the models detecting offense. It does mean offensive content is among what separates the classes, so demos should be built with care (see [Limitations](#limitations)). See [offense_corr.csv](results/analysis/offense_corr.csv) and [error_by_group.csv](results/analysis/error_by_group.csv).

**Ranking nearest-neighbor pairs.** For each humorous test item we found the non-humorous test item with the closest content words (TF-IDF cosine similarity), giving 615 pairs, and counted how often each model scored the humorous item higher. DistilBERT full fine-tuning did so for 96% of pairs, the tuned Naive Bayes for 90%, the tuned logistic regression for 89% and the length-only baseline for 51%. This is **not** a test of whether a model can tell a joke from an ordinary sentence about the same topic. The pairs are only loosely related: the median cosine similarity is 0.14 and 98% of the pairs are below 0.3, so most pairs share a few words and not a topic. Because the pairs come from different sources, the ranking largely measures the same source and style cues as classification accuracy. Restricting to the more similar and length-matched pairs (117 pairs) gives 92% for DistilBERT (seed 0) and 86% for the tuned Naive Bayes. See [topic_pairs.csv](results/analysis/topic_pairs.csv) and [topic_pairs_ranking.csv](results/analysis/topic_pairs_ranking.csv).

**Our earlier five-pair demo is not evidence.** We first paired five jokes with ordinary sentences, written by us and drafted with an assistant, and the untuned logistic regression scored the joke higher in all five pairs ([pilot scores](results/paired-pilot.csv)). The ordinary sentence "The grocery store closes at nine." scored 0.647, above the model's 0.5 cutoff. With five handpicked pairs this shows only how the model handled one batch. The fine-tuned model scored the ordinary "coffee" and "phone" sentences above 0.9 ([pair scores](results/transformer_results_extended/transformer_pilot_pairs.csv)). We did not collect independent reader ratings, and we do not draw a conclusion from these five pairs.

## Matched tweet follow-up

We took 21 tweets we found funny and wrote a plain comparison for each. The original logistic model ranked the tweet higher in 16 pairs, and tuned Naive Bayes did so in 18. At the 0.50 cutoff, logistic regression labeled 13 ordinary lines humorous and tuned Naive Bayes labeled 14. The higher rankings don't always translate into a clean separation at a fixed cutoff.

These are handpicked pairs with no independent ratings. Some rewrites may still read as jokes. We ran the two classical models on these pairs. The transformer results elsewhere in this README come from separate tests. See the [summary](results/twitter-matched-summary.csv) and [pair scores](results/twitter-matched-pairs.csv).

To score a private CSV of pairs after running the training script:

```sh
.venv/bin/python code/score_matched_tweets.py data/raw/twitter-matched-input.csv
```

## Limitations

- **One dataset, one test set.** All results are on the 1,000-example HaHackathon test split, three seeds per transformer, with confidence intervals that treat test examples as independent.
- **Source and style confound.** By the dataset's design, humorous and non-humorous texts come from different sources and styles (see [About the data](#about-the-data)). A high score may reflect recognizing the source as much as the humor. A length-only model already reaches 69.9%.
- **Offensive content.** Part of the dataset is offensive or controversial humor, and model scores correlate with the annotators' offense ratings. The training data is not filtered. Demo jokes still need to be reviewed so they avoid identity terms and offensive content.
- **Labels are crowd judgments.** The labels are not necessarily what a given reader finds funny, and some are noisy.
- **Exploratory analyses.** The corruption, pair-ranking and offense checks are descriptive. The corruption and calibration checks on DistilBERT use a single seed per method.
- **Hyperparameters.** Baseline settings and learning rates were chosen on dev only. A wider dev-only search over four baseline families (see above) moved the best baseline's test accuracy by several points depending on the grid, which is why we report a 4 to 8 point range for the transformer advantage. We did not tune the transformers beyond learning rate, epochs and batch size.

## Run the project

Download the official dataset using the [data instructions](data/README.md). Then run these commands from the repository root.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python code/train.py data/raw/train.csv data/raw/test.csv
```

The training script writes the benchmark scores and saves the logistic regression model to `results/tfidf_logistic.joblib`.

The tuned baselines (length-only model, dev-tuned Naive Bayes and logistic regression, bootstrap intervals, per-example predictions) and the exploratory analyses need `dev.csv` as well:

```sh
.venv/bin/python code/baselines_extra.py data/raw/train.csv data/raw/dev.csv data/raw/test.csv
.venv/bin/python code/analysis_local.py
.venv/bin/python code/baseline_training_extra.py
```

The last command (about 2 minutes on a laptop CPU) writes the baseline learning curve, the 5-fold cross-validation and the wider dev-only search to `results/analysis/`.

The first command writes `results/baselines_tuned.csv` and `results/baseline_predictions.csv`. The second reads the baseline predictions and the DistilBERT predictions in `results/transformer_results_extended2/` and writes the files in `results/analysis/`. The DistilBERT notebook (see above) produces the transformer results.

To try the model yourself, open [Humor Model.ipynb](Humor%20Model.ipynb) in Jupyter using the project Python environment. Run the first code cell to load the model. Under “Try a few lines,” paste one joke or sentence per line and run the cell. The notebook prints each line and its score.


The trained DistilBERT model is not stored in this repository (it is about 257 MB). To score your own lines locally, run the export cell in [code/finetune_transformer.ipynb](code/finetune_transformer.ipynb) on Colab to make `humor_distilbert.zip`, unzip it to a folder named `humor_distilbert` in the repository root, then run `pip install torch transformers` and `python code/demo_local.py humor_distilbert`.
`code/pilot.py` is a separate demo that makes a blind A/B ballot from a batch of five jokes. To try it, run:

```sh
.venv/bin/python code/pilot.py data/demo-jokes.csv --output results/demo --seed 7
```

This project was built for Applied Deep Learning and AI at Columbia University.
