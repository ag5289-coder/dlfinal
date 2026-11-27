# Report draft: fine-tuning a small transformer (DRAFT)

Notes for Michelle: this is a working draft of the part of the 2-page report that covers the transformer work. Numbers come from `results/transformer_results/` and `results/benchmark.csv`. Items in [brackets] still need your input or a check. Rewrite it in your own words before you submit.

## Method

Our baselines were a bag-of-words Naive Bayes model and a TF-IDF logistic regression. With default settings they scored 84.0% and 83.0% accuracy on the official 1,000-example HaHackathon Task 1a test set, and with settings tuned on the dev set, 87.8% and 81.7%. The strongest baseline is the dev-tuned Naive Bayes. To test whether a pretrained network does better, we fine-tuned `distilbert-base-uncased`, a 6-layer, 67-million-parameter distilled version of BERT, to classify a text as humorous or not. The input is the text only, truncated to 64 tokens.

We compared two ways of adapting the same model, following the fine-tuning lecture and Homework 4. In full fine-tuning, every weight is updated (66,955,010 parameters). In LoRA, the pretrained weights are frozen and small low-rank matrices are trained on the attention query and value layers, with rank r = 8, scaling alpha = 32 and dropout 0.05, together with the new classification head (739,586 trainable parameters, 1.1% of the model).

Both runs used 3 epochs, batch size 32, 10% warmup and weight decay 0.01. Learning rates were 2e-5 for full fine-tuning and 2e-4 for LoRA (checked on dev afterwards, see below). We used the official `dev.csv` (1,000 examples) to choose the best epoch by humor F1, and scored the test set once per run. We repeated each method with 3 random seeds.

## Results

| Model | Accuracy | Humor F1 | Macro F1 |
| --- | ---: | ---: | ---: |
| Naive Bayes, default | 0.840 | 0.872 | 0.829 |
| TF-IDF logistic regression, default | 0.830 | 0.865 | 0.817 |
| Naive Bayes, tuned on dev | 0.878 | 0.901 | [check] |
| TF-IDF logistic regression, tuned on dev | 0.817 | 0.853 | [check] |
| DistilBERT, full fine-tuning | 0.923 | 0.938 | 0.918 |
| DistilBERT, LoRA (r = 8) | 0.914 | 0.930 | 0.909 |

Fine-tuning improved accuracy by about 4.5 points and humor F1 by about 3.7 points over the strongest baseline (the dev-tuned Naive Bayes), and by about 8 points over the default-settings Naive Bayes. The spread across seeds was tiny (humor F1 standard deviation 0.0003 for full fine-tuning and 0.002 for LoRA), so the improvement is not a training accident.

LoRA reached within about one point of full fine-tuning while training 1.1% of the parameters. The saved LoRA adapter is 3.0 MB, compared with 267.8 MB for the full model, and each run trained in about half the time (about 34 s versus 66 s). This is the trade-off described in the lecture: a small loss in accuracy for a much cheaper model to train, store and serve for many tasks.

**Is the gain real?** On the 1,000-example test set, full fine-tuning beat the dev-tuned Naive Bayes by 4.5 accuracy points (95% bootstrap CI 2.4 to 6.7; McNemar p = 0.0001, 85 examples fixed versus 40 broken), and the default Naive Bayes by 8.3 points (6.1 to 10.7). LoRA beat the tuned Naive Bayes by 3.6 points (1.3 to 6.0). Full fine-tuning versus LoRA was not distinguishable (+0.9 points, CI −0.4 to 2.2, p = 0.23; p between 0.13 and 0.28 over three seeds).

**Less data.** With only 250 training examples, DistilBERT reached 0.82 (full) and 0.84 (LoRA), already above the default-settings Naive Bayes trained on 2,000 examples (0.81); we did not rerun the learning curve with the tuned baselines, so this does not show that the transformer beats a tuned baseline at that size. The default-settings bag-of-words models levelled off (0.84 at 8,000), while the transformers kept improving (0.92). Transformer points below 8,000 use 2 seeds.

**LoRA rank.** With three seeds per rank, accuracy rose from 0.895 at r = 1 to 0.914 at r = 8 and stayed between 0.911 and 0.917 for r = 16 and 32 (differences of about 1 point are noise). Most of the trainable parameters are the new classification head, not the adapter.

**More seeds and other settings.** With five seeds, full fine-tuning scored 91.96% ± 0.47 and LoRA 91.38% ± 0.23 (mean gap 0.6 points, full ahead in 4 of 5 seeds), about 4.2 points above the dev-tuned Naive Bayes (87.8%). We then checked whether our untuned choices mattered, always selecting on dev and never on test. Full fine-tuning was flat across learning rates (test accuracy 91.2% to 92.3%) and our default was already best on dev. For LoRA the dev-chosen rate (1e-3) gave 90.9%, no better than the default (91.4%). Adapting all linear layers instead of query and value only gave 91.1%, still below full fine-tuning (92.3%). Changing the number of epochs (2, 5) or the batch size (16, 64) did not help either (2 seeds): the default was best on dev for full fine-tuning, and for LoRA the dev-chosen setting scored 91.2% against 91.5% at the default. The full-vs-LoRA gap stayed at about one point, so the comparison does not depend on the untuned settings.

## Discussion and limits

- Why the transformer wins: [your interpretation. The bag-of-words models only see which words appear. A pretrained encoder has already learned how words combine, so it can pick up things like set-up and punchline structure. Check this against the error analysis before claiming it.]
- The gap between full fine-tuning and LoRA (about 0.6 points over five seeds) is about the size of the sampling noise for a 1,000-example test set (about 0.9 points), so we do not claim that full fine-tuning is better.
- Where the model still fails: [your interpretation. Facts from the run: the 50 most confident errors in `transformer_confident_errors.csv` include many casual, opinionated or social-media-style texts labeled non-humorous that the model scored above 0.98, and Naive Bayes makes most of the same mistakes, so some may be label noise. Dry one-liners can be missed, for example a marriage quip scored 0.014. Read the whole file before generalizing, and avoid showing offensive rows. In our five self-written pairs, the full model separated joke from ordinary sentence clearly for "library seat" (0.86 vs 0.05) and "planner" (0.99 vs 0.04), partly for "subway" (0.98 vs 0.61), and failed for "coffee" (0.98 vs 0.95) and "phone" (0.99 vs 0.99). These pairs are a demo, not an evaluation.]
- Limits: one small model, small one-factor-at-a-time grids (2 to 3 seeds each) with no combinations of settings, one dataset of short crowd-labeled texts, and labels that reflect what the annotators found funny.

## To check before submitting

- Confirm the GPU type used in Colab if you mention training time.
- Re-check the HaHackathon paper's reported numbers before comparing with them. We only quote the linear baseline (0.884 F1) from Table 5, and we have not verified it ourselves.
- The two-page limit: this draft is about one page on its own. Trim the method or the table if the full report runs over.
- Keep the AI-assistance disclosure that the course asks for.
