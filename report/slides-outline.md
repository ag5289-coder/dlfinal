# Slide outline (DRAFT): 10 minutes, 8 slides

Numbers come from the README, `results/baselines_tuned.csv`, `results/transformer_results_extended/`, `extended2/` and `results/extras_A`, `extras_B`. Items in [brackets] still need input. Rewrite the wording in your own words and decide who presents which slide (that part is yours and Aanya's).

## 1. Question (0:45)
- Title: "Can a pretrained transformer tell a joke from an ordinary sentence?"
- Task: HaHackathon (SemEval-2021 Task 7), humor yes/no from text only. 8,000 train, 1,000 dev, 1,000 test.
- One line on why: humor is hard for word-counting models; pretraining should help.

## 2. Baselines, done fairly (1:00)
- Table: majority 61.5%, length only 69.9%, Naive Bayes default 84.0%, tuned on dev 87.8%, logistic regression 83.0% / 81.7% tuned.
- Message: the bar to beat is **tuned Naive Bayes, 87.8%**, not the default 84.0%.
- Tuned on dev only, never on test.

## 3. Method (1:15)
- DistilBERT (67M parameters), two ways, as in HW4: full fine-tuning (everything updates) vs LoRA (r=8, query and value, 1.1% of parameters).
- Both: 3 epochs, batch 32, best epoch chosen on dev, test scored once per run.
- Diagram: frozen vs trained weights.

## 4. Main result (1:30)
- Bar chart: tuned NB 87.8, LoRA 91.4, full 92.3 (mean of 3 seeds; 5-seed: full 91.96 ± 0.47, LoRA 91.38 ± 0.23).
- **Headline: about +4.5 accuracy points over tuned Naive Bayes** (95% CI 2.4 to 6.7, McNemar p < 0.001). Do not say "+8"; that is against the default baseline.
- Full vs LoRA: gap about 0.6 points over 5 seeds, full ahead in 4 of 5 seeds. LoRA trains 1.1% of parameters, 3 MB vs 268 MB, about half the time.

## 5. Is it real, and do the settings matter? (1:30)
- Confidence intervals and paired test: the gain over tuned NB is well outside noise.
- Learning-rate sweep (dev-chosen): full flat, default best; LoRA's dev-chosen rate does not beat the default on test.
- Rank sweep (3 seeds): rank 1 about 2 points lower, flat from r=8 up.
- All-linear LoRA: 1.26M parameters, did not close the gap.
- [Experiment C, epochs and batch size: fill in when it arrives.]
- Message: tuning moves things by less than a point; the conclusion is stable.

## 6. Where it fails and what it learns (1:30)
- Confident errors: casual or opinionated non-humor texts scored 0.99, dry one-liners missed. Possible label noise. [Pick 2 or 3 examples; skip offensive ones.]
- Bag-of-words weights show topic and source words (wife, girlfriend, why vs health, episode); texts come from different sources, so source and style are a confound.
- Model scores do not track how funny annotators found a joke (rank correlation near 0).
- Exploratory, not confirmatory.

## 7. Live demo (1:30)
- Notebook cell "Try your own lines": type 4 or 5 lines live, include one the model gets wrong. [Review the lines beforehand; avoid offensive content.]
- The five joke/ordinary pairs were written by us. Say so. They illustrate, they are not evidence.

## 8. Takeaways and limits (1:00)
- Pretraining beats tuned word counting by about 4.5 points; LoRA gets within about a point at 1% of the parameters.
- Limits: one dataset, one small model, one test set of 1,000, labels are crowd judgments, source confound, learning rates chosen on dev with a small grid.
- AI-assistance disclosure as the course asks. [Add roles slide if required.]

## Claims to avoid
- "+8 points" without saying it is against the default baseline.
- "250 examples beats baselines trained on 2,000": the learning-curve baselines were default-settings, not tuned. Either skip it or say "default baselines".
- "The model understands jokes" or any claim from the five hand-written pairs.

## Backup slides (if asked)
- Learning curve (note default baselines). Rank sweep plot (3 seeds). Corruption table for the baselines. Learning-rate table.
