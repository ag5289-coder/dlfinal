# Talk prep (DRAFT): 10 minutes, deck `humor-transformer-deck.pptx`

Committed for visibility. Split the slides between you and Aanya (that part is yours). Speak to the slide, don't read it. Target: about 75 seconds per main slide, 8 main slides, 2 backups held back.

## Script, slide by slide

**1. Title (0:40)**
"Humor is a good test of whether a model understands text or just counts words. We asked: can a pretrained transformer tell a humorous text from an ordinary one, and does it beat a well-tuned word-counting baseline? We used HaHackathon: 8,000 training texts, 1,000 dev, 1,000 test, with human humor labels. The model only sees the text."

**2. Baselines (1:00)**
"First, the baselines, done fairly. Majority guess is 61.5%. A model using only text length gets 69.9%. Naive Bayes with default settings gets 84.0%, but when we tune it on the dev set it reaches 87.8%. That is the number to beat. All tuning used the dev set, never the test set."

**3. Method (1:15)**
"We used DistilBERT, a small pretrained transformer with 67 million weights, and adapted it two ways from our homework. Full fine-tuning updates every weight. LoRA freezes the model and trains small low-rank matrices on the attention query and value layers, plus the classifier head: 1.1% of the weights, a 3 MB file instead of 268 MB. Same data, 3 epochs, batch size 32, and the best epoch is chosen on dev."

**4. Main result (1:30)**
"Full fine-tuning gets 92.0% and LoRA 91.4%, averaged over five seeds, against 87.8% for the tuned Naive Bayes. That is about 4 points, and on the test set the difference is outside the noise: 95% interval 2.4 to 6.7 points, p below 0.001. Full fine-tuning and LoRA are close, 0.6 points apart on average, with full ahead in four of five seeds. Note: we first saw an 8-point gap, but that was against the untuned baseline, so we report 4."

**5. Does tuning matter? (1:30)**
"We worried that our settings might be unlucky, so we checked, always choosing on dev. LoRA rank: rank 1 is about 2 points worse, flat from rank 8 up. Learning rate: full fine-tuning is flat, and for LoRA the dev-chosen rate did not beat the default on test. LoRA on all layers did not close the gap. Epochs and batch size: the default was best for full, and nothing helped LoRA beyond noise. So the conclusion doesn't depend on our untuned settings."

**6. Failures and what it learns (1:30)**
"Where does it fail? Casual, opinionated texts labeled not humor can get scores near 0.99, and dry one-liners get missed. Some labels may be noisy. [Show 1 or 2 examples you chose from `transformer_confident_errors.csv`; skip offensive ones.] Aanya's analysis of the word-counting model shows its weights favor topic and source words like wife and girlfriend, and the texts come from different sources, so source and style are a confound. And model scores barely track how funny annotators rated a joke. These checks are exploratory."

**7. Live demo (1:30)**
"Now we'll type some lines into the model." Run the "Try your own lines" cell. Type an ordinary sentence, a classic joke, and one you expect it to get wrong. Read each score aloud (above 0.5 counts as humorous). "Our five written pairs are illustrations only, not evidence."

**8. Takeaways (1:00)**
"Pretraining beats well-tuned word counting by about 4 points. LoRA gets within about 0.6 points at 1% of the weights. And rank, learning rate and layer choices all move results by under a point. Limits: one dataset, one small model, a 1,000-example test set, and crowd-labeled data with a source confound. We used Claude Code to help write the code and this deck."

## Likely questions, with honest answers

- **Why DistilBERT and not a bigger model?** It trains in about a minute on a free GPU and matches the course material. A larger model might score higher; we didn't test that.
- **Did you tune on the test set?** No. Learning rate, epochs and baseline settings were chosen on dev. The test set was scored once per run.
- **Is 4 points a big deal?** The 95% interval is 2.4 to 6.7 points and p < 0.001, so it is not noise. It is smaller than the 8-point gap against the untuned baseline, which we avoid quoting.
- **Is full fine-tuning better than LoRA?** About 0.6 points ahead on average over five seeds, ahead in four of five. Within test-set noise (about 1 point), so we call them close.
- **Why is the baseline gap smaller than you first saw?** The default Naive Bayes is untuned (84.0%). Tuned on dev it gets 87.8%.
- **Does it really understand humor?** We can't claim that. Scores don't follow how funny annotators found jokes, and source and style are confounds. It detects humor-like text.
- **Why did it call the ordinary sentence humorous?** Some ordinary texts look like the humorous training texts. That's a limit of the labels and the data. Our five hand-written pairs are a demo, not an evaluation.
- **Does the learning curve show it needs less data?** On the default baselines yes, but we did not rerun it with tuned baselines, so we don't claim it against the tuned one (backup slide 9).
- **Offensive content?** Part of the dataset is offensive; scores correlate with offense ratings (0.35 to 0.43). We reviewed demo lines and avoid showing offensive examples.
- **Who did what?** [placeholder]
- **How did you use AI?** Claude Code helped write the notebooks and the deck; we checked the numbers against the saved results files and made the choices ourselves. We used it like a TA who is available at all hours, and to vibe-code and reference code structures more easily. Claude wrote the notebooks and scripts, and we directed and checked them.

## Numbers cheat sheet

| Item | Value |
| --- | --- |
| Majority / length only | 61.5% / 69.9% |
| Naive Bayes default / tuned | 84.0% / 87.8% |
| Logistic regression default / tuned | 83.0% / 81.7% |
| Full fine-tuning, 5 seeds | 91.96% ± 0.47 |
| LoRA r=8, 5 seeds | 91.38% ± 0.23 |
| Gain over tuned NB (5-seed mean) | about 4.2 points; seed 0: +4.5 (2.4 to 6.7), p < 0.001 |
| Full minus LoRA | +0.6 mean, ahead in 4 of 5 seeds |
| Trainable weights | full 66,955,010; LoRA 739,586 (1.1%) |
| Saved size / time per run | full 268 MB, about 66 s; LoRA 3 MB, about 34 s |
| LoRA rank 1 vs 8 | about 89.5% vs 91.4% |
| All-linear LoRA | 91.1% (dev-chosen), 1.26M weights |

## Demo checklist (do tonight)

1. Open `code/finetune_transformer.ipynb` in Colab with a GPU. Run sections 1 to 4 (about 6 minutes) so the models exist, then section 8's "Try your own lines" cell. Keep that tab open until you present. Colab can disconnect after idle time, so re-run just before.
2. Prepare 5 lines in a text file as backup: an ordinary sentence, a dry one-liner, a classic joke, a casual opinion, and one you expect it to get wrong. Check each for offensive content.
3. Have a fallback: screenshot the printed table in case the session fails.
4. Open the deck in real PowerPoint and look through every slide for font or layout shifts. Add your names to slide 1. Put speaker notes in presenter view.

## Rehearsal plan

- Time yourselves once, out loud, with the deck. If you run over 10 minutes, shorten slide 5 (read only the headline of each card) and slide 6.
- Decide who covers which slides, and practice the handover.
- Practice the "we first saw 8 points" line: it shows you checked against a fair baseline.
- Keep backups (slides 9 and 10) for questions on learning curves and learning rates.

## Optional example for the failure analysis slide

“We collected 21 tweets and wrote a plain version of each one. Logistic regression ranked the original higher 16 times and tuned Naive Bayes did so 18 times. Even so, both models called most of the rewrites humorous at 0.50. That’s why we looked at ranking and yes/no predictions separately.”

Say this was a handpicked pilot without independent ratings. These numbers are from the two classical models.
