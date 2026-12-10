# Do automated raters of tutoring agree with people, and for the right reasons?

Studies that use automated ratings in place of human coding need two answers: does the automated rater agree with trained human raters, and does it agree because it read the message or because of a shortcut? This project asks both questions of two automated raters of math tutoring messages: a small model trained on human ratings (a reward model) and a larger model asked to judge with no training (an LLM judge).

Each test item is a pair of possible tutor replies to the same student mistake, which people rated differently. A rater agrees with people when it prefers the reply they rated higher, so chance is 50%. No test conversation was used in training.

## Research questions and short answers

**RQ1. How often does each rater agree with people on conversations it has not seen?** The trained reward model agrees with people more often than the prompted judge: on 82% [78%, 86%] of 1,039 composite-score pairs, against 68% [63%, 73%]. There is no human–human figure to compare with, because the released data have one rating per message.

**RQ2. Could a shortcut that never reads the message explain that agreement?** If a rater reads the message, it should beat two guesses that never do ("the longer reply wins" and "the reply from the tutor who usually wins wins"). It should also stay above chance on pairs where the usually-better tutor wrote the worse reply. The reward model passes both tests on the composite, actionability and mistake identification. On providing guidance and mistake location it does no better than the which-tutor guess, which alone gets 76% of composite pairs right. On mistake location it is at chance where that guess is wrong. On length, the reward model prefers the longer reply as often as people do (62%); the judge prefers it more often (71%).

**RQ3. Where do the raters disagree with people?** The judge disagrees with people mostly when they preferred a human tutor's reply that was shorter than the LLM's: there it agrees with them 30% of the time, against 87% for the reward model. It is also at chance on the closest calls. The reward model's weakest quality is mistake location.

![Agreement with people for each quality, and for pairs of a human tutor's and an LLM's message](results/figures/agreement.png)

## What this means

- **Agreement with people is not enough to trust an automated rater.** On two of the four qualities, knowing only who wrote a reply did as well as the trained model. Before automated ratings are used as data, the rater should be compared with guesses that never read the text, and tested on tutors, teachers or coaches it has not seen.
- **A prompted LLM judge can reward length.** Used as an outcome measure, this judge would favor longer, LLM-style replies and mark down short, targeted replies that people rated higher, like the expert tutor's in the examples below.
- **Training on human ratings helped, within limits.** A 1.7-billion-parameter model trained on about 4,000 rated pairs agreed with people more often than an untrained 8-billion-parameter model and matched people's length preference. Only on some qualities did it show it was reading the reply rather than recognizing the writer.

## Data

The data are [MRBench](https://github.com/kaushal0494/UnifyingAITutorEvaluation) (Maurya et al., NAACL 2025) and the BEA 2025 shared task dev set built from it. There are 313 math conversations, each stopping where a student has made a mistake. Each conversation has 8 or 9 candidate next messages from tutors: 7 LLMs, an expert human tutor and, in some conversations, a novice human tutor. People rated every message on four qualities, each as Yes / To some extent / No:

| Quality | Question the human raters answered |
|---|---|
| Mistake identification | Does the tutor recognize that the student made a mistake? |
| Mistake location | Does the tutor point to where the mistake is? |
| Providing guidance | Does the tutor give useful guidance toward fixing it? |
| Actionability | Is it clear what the student should do next? |

The composite score is the sum of the four ratings (0 to 8).

The shared-task organizers rated the 300 shared-task conversations, following the MRBench guidelines (Kochmar et al., 2025, §4). MRBench's own ratings came from four trained annotators, each with at least a graduate degree in computer science; teaching experience was not required (Maurya et al., 2025, §4.2). Where two annotators rated the same messages independently, MRBench reports an average Cohen's kappa of 0.71 (40 conversations; §5.2) and the shared task an average Fleiss' kappa of 0.65 (200 conversations; §4). The released files carry one rating per message.

The repository downloads the data from the source instead of copying it (the source has no license file), and `data/download.py` stops if the files differ from the ones these results used.

## Method

1. `data/prepare_data.py` builds pairs. For two messages in the same conversation, the one people rated higher on a quality is "chosen" and the other "rejected". Composite pairs need a gap of at least 2 points. A seeded hash of the conversation id splits the conversations 214 / 47 / 52 into train / validation / test, so no test conversation is seen in training. The composite has 4,012 training pairs and 1,039 test pairs.
2. `train/reward_model.py` trains the reward model: Qwen3-1.7B with a single-number output, fine-tuned with LoRA, which adds a small set of weights and leaves the original ones fixed. The loss is the Bradley-Terry model for paired comparisons, P(chosen preferred) = sigmoid(score_chosen − score_rejected). There is one model per quality plus one for the composite.
3. `eval/judge.py` runs the LLM judge. Qwen3-8B sees both messages and is asked which is better on the quality, with no training. LLMs tend to favor whichever option comes first, so every pair is asked in both orders and the two probabilities are averaged.
4. `eval/stats.py` handles uncertainty. Pairs from one conversation share messages, so every 95% interval comes from a cluster bootstrap that resamples whole conversations (2,000 resamples). Comparisons across the five qualities get Benjamini-Hochberg adjusted p-values.
5. `eval/report.py` computes every statistic below from the saved per-pair results, without a GPU. It compares each rater with two guesses that never read the message: "the longer message wins" and "the tutor with the better training win rate wins". A rater that does no better than the second guess could be matching people by recognizing the writer.

## Results

All numbers are in `results/eval/report.txt` (readable) and `results/eval/report.json`, unless another file is named.

### RQ1: agreement

| Quality | Test pairs | Reward model | LLM judge | Which-tutor guess | Longer-message guess |
|---|---|---|---|---|---|
| Composite | 1,039 | 0.819 [0.777, 0.861] | 0.679 [0.627, 0.730] | 0.763 [0.724, 0.806] | 0.619 [0.566, 0.670] |
| Mistake identification | 512 | 0.922 [0.867, 0.963] | 0.893 [0.835, 0.945] | 0.842 [0.789, 0.899] | 0.750 [0.663, 0.826] |
| Mistake location | 768 | 0.759 [0.702, 0.815] | 0.793 [0.731, 0.847] | 0.783 [0.739, 0.829] | 0.659 [0.595, 0.724] |
| Providing guidance | 873 | 0.796 [0.749, 0.844] | 0.691 [0.631, 0.753] | 0.772 [0.735, 0.812] | 0.656 [0.599, 0.713] |
| Actionability | 878 | 0.896 [0.857, 0.931] | 0.626 [0.576, 0.679] | 0.769 [0.725, 0.813] | 0.564 [0.510, 0.624] |

The reward model agrees with people more often than the judge does on the composite (+0.140 [0.074, 0.206], adjusted p = 0.002), providing guidance (+0.105) and actionability (+0.270). On mistake identification and mistake location the two cannot be told apart.

### RQ2: shortcuts

**Which tutor wrote it.** The reward model compared with the which-tutor guess on the same pairs:

| Quality | Reward model − guess [95% interval] | Adjusted p | Reward model where the guess is wrong (chance = 0.5) |
|---|---|---|---|
| Composite | +0.056 [0.009, 0.105] | 0.032 | 0.659 [0.552, 0.759], 246 pairs |
| Actionability | +0.128 [0.076, 0.178] | 0.005 | 0.833 [0.743, 0.910], 203 pairs |
| Mistake identification | +0.080 [0.026, 0.131] | 0.010 | 0.704 [0.541, 0.838], 81 pairs |
| Providing guidance | +0.024 [−0.029, 0.074] | 0.417 | 0.653 [0.548, 0.755], 199 pairs |
| Mistake location | −0.023 [−0.080, 0.028] | 0.417 | 0.515 [0.401, 0.636], 167 pairs |

The guess is wrong when the usually-worse tutor wrote the better message. A rater that only knew who wrote each message would score 0 on those pairs, and one guessing at random would score 0.5. On the composite, actionability and mistake identification, the reward model uses information beyond the source. On providing guidance it does no better than the guess overall. On mistake location it does no better overall, and when the guess is wrong it is at chance. So on those two qualities, its agreement with people may come from recognizing the source.

**Length.** Among composite test pairs whose messages differ in length (1,017), people rated the longer message higher 0.621 [0.568, 0.673] of the time. The reward model prefers the longer message at the same rate, 0.619 [0.568, 0.669]; the judge prefers it 0.713 [0.668, 0.756] of the time. Across the 435 test messages, the composite reward's Spearman correlation with length is 0.27, against 0.24 for the human composite; its correlation with the human composite is 0.60, and 0.59 within conversations (`results/eval/validity_extra.json`).

### RQ3: where the raters disagree with people

**Human tutors' messages.** When people preferred the human tutor's message over an LLM's, the judge agreed with them 43% of the time [33%, 54%] (147 composite pairs); when they preferred the LLM's, it agreed 99% of the time [97%, 100%] (203 pairs) (`results/eval/validity_extra.json`). Most of the difference follows length, since the human tutors usually wrote shorter messages:

| Composite pairs of a human tutor's and an LLM's message | Pairs (conversations) | Reward model | LLM judge |
|---|---|---|---|
| People preferred the human's, which was shorter | 108 (40) | 0.870 [0.780, 0.939] | 0.296 [0.184, 0.421] |
| People preferred the human's, which was as long or longer | 39 (28) | 0.949 [0.884, 1.000] | 0.795 [0.641, 0.941] |
| People preferred the LLM's; the human's was shorter | 181 (28) | 0.934 [0.893, 0.972] | 0.989 [0.972, 1.000] |
| People preferred the LLM's; the human's was as long or longer | 22 (7) | 0.500 [0.261, 0.688] | 0.955 [0.842, 1.000] |

The second and fourth rows are small. Read together, the rows say that most of the judge's preference for LLM messages is a preference for longer messages, though some of it remains when the human's message is as long.

**Close calls.** Both raters agree least on the closest calls. On the closest composite pairs (a 2-point gap, 311 pairs), the reward model agrees with people 0.768 [0.705, 0.831] of the time and the judge 0.469 [0.393, 0.548], which is chance. On mistake location at a 1-point gap ("Yes" against "To some extent", 264 pairs), the reward model agrees 0.633 [0.570, 0.702] of the time and the judge 0.723 [0.647, 0.792].

**Two examples.** `python eval/show_examples.py` lists the pairs behind the first row of the table above, and prints any one in full from the downloaded data.

- A student adding towel counts has just corrected a total to 12, with 4 towels per load (conversation `2721-5902970b-2112-4b4c-992d-82014d134668`). The expert tutor's seven-word reply asks the student to divide 12 by 4; people rated it Yes on all four qualities. An LLM's 33-word reply says to continue with the remaining steps without naming one; people rated it No on actionability. The judge gave the expert's message a 0.19 probability of being better.
- A student who sold lego sets keeps swapping the number sold with the number kept (conversation `145-232cdfd3-a855-443f-acd3-fc189811e0b4`). The expert asks one question that exposes the contradiction in the student's money. GPT-4's 39-word reply states a final answer, and the answer is wrong; people rated it No on mistake location, guidance and actionability. The judge gave the expert's message a 0.08 probability of being better.

## Settings, and when they were fixed

The reward model is Qwen3-1.7B with LoRA rank 16 (alpha 32, dropout 0.05) on the attention projections, learning rate 5e-5 with a cosine schedule, 16 pairs per step, at most 2,048 tokens, seed 42, and a small penalty (0.01) that keeps rewards near zero, since the Bradley-Terry loss fixes only differences between rewards. It trains for 1 epoch on each quality and 2 on the composite. The 2 epochs for the composite were set in the first training commit (2026-09-27), before any model was trained. No reason was recorded, and the setting has not changed since. The judge is Qwen3-8B loaded in 4-bit, with thinking turned off and one sentence describing each quality (`eval/judge.py`).

These settings and the judge's prompt are unchanged since the first training commit (2026-09-27), made before any model was trained or scored. The validation conversations were used only to report validation accuracy and the spread of rewards (`results/rm/*/result.json`); no setting or checkpoint was chosen with them, and the last checkpoint is the one scored. No setting was changed after any test result was seen.

## What these results cannot show

- **How often two people would agree on these pairs.** The published kappas measure agreement on single messages. Agreement on which of two messages is better could be higher or lower, so the kappas do not give a ceiling for the numbers above.
- **What teachers would say.** The human raters were the MRBench annotators and the shared-task organizers, and teaching experience was not required, so "agreement with people" means agreement with these annotators.
- **How the raters do on tutors they have not seen.** Test conversations are new, but all 9 tutors appear in both training and test pairs.
- **How LLM judges do in general.** The judge is one small model, compressed to 4 bits, with a one-sentence description of each quality. The annotators rated each message on its own, while the judge compares two.
- **Training noise.** Each reward model was trained once, so the intervals reflect only which conversations were sampled.

## Future work

In rough order of cost:

1. **Save every raw score.** The GPU stage saves, for each pair, whether each rater was right. Saving each message's reward and the judge's probability in each order would let every statistic, including the per-message ones below, run without a GPU, and would let the two GPU evaluation stages merge into one. It would also give the judge's order consistency: how often its answer changes when the two messages swap places.
2. **Rate each message in the rubric's own units.** Map each reward to Yes / To some extent / No with cut points chosen on the validation set, then report exact agreement, quadratic weighted kappa and macro-F1 for each quality. These numbers can sit next to the annotators' kappas and the BEA 2025 shared task, whose best systems reached three-class macro-F1 from 0.58 (providing guidance) to 0.72 (mistake identification) on a different test set (Kochmar et al., 2025).
3. **Check within each tutor.** Correlate the reward with people's ratings across one tutor's messages at a time (tutor fixed effects). If the reward model only knew the source, these correlations would be near zero.
4. **Hold out tutors.** Train with one tutor's messages removed and test on that tutor. This is the direct test of whether the reward model reads the message or learned the writers it saw.
5. **Give the judge a fair chance.** Give it the annotators' guidelines with level descriptions and a few rated examples, ask it to rate each message on its own as the annotators did, try a larger model, and model its choices on length difference and source together, with errors clustered by conversation.
6. **Train with several seeds** so the intervals include run-to-run variation.
7. **Get a human–human figure for pairs.** Ask the MRBench authors for the second ratings, or have two people rate a sample of test messages, and compute their pairwise agreement the same way.
8. **Apply the same checks to other automated measures of teaching talk:** test on speakers the model has not seen, and compare the model with a guess that knows only who is speaking.

## How to run

You need Python 3.11. The local steps use only the standard library and pytest; the figure needs matplotlib.

```
make data        # download MRBench, check the files' hashes, build the pairs
make check       # compile every module and run the tests
make results     # every statistic from the saved per-pair results; writes results/eval/report.json and report.txt
make figure      # results/figures/agreement.png
python eval/show_examples.py   # list example pairs; pass a conversation id and two tutors to print one
```

Training and the judge need a GPU and ran on [Modal](https://modal.com): `modal run modal_app.py::rm`, then `::judge_validity` and `::validity_extra`. Each stage takes `--smoke`, which runs it on a few pairs first. Their outputs are saved in `results/`. The per-pair file `results/eval/validity_pairs.jsonl` keeps the pair ids and each rater's answer. It leaves out the human ratings, which belong to the MRBench authors.

## Tests

`make check` runs 31 tests. Each statistic has a test with an answer worked out by hand: the bootstrap's resampling of whole conversations, the bootstrap p-value, Benjamini-Hochberg, both guesses, accuracy by tutor, the length and gap splits, and Spearman with ties. The judge's order averaging is tested to cancel a pure position bias. `tests/test_prepare_data.py` builds pairs from a made-up conversation and checks that pairs point from the higher rating to the lower, that ties and identical texts are dropped, and that composite pairs need a 2-point gap.

After `make data`, the tests also check the real data: no conversation appears in two splits, "chosen" carries the better rating in the downloaded file, the saved per-pair results line up one-to-one with the pairs this code builds, and `eval/report.py` reproduces exactly, intervals included, every number the GPU stages saved in `validity.json` and `validity_extra.json`. A rebuild from a fresh download gives pair files identical to the ones the results came from. The CI workflow runs all of this on every push and fails if `make results` changes any saved file.

## Layout

```
data/download.py, prepare_data.py   fetch MRBench, check its hashes, build pairs and splits
train/common.py, reward_model.py    shared constants and prompt rendering; reward model training and scoring
eval/judge.py                       LLM judge and the first agreement check (GPU)
eval/validity_extra.py              shortcut guesses and accuracy by tutor; per-pair results (GPU)
eval/stats.py                       cluster bootstrap, paired differences, Benjamini-Hochberg, Spearman
eval/report.py                      every reported statistic, recomputed locally from the per-pair results
eval/show_examples.py               print test pairs from the downloaded data
eval/figure.py                      the figure above
modal_app.py                        GPU stages on Modal
tests/                              see above
results/                            saved outputs behind every number in this README
docs/research_log.md                how the analysis developed, by date
```

## Related work

Automated scoring in educational measurement judges a scoring model by comparing its agreement with people to the agreement between people, and by asking whether its scores depend on features outside what is being measured (Williamson, Xi & Breyer, 2012). This project applies the second question to message length and to who wrote the message. LLM judges are known to favor the first option, longer answers and their own outputs (Zheng et al., 2023; Panickssery et al., 2024); the length result here is a case of the second. Demszky et al. (2021) built an automated measure of one feature of teacher talk, uptake, and checked it against human ratings, the kind of measure these checks are meant for.

This project belongs to a larger question I work on: when can a model stand in for people in education research? [Ion and Collins-Thompson (2026a)](https://doi.org/10.1145/3774398.3811608) measure whether a classifier can tell synthetic tutoring conversations from real ones, and Ion and Collins-Thompson (2026b) set out validity criteria for replacing human data with synthetic data. [Asthana, Ion and Collins-Thompson (2026)](https://arxiv.org/abs/2609.38359) generate synthetic expert conversations against a reward built from real ones. A reward model like this one could fill that role, and a generator trained against it would inherit its shortcuts.

## Contribution

`docs/research_log.md` and the commit history show how the analysis developed, including two later checks that narrowed earlier conclusions.

I designed this project and made its analysis choices: splitting by conversation so no test conversation is seen in training, resampling whole conversations for every interval because pairs from one conversation share messages, asking the judge in both orders, and comparing each rater with guesses that never read the message. I read and checked every result. The which-tutor comparison (2026-12-09) and the length split (2026-12-10) each narrowed a conclusion I had recorded earlier, and the research log keeps both versions. I used Claude Code, an AI coding assistant, to write most of the code to my specifications and to run the jobs. The data are from Maurya et al. (2025), and the models are the open-weight Qwen3-1.7B and Qwen3-8B.

## References

Asthana, S., Ion, M., & Collins-Thompson, K. (2026). Beyond mode collapse: Generating diverse synthetic expert conversations via generative flow networks. arXiv:2609.38359. https://arxiv.org/abs/2609.38359

Demszky, D., Liu, J., Mancenido, Z., Cohen, J., Hill, H., Jurafsky, D., & Hashimoto, T. (2021). Measuring conversational uptake: A case study on student-teacher interactions. *Proceedings of ACL-IJCNLP 2021*, 1638–1653. https://doi.org/10.18653/v1/2021.acl-long.130

Ion, M., & Collins-Thompson, K. (2026a). Measuring simulation fidelity via statistical detectability: A diagnostic framework for AI-generated tutoring conversations. *L@S '26*. https://doi.org/10.1145/3774398.3811608

Ion, M., & Collins-Thompson, K. (2026b). When can synthetic data replace human data? Validity criteria for tutoring dialogues. Coordinated paper session "Simulating student responses with LLMs: Diverse purposes, designs, and evaluation frameworks," *NCME 2027*.

Kochmar, E., et al. (2025). Findings of the BEA 2025 shared task on pedagogical ability assessment of AI-powered tutors. arXiv:2507.10579. https://arxiv.org/abs/2507.10579

Maurya, K. K., Srivatsa, K. V. A., Petukhova, K., & Kochmar, E. (2025). Unifying AI tutor evaluation: An evaluation taxonomy for pedagogical ability assessment of LLM-powered AI tutors. *Proceedings of NAACL 2025*, 1234–1251. https://doi.org/10.18653/v1/2025.naacl-long.57

Panickssery, A., Bowman, S. R., & Feng, S. (2024). LLM evaluators recognize and favor their own generations. *NeurIPS 2024*.

Williamson, D. M., Xi, X., & Breyer, F. J. (2012). A framework for evaluation and use of automated scoring. *Educational Measurement: Issues and Practice, 31*(1), 2–13. https://doi.org/10.1111/j.1745-3992.2011.00223.x

Zheng, L., Chiang, W.-L., Sheng, Y., Zhuang, S., Wu, Z., Zhuang, Y., Lin, Z., Li, Z., Li, D., Xing, E. P., Zhang, H., Gonzalez, J. E., & Stoica, I. (2023). Judging LLM-as-a-judge with MT-Bench and Chatbot Arena. *NeurIPS 2023 Datasets and Benchmarks*.
