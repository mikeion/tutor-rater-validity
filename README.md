# Do automated raters of tutoring agree with people, and for the right reasons?

This project checks whether AI models that rate tutoring messages agree with trained human raters, and whether they agree because they read the message or because of a shortcut, such as preferring longer messages or recognizing which tutor wrote one. Studies that use AI ratings in place of human coding need both answers. I compare two kinds of rater on math tutoring data: a small model trained on human ratings (a reward model) and a larger model asked to judge with no training (an LLM judge). Both are scored on conversations held out from training. Pairs from the same conversation are not independent, so every interval comes from resampling whole conversations. Each rater is also compared with two simple guesses that never read the message.

## Data

The data are [MRBench](https://github.com/kaushal0494/UnifyingAITutorEvaluation) (Maurya et al., NAACL 2025; the BEA 2025 shared task dev set). There are 313 math conversations, each stopping where a student has made a mistake. Each conversation has 8 or 9 candidate next messages from tutors: 7 LLMs, an expert human tutor and, in some conversations, a novice human tutor. People rated every message on four qualities, each as Yes / To some extent / No:

| Quality | Question the raters answered |
|---|---|
| Mistake identification | Does the tutor recognize that the student made a mistake? |
| Mistake location | Does the tutor point to where the mistake is? |
| Providing guidance | Does the tutor give useful guidance toward fixing it? |
| Actionability | Is it clear what the student should do next? |

The composite score is the sum of the four ratings (0 to 8).

The repository downloads the data from the source instead of copying it, and `data/download.py` checks the files against the hashes of the ones used for these results.

## Method

1. `data/prepare_data.py` builds pairs. For two messages in the same conversation, the one people rated higher on a quality is "chosen" and the other "rejected". Composite pairs need a gap of at least 2 points. A seeded hash of the conversation id splits the conversations 214 / 47 / 52 into train / validation / test, so no test conversation is seen in training. The composite has 4,012 training pairs and 1,039 test pairs.
2. `train/reward_model.py` trains the reward model: Qwen3-1.7B with a single-number output, fine-tuned with LoRA, which adds a small set of weights and leaves the original ones fixed. The loss is the Bradley-Terry model for paired comparisons, P(chosen preferred) = sigmoid(score_chosen − score_rejected). There is one model per quality plus one for the composite.
3. `eval/judge.py` runs the LLM judge. Qwen3-8B sees both messages and is asked which is better on the quality, with no training. LLMs tend to favor whichever option comes first, so every pair is asked in both orders and the two probabilities are averaged.
4. `eval/stats.py` handles uncertainty. Pairs from one conversation share messages, so every 95% interval comes from a cluster bootstrap that resamples whole conversations (2,000 resamples).
5. `eval/validity_extra.py` and `eval/source_baseline_check.py` compare each rater with two guesses that never read the message: "the longer message wins" and "the tutor with the better training win rate wins". A rater that does no better than the second guess could be matching people by recognizing the writer.

## Results

Agreement with human raters on the 1,039 composite test pairs (52 conversations):

| Rater | Agreement | Source |
|---|---|---|
| Reward model | 0.819 [0.777, 0.861] | `results/eval/validity.json` |
| Which-tutor guess | 0.763 [0.724, 0.806] | `results/eval/baselines.txt` |
| LLM judge | 0.679 [0.627, 0.730] | `results/eval/validity.json` |
| Longer-message guess | 0.619 [0.566, 0.670] | `results/eval/baselines.txt` |

The reward model agrees with people more often than the judge does, a paired difference of +0.140 [0.074, 0.206] (`results/eval/validity_extra.json`).

The judge favors messages written by LLMs. When people preferred the human tutor's message, the judge agreed with them 43% of the time [33%, 54%]; when people preferred the LLM's, it agreed 99% of the time [97%, 100%]. The reward model agreed 89% of the time in both cases (`results/eval/validity_extra.json`, composite, `human_vs_llm` groups; 147 and 203 pairs).

Some of the reward model's agreement may come from recognizing who wrote the message. This table compares it with the which-tutor guess on the same pairs (`results/eval/source_baseline.txt`):

| Quality | Reward model | Which-tutor guess | Difference [95% interval] |
|---|---|---|---|
| Composite | 0.819 | 0.763 | +0.056 [0.009, 0.105] |
| Actionability | 0.896 | 0.769 | +0.128 [0.076, 0.178] |
| Mistake identification | 0.922 | 0.842 | +0.080 [0.026, 0.131] |
| Providing guidance | 0.796 | 0.772 | +0.024 [−0.029, 0.074] |
| Mistake location | 0.759 | 0.783 | −0.023 [−0.080, 0.028] |

On providing guidance and mistake location, the reward model does no better than knowing who wrote the message, so on those two qualities its agreement with people may come from recognizing the source. The guess is wrong on 246 composite pairs, where the usually-worse tutor wrote the better message. The reward model still agrees with people on 66% of them [55%, 76%], so it uses information beyond which tutor wrote the message. On mistake location the untrained judge does slightly better than the reward model (0.793 vs 0.759).

Across the 435 test messages, the composite reward has a Spearman correlation of 0.60 with the human composite (0.59 within conversations) and 0.27 with message length (`results/eval/validity_extra.json`).

## How to run

You need Python 3.11. The local steps use only the standard library and pytest.

```
make data        # download MRBench and build the pairs
make check       # compile every module and run the tests
make baselines   # the no-GPU checks; writes results/eval/baselines.txt and source_baseline.txt
```

Training and the judge need a GPU and ran on [Modal](https://modal.com): `modal run modal_app.py::rm`, then `::judge_validity` and `::validity_extra`. Each stage takes `--smoke`, which runs it on a few pairs first. Their outputs are saved in `results/`. The per-pair file `results/eval/validity_pairs.jsonl` keeps the pair ids and each rater's answer. It leaves out the human ratings, which belong to the MRBench authors.

## Tests

`make check` runs 19 tests. The statistics tests in `tests/test_validity_extra.py` have answers worked out by hand. They cover the bootstrap's resampling of whole conversations, both guesses, accuracy by tutor, and Spearman with ties. `tests/test_prepare_data.py` builds pairs from a made-up conversation and checks that pairs point from the higher rating to the lower, that ties and identical texts are dropped, and that composite pairs need a 2-point gap. After `make data`, it also checks the real data: no conversation appears in two splits, "chosen" carries the better rating in the downloaded file, and the saved per-pair results line up one-to-one with the pairs this code builds.

A rebuild from a fresh download gives pair files identical to the ones the results came from, and `make baselines` reproduces the numbers above.

## Layout

```
data/download.py, prepare_data.py   fetch MRBench, build pairs and splits
train/common.py, reward_model.py    shared prompt rendering; reward model training and scoring
eval/judge.py                       LLM judge and the first agreement check
eval/stats.py                       cluster bootstrap, paired differences, Spearman
eval/validity_extra.py              shortcut guesses, accuracy by tutor, correlations
eval/source_baseline_check.py       reward model vs the which-tutor guess, pair by pair
modal_app.py                        GPU stages on Modal
tests/                              see above
results/                            saved outputs behind every number in this README
```

## Related work

This project belongs to a larger question I work on: when can a model stand in for people in education research, and how would we check? [Ion and Collins-Thompson (2026a)](https://doi.org/10.1145/3774398.3811608) measure whether a classifier can tell synthetic tutoring conversations from real ones, and Ion and Collins-Thompson (2026b) set out validity criteria for when synthetic data can replace human data. [Asthana, Ion and Collins-Thompson (2026)](https://arxiv.org/abs/2609.38359) generate synthetic expert conversations by sampling in proportion to a reward built from real conversations, because maximizing a proxy quality reward pushes generation toward the dominant style. The reward model here is the kind of proxy reward a generator could be trained against. If such a reward shared the judge's preference for LLM-written messages, a model trained to maximize it would learn that preference too.

## Contribution

`docs/research_log.md` and the commit history show how the analysis developed, including a December check that narrowed an October conclusion.

[Confirm or edit.] I designed this project: the question, the conversation-level splits, the shortcut checks and the bootstrap. I read and checked every result, including the which-tutor comparison that limits the main finding. I used Claude Code, an AI coding assistant, to write most of the code to my specifications and to run the jobs. The data are from Maurya et al. (2025), and the models are the open-weight Qwen3-1.7B and Qwen3-8B.

## References

Asthana, S., Ion, M., & Collins-Thompson, K. (2026). Beyond mode collapse: Generating diverse synthetic expert conversations via generative flow networks. arXiv:2609.38359. https://arxiv.org/abs/2609.38359

Ion, M., & Collins-Thompson, K. (2026a). Measuring simulation fidelity via statistical detectability: A diagnostic framework for AI-generated tutoring conversations. *L@S '26*. https://doi.org/10.1145/3774398.3811608

Ion, M., & Collins-Thompson, K. (2026b). When can synthetic data replace human data? Validity criteria for tutoring dialogues. Coordinated paper session "Simulating student responses with LLMs: Diverse purposes, designs, and evaluation frameworks," *NCME 2027*.

Kochmar, E., et al. (2025). Findings of the BEA 2025 shared task on pedagogical ability assessment of AI-powered tutors. arXiv:2507.10579. https://arxiv.org/abs/2507.10579

Maurya, K. K., et al. (2025). Unifying AI tutor evaluation: An evaluation taxonomy for pedagogical ability assessment of LLM-powered AI tutors. *NAACL 2025*.
