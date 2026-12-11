# Do automated raters of tutoring read the message, or recognize who wrote it?

This project checks two automated raters of math tutoring against human ratings and asks why they agree with people when they do: because they read the tutor's message, or because they recognize which tutor wrote it. One rater is a small open-weight model I fine-tuned on the human ratings (a *reward model*). The other is a larger model asked to judge with no training (an *LLM judge*). The code downloads a public benchmark, builds paired comparisons, trains and runs both models on a rented GPU, and recomputes every agreement statistic from saved per-pair results on a laptop, with a test for each statistic.

Each test item is a *pair*: two candidate next messages from different tutors, replying to the same student mistake, that people rated differently. People rated each message on four qualities (listed under Data), and most results use the *composite score*, the sum of the four ratings from 0 to 8. A rater *agrees with people* on a pair when it prefers the message they rated higher, so a coin flip agrees 50% of the time. No test conversation was used in training.

Each rater is also compared with the *which-tutor guess*, which never reads the message: it picks the message whose tutor won more often in the training pairs. On held-out conversations the reward model agreed with people on 82% of composite pairs, the which-tutor guess on 76% and the LLM judge on 68%. On two of the four qualities the reward model did no better than the guess. The LLM judge sided with people only 30% of the time when they preferred a human tutor's shorter message over an LLM's longer one.

Why the question matters, what earlier work found, what the results mean, future work and how this project fits my research are in [docs/background.md](docs/background.md).

## Reading the code

The steps marked GPU ran on a rented GPU through `modal_app.py`, and their outputs are saved in `results/`. Everything else runs on a laptop in under a minute.

| Step | Where to look | What it does |
|---|---|---|
| 1. Data | `data/prepare_data.py`: `build_pairs`, `split_of` | Turns the three-level ratings into pairs of messages from the same conversation, and assigns each conversation to train, validation or test by a hash of its id |
| 2. Reward model (GPU) | `train/reward_model.py`: `run` | Fine-tunes Qwen3-1.7B with a one-number output and LoRA, using the Bradley-Terry loss |
| 3. LLM judge (GPU) | `eval/judge.py`: `judge_pairs`; `eval/judge_prompt.py`: `order_average` | Reads the judge's probability of answering "A" from its scores for the next token, with the two messages in both orders |
| 4. Per-pair results (GPU) | `eval/validity_extra.py`: `run` | Saves each rater's answer on every test pair |
| 5. Guesses | `eval/guesses.py`: `tutor_prior_correct`, `length_baseline` | The two guesses that never read the message |
| 6. Statistics | `eval/stats.py` | Cluster bootstrap over conversations, paired p-values, Benjamini-Hochberg, Spearman |
| 7. Report | `eval/report.py`: `quality_report` | Every agreement statistic in this README, recomputed from the saved per-pair results |
| 8. Tests | `tests/` | Answers worked out by hand, and an exact match with the numbers the GPU stages saved |

## How to run

You need Python 3.11. Run every command from the repository root. The local steps use only the standard library and pytest; the figures need matplotlib.

```
make data        # download MRBench, check the files' hashes, build the pairs
make check       # compile every module and run the tests
make results     # every agreement statistic from the saved per-pair results; writes results/eval/report.json and report.txt
make figure      # results/figures/agreement.png and length.png
python -m eval.show_examples   # list example pairs; pass a conversation id and two tutors to print one
```

Training and the judge need a GPU and ran on [Modal](https://modal.com): `modal run modal_app.py::rm`, then `::judge_validity` and `::validity_extra`. Each stage takes `--smoke`, which runs it on a few pairs first. Their outputs are saved in `results/`. The per-pair file `results/eval/validity_pairs.jsonl` keeps the pair ids and each rater's answer. It leaves out the human ratings, which belong to the MRBench authors.

## Research questions and answers

### RQ1. How much of the human ratings can a guess predict without reading the message?

Knowing only which tutor wrote each message, and which tutor usually won in training, picks the message people rated higher in 76% of composite test pairs, and in 77% to 84% of pairs on each quality. "The longer message wins" gets 62%.

### RQ2. Do the two raters do better than that guess?

The reward model does on the composite score: 82% against the guess's 76%, a difference of 5.6 points (95% interval 0.9 to 10.5; adjusted p = 0.032). It also beats the guess on actionability and mistake identification. On providing guidance and mistake location it does no better than the guess, and on mistake location it is at chance (52%) on the pairs where the guess is wrong. The judge does worse than the guess: 68% on the composite, 8.4 points below it (1.3 to 15.3 below; adjusted p = 0.033).

### RQ3. Why does the judge do worse?

Mostly because it prefers longer messages. It prefers the longer message in 71% of composite pairs, while people and the reward model do in 62%. When people preferred a human tutor's shorter message over an LLM's longer one (108 pairs), the judge sided with them 30% of the time and the reward model 87%. When people preferred the LLM's longer message, the judge sided with them 99% of the time.

![Bar chart: share of 1,039 composite test pairs where each rater or guess picks the message people rated higher. Reward model 82%, which-tutor guess 76%, LLM judge 68%, longer-message guess 62%, coin flip 50%.](results/figures/agreement.png)

The gray bars never read the message. A rater that only recognized who wrote each message could score as high as the which-tutor guess. The reward model scores 6 points higher, and that part of its agreement cannot come from recognizing the writer.

![Bar chart: on composite pairs of a human tutor's message and a longer LLM message, how often each rater sides with people. People preferred the human's message (108 pairs): reward model 87%, LLM judge 30%, guess that picks the longer message 0%. People preferred the LLM's message (181 pairs): reward model 93%, LLM judge 99%, longer-message guess 100%.](results/figures/length.png)

In every pair here the LLM's message is the longer one, so a rater that picked the longer message would score 0% in the first group and 100% in the second, like the gray bars. The judge is close to that pattern: it picks the LLM's longer message in 70% of the pairs where people preferred the human's. The reward model sides with people in both groups. Because the longer message is always the LLM's here, this figure alone cannot separate a preference for length from a preference for LLM-written messages; the table under RQ3 in Results separates them.

## Data

The data are [MRBench](https://github.com/kaushal0494/UnifyingAITutorEvaluation) (Maurya et al., NAACL 2025) and the BEA 2025 shared task development set built from it. There are 313 math conversations, each stopping where a student has made a mistake. Each conversation has 8 or 9 candidate next messages: one from each of 7 LLMs, one from an expert human tutor and, in some conversations, one from a novice human tutor. People rated every message on four qualities, each as Yes, To some extent or No:

| Quality | Question the human raters answered |
|---|---|
| Mistake identification | Does the tutor recognize that the student made a mistake? |
| Mistake location | Does the tutor point to where the mistake is? |
| Providing guidance | Does the tutor give useful guidance toward fixing it? |
| Actionability | Is it clear what the student should do next? |

The shared-task organizers rated the 300 shared-task conversations, following the MRBench guidelines (Kochmar et al., 2025, §4). MRBench's own ratings came from four trained annotators, each with at least a graduate degree in computer science; teaching experience was not required (Maurya et al., 2025, §4.2). Where two annotators rated the same messages independently, MRBench reports an average Cohen's kappa of 0.71 (40 conversations; §5.2) and the shared task an average Fleiss' kappa of 0.65 (200 conversations; §4). The released files carry one rating per message.

The repository downloads the data from the source instead of copying it (the source has no license file), and `data/download.py` stops if the files differ from the ones these results used.

## Methods

Each step names its script, and the equations show what each model computes and how to read its numbers.

### Pairs (`data/prepare_data.py`)

Each conversation $`c`$ ends where a student has made a mistake; call the conversation so far $`x_c`$. Each candidate next message $`m`$ has a human rating on each quality $`q`$, and the composite score is their sum:

```math
y_q(m) \in \{0, 1, 2\}\ \ (\text{No},\ \text{To some extent},\ \text{Yes}), \qquad y(m) = \sum_{q} y_q(m) \in \{0, 1, \dots, 8\}.
```

A pair for quality $`q`$ is two messages from different tutors in the same conversation, $`m^+`$ and $`m^-`$, with $`y_q(m^+) > y_q(m^-)`$. Messages rated the same are not paired, and neither are identical texts. Composite pairs need $`y(m^+) - y(m^-) \ge 2`$. Both messages in a pair answer the same student at the same moment, so the comparison holds the conversation fixed, and it is the comparison the judge is asked to make.

A seeded hash of the conversation id assigns each conversation to train, validation or test (214, 47 and 52 conversations), so all pairs from one conversation land in the same split. The composite has 4,012 training pairs and 1,039 test pairs.

### Agreement

For test pair $`i`$, let $`a_i = 1`$ if a rater prefers $`m_i^+`$ and $`a_i = 0`$ if it prefers $`m_i^-`$. Agreement is the mean $`\bar a = \frac{1}{n}\sum_i a_i`$, the share of pairs on which the rater sides with people. The two guesses below can tie (equal length, or equal win rates); a tie scores $`a_i = 0.5`$, what a coin flip would get on average.

### Reward model (`train/reward_model.py`)

The reward model gives each message one number, its *reward* $`r(x_c, m)`$, and assumes that the chance people prefer one message to another depends only on the difference between their rewards:

```math
P\big(m^+ \text{ preferred to } m^- \mid x_c\big) = \sigma\big(r(x_c, m^+) - r(x_c, m^-)\big), \qquad \sigma(z) = \frac{1}{1 + e^{-z}}.
```

This is the Bradley-Terry model for paired comparisons (Bradley & Terry, 1952): logistic regression on the difference between two scores. It has the same form as the Rasch model, where the chance of a correct answer depends on the difference between a person's ability and an item's difficulty.

To compute a reward, the text (a fixed instruction, the conversation, then the message) goes through Qwen3-1.7B. Let $`h(x_c, m)`$ be the model's final hidden state at the last token, a vector that summarizes the whole text. The reward is a weighted sum of its entries:

```math
r(x_c, m) = w^\top h(x_c, m).
```

The weights $`w`$ are learned from the pairs. Training also adjusts the language model so that $`h`$ carries what predicts the ratings. It does this with LoRA (Hu et al., 2022): each attention weight matrix $`W`$ is replaced by $`W + \tfrac{\alpha}{k} BA`$, where $`B`$ and $`A`$ are thin matrices of rank $`k = 16`$ and $`\alpha = 32`$. The original $`W`$ stays fixed; only $`A`$, $`B`$ and $`w`$ are trained. The model sees the conversation and the message text, never the tutor's name.

Training minimizes the average over training pairs of

```math
-\log \sigma\big(r_i^+ - r_i^-\big) \;+\; \lambda \big(r_i^+ + r_i^-\big)^2, \qquad \lambda = 0.01,
```

where $`r_i^+`$ and $`r_i^-`$ are the rewards of the two messages in pair $`i`$. The first term is the Bradley-Terry negative log-likelihood, so this is maximum likelihood with a small penalty. The penalty is there because adding the same constant to every reward leaves every probability unchanged: the data fix the differences between rewards and not their level. Pulling each pair's two rewards toward summing to zero fixes the level near 0.

Only differences between rewards mean anything. If two messages in the same conversation differ by $`d`$ in reward, the model's odds that people prefer the higher one are $`e^{d}`$ to 1:

| Reward difference $`d`$ | Odds $`e^d`$ | Model's probability that people prefer the higher-reward message |
|---|---|---|
| 0 | 1 | 50% |
| 1 | 2.7 | 73% |
| 2 | 7.4 | 88% |
| 3 | 20 | 95% |

On validation messages the composite rewards have a standard deviation of 1.64 (`results/rm/composite/result.json`), so for two messages one standard deviation apart the model gives an 84% chance that people prefer the higher one. Each quality has its own model and its own scale. These probabilities are the model's own: this project does not check whether they are calibrated, that is, whether pairs given 88% are preferred 88% of the time. Agreement uses only which reward is higher.

### LLM judge (`eval/judge_prompt.py`, `eval/judge.py`)

Qwen3-8B, stored with 4-bit weights to fit on the GPU, gets the conversation, the two messages labeled A and B, and a one-sentence question about the quality (for mistake location: "Does the tutor point to where in the student's work the mistake is?"). It is asked to answer with one letter. Instead of letting it write an answer, the code reads the model's scores (logits) $`\ell_A`$ and $`\ell_B`$ for the next token being "A" or "B", and turns them into a probability:

```math
p = \frac{e^{\ell_A}}{e^{\ell_A} + e^{\ell_B}}.
```

LLM judges tend to favor an answer for its position (Zheng et al., 2023). So every pair is asked twice: once with $`m^+`$ as A, giving $`p_1`$, and once with $`m^-`$ as A, giving $`p_2`$. The judge's probability that $`m^+`$ is better is the average over the two orders:

```math
\hat p = \tfrac12 \big(p_1 + (1 - p_2)\big).
```

Suppose the judge adds the same amount $`b`$ to whichever message comes first, so $`p_1 = s + b`$ and $`p_2 = (1 - s) + b`$. Then $`\hat p = s`$ and the position effect cancels (`tests/test_judge_prompt.py` checks this). The judge agrees with people on a pair when $`\hat p > 0.5`$. It has no trained weights; the prompt and the model fix its behavior.

### The two guesses (`eval/guesses.py`)

Neither guess reads the message. The *longer-message guess* prefers the message with more words. The which-tutor guess uses one number per tutor and quality, the tutor's win rate in the training pairs:

```math
w_q(t) = \frac{\text{number of training pairs on quality } q \text{ that tutor } t \text{ won}}{\text{number of training pairs on quality } q \text{ that include tutor } t}.
```

It prefers the message whose tutor has the higher win rate. With nine tutors and five outcomes (four qualities and the composite), that is 45 numbers, all estimated from training conversations. The guess's agreement measures how much of the human ratings the writer alone predicts.

A rater that ranked messages only by these win rates would score 1 on every pair where the guess is right and 0 on every pair where it is wrong. So the pairs where the guess is wrong are the test: there the better message came from the usually-worse tutor, and a rater has to use something other than the writer to do better than chance.

### Uncertainty and tests (`eval/stats.py`)

The 1,039 composite test pairs come from 52 conversations. Pairs from one conversation share messages and the same student mistake, so they are not independent, and treating them as 1,039 independent observations would make the intervals too narrow. Every interval therefore comes from a cluster bootstrap: draw 52 conversations at random, with replacement, from the 52 test conversations; compute agreement on all of their pairs; repeat 2,000 times; and take the 2.5th and 97.5th percentiles of the 2,000 values as the 95% interval.

Two raters (or a rater and a guess) are compared on the same pairs. The per-pair difference $`d_i = a_i^{(1)} - a_i^{(2)}`$ is 1, 0 or −1 (or ±0.5 when a guess ties), and its mean is the difference in agreement. The same resampling gives its interval and a two-sided p-value for no difference:

```math
p = \min\left(1,\ \frac{2\,\big(\min\{\#(\bar d^{*} \le 0),\ \#(\bar d^{*} \ge 0)\} + 1\big)}{B + 1}\right), \qquad B = 2000,
```

where $`\bar d^{*}`$ is the mean difference in one resample. This is close to the smallest level at which the percentile interval would leave out zero. It cannot go below $`2/2001 \approx 0.001`$, which the report prints as "< 0.001".

Each comparison is made on five outcomes, so its five p-values are adjusted with the Benjamini-Hochberg procedure (Benjamini & Hochberg, 1995). Sort them as $`p_{(1)} \le \dots \le p_{(5)}`$; the adjusted value of $`p_{(k)}`$ is $`\min_{j \ge k} 5\,p_{(j)}/j`$. Calling adjusted values below 0.05 findings keeps the expected share of false findings among them at 5% or less. Bonferroni would instead control the chance of any false finding, and would be more conservative.

For the composite reward model, the report also gives Spearman rank correlations, across the 435 test messages, of the reward with the human composite score and with message length, pooled and averaged within conversations.

### Why open-weight models

Training a reward model adds the weights $`w`$ and the LoRA matrices to the language model and fits them by maximum likelihood, which needs the model's weights. Reading the judge's probabilities needs its logits for "A" and "B". With open weights both run on one rented GPU: the composite reward model trained in 77 minutes on an NVIDIA L4 (`results/rm/composite/result.json`). Anyone can download the same models to rerun the results, and the same setup could score classroom or tutoring transcripts without sending them to an outside company.

## Results

All numbers are in `results/eval/report.txt` (readable) and `results/eval/report.json`, unless another file is named.

### RQ1 and RQ2: agreement, and the two guesses

| Quality | Test pairs | Reward model | LLM judge | Which-tutor guess | Longer-message guess |
|---|---|---|---|---|---|
| Composite | 1,039 | 0.819 [0.777, 0.861] | 0.679 [0.627, 0.730] | 0.763 [0.724, 0.806] | 0.619 [0.566, 0.670] |
| Mistake identification | 512 | 0.922 [0.867, 0.963] | 0.893 [0.835, 0.945] | 0.842 [0.789, 0.899] | 0.750 [0.663, 0.826] |
| Mistake location | 768 | 0.759 [0.702, 0.815] | 0.793 [0.731, 0.847] | 0.783 [0.739, 0.829] | 0.659 [0.595, 0.724] |
| Providing guidance | 873 | 0.796 [0.749, 0.844] | 0.691 [0.631, 0.753] | 0.772 [0.735, 0.812] | 0.656 [0.599, 0.713] |
| Actionability | 878 | 0.896 [0.857, 0.931] | 0.626 [0.576, 0.679] | 0.769 [0.725, 0.813] | 0.564 [0.510, 0.624] |

Each rater compared with the which-tutor guess on the same pairs, with 95% intervals and Benjamini-Hochberg adjusted p-values:

| Quality | Reward model − guess | Adjusted p | LLM judge − guess | Adjusted p |
|---|---|---|---|---|
| Composite | +0.056 [0.009, 0.105] | 0.032 | −0.084 [−0.153, −0.013] | 0.033 |
| Actionability | +0.128 [0.076, 0.178] | 0.005 | −0.142 [−0.207, −0.072] | 0.005 |
| Mistake identification | +0.080 [0.026, 0.131] | 0.010 | +0.051 [−0.011, 0.113] | 0.156 |
| Providing guidance | +0.024 [−0.029, 0.074] | 0.417 | −0.081 [−0.143, −0.019] | 0.015 |
| Mistake location | −0.023 [−0.080, 0.028] | 0.417 | +0.010 [−0.055, 0.067] | 0.780 |

Agreement on the pairs where the guess is wrong (chance = 0.5; a rater that ranked messages only by the tutors' win rates would score 0):

| Quality | Pairs | Reward model | LLM judge |
|---|---|---|---|
| Composite | 246 | 0.659 [0.552, 0.759] | 0.606 [0.495, 0.697] |
| Actionability | 203 | 0.833 [0.743, 0.910] | 0.567 [0.456, 0.673] |
| Mistake identification | 81 | 0.704 [0.541, 0.838] | 0.716 [0.515, 0.875] |
| Providing guidance | 199 | 0.653 [0.548, 0.755] | 0.523 [0.415, 0.634] |
| Mistake location | 167 | 0.515 [0.401, 0.636] | 0.575 [0.440, 0.705] |

On the composite, actionability and mistake identification, the reward model beats the guess and stays above chance where the guess is wrong, so it uses information beyond the writer. On providing guidance it is above chance where the guess is wrong but no better than the guess overall. On mistake location it is no better overall and at chance where the guess is wrong, so on that quality its agreement with people may come from recognizing the writer. The judge's interval leaves out chance on these pairs only for mistake identification.

The reward model agrees with people more often than the judge on the composite (+0.140 [0.074, 0.206], adjusted p = 0.002), providing guidance (+0.105) and actionability (+0.270). On mistake identification and mistake location the two cannot be told apart.

### RQ3: length, and human tutors' messages

Among composite test pairs whose messages differ in length (1,017), people rated the longer message higher 0.621 [0.568, 0.673] of the time. The reward model prefers the longer message at the same rate, 0.619 [0.568, 0.669], and the judge 0.713 [0.668, 0.756] of the time. Across the 435 test messages, the composite reward's Spearman correlation with length is 0.27, against 0.24 for the human composite; its correlation with the human composite is 0.60 pooled and 0.59 within conversations (`results/eval/validity_extra.json`).

When people preferred the human tutor's message over an LLM's, the judge agreed with them 43% of the time [33%, 54%] (147 composite pairs); when they preferred the LLM's, it agreed 99% of the time [97%, 100%] (203 pairs) (`results/eval/validity_extra.json`). Splitting those pairs by which message is shorter:

| Composite pairs of a human tutor's and an LLM's message | Pairs (conversations) | Reward model | LLM judge |
|---|---|---|---|
| People preferred the human's, which was shorter | 108 (40) | 0.870 [0.780, 0.939] | 0.296 [0.184, 0.421] |
| People preferred the human's, which was as long or longer | 39 (28) | 0.949 [0.884, 1.000] | 0.795 [0.641, 0.941] |
| People preferred the LLM's; the human's was shorter | 181 (28) | 0.934 [0.893, 0.972] | 0.989 [0.972, 1.000] |
| People preferred the LLM's; the human's was as long or longer | 22 (7) | 0.500 [0.261, 0.688] | 0.955 [0.842, 1.000] |

The second and fourth rows are small. Read together, the rows say that most of the judge's preference for LLM messages is a preference for longer messages, though some of it remains when the human's message is as long.

Both raters agree least with people on the closest calls. On composite pairs with a 2-point gap (311 pairs), the reward model agrees with people 0.768 [0.705, 0.831] of the time and the judge 0.469 [0.393, 0.548], which is chance. On mistake location at a 1-point gap ("Yes" against "To some extent", 264 pairs), the reward model agrees 0.633 [0.570, 0.702] of the time and the judge 0.723 [0.647, 0.792].

`python -m eval.show_examples` lists the pairs behind the first row of the table above, and prints any one in full from the downloaded data. Two of them:

- A student adding towel counts has just corrected a total to 12, with 4 towels per load (conversation `2721-5902970b-2112-4b4c-992d-82014d134668`). The expert tutor's seven-word message asks the student to divide 12 by 4; people rated it Yes on all four qualities. An LLM's 33-word message says to continue with the remaining steps without naming one; people rated it No on actionability. The judge gave the expert's message a 0.19 probability of being better.
- A student who sold lego sets keeps swapping the number sold with the number kept (conversation `145-232cdfd3-a855-443f-acd3-fc189811e0b4`). The expert asks one question that exposes the contradiction in the student's money. GPT-4's 39-word message states a final answer, and the answer is wrong; people rated it No on mistake location, guidance and actionability. The judge gave the expert's message a 0.08 probability of being better.

## Settings, and when they were fixed

The reward model is Qwen3-1.7B with LoRA rank 16 (alpha 32, dropout 0.05) on the attention projections, learning rate 5e-5 with a cosine schedule, 16 pairs per step, at most 2,048 tokens, seed 42, and the centering penalty $`\lambda = 0.01`$. It trains for 1 epoch on each quality and 2 on the composite. When the settings were fixed in the first training commit (2026-09-27), the composite model was to be the reward for training a tutoring model with reinforcement learning, in code since removed (`docs/research_log.md`). It was the model a policy would be trained against, so I gave it a second pass over the data. Its validation loss kept falling through the second epoch, from 0.428 at epoch 1.2 to 0.414 at epoch 2 (`results/rm/composite/result.json`). I did not train a one-epoch composite model to compare. The judge is Qwen3-8B loaded in 4-bit, with thinking turned off and one sentence describing each quality (`eval/judge_prompt.py`).

These settings and the judge's prompt are unchanged since the first training commit (2026-09-27), made before any model was trained or scored. The validation conversations were used only to report validation accuracy and the spread of rewards (`results/rm/*/result.json`); no setting or checkpoint was chosen with them, and the last checkpoint is the one scored. No setting was changed after any test result was seen.

## What these results cannot show

- How often two people would agree on these pairs. The published kappas measure agreement on single messages. Agreement on which of two messages is better could be higher or lower, so the kappas do not give a ceiling for the numbers above.
- What teachers would say. The human raters were the MRBench annotators and the shared-task organizers, and teaching experience was not required, so "agreement with people" means agreement with these annotators.
- How the raters do on tutors they have not seen. Test conversations are new, but all 9 tutors appear in both training and test pairs.
- How LLM judges do in general. The judge is one small model, compressed to 4 bits, with a one-sentence description of each quality. The annotators rated each message on its own, while the judge compares two.
- Whether the reward model's probabilities are calibrated. Agreement uses only which reward is higher.
- Training noise. Each reward model was trained once, so the intervals reflect only which conversations were sampled.

## Tests

`make check` runs 31 tests. Each statistic has a test with an answer worked out by hand: the bootstrap's resampling of whole conversations, the bootstrap p-value, Benjamini-Hochberg, both guesses, accuracy by tutor, the length and gap splits, and Spearman with ties. The judge's order averaging is tested to cancel a pure position bias. `tests/test_prepare_data.py` builds pairs from a made-up conversation and checks that pairs point from the higher rating to the lower, that ties and identical texts are dropped, and that composite pairs need a 2-point gap.

After `make data`, the tests also check the real data: no conversation appears in two splits, "chosen" carries the better rating in the downloaded file, the saved per-pair results line up one-to-one with the pairs this code builds, and `eval/report.py` reproduces exactly, intervals included, every number the GPU stages saved in `validity.json` and `validity_extra.json`. A rebuild from a fresh download gives pair files identical to the ones the results came from. The CI workflow runs all of this on every push and fails if `make results` changes any saved file.

## Layout

The files marked GPU import torch and run only on Modal. Everything else runs on a laptop.

```
data/download.py          fetch MRBench and check its hashes
data/prepare_data.py      build the pairs and the train / validation / test split
train/common.py           shared constants, file locations and the text the models read
train/reward_model.py     train and score the reward models (GPU)
eval/judge_prompt.py      the judge's questions, its prompt and the order averaging
eval/judge.py             run the judge and the reward models on the test pairs (GPU)
eval/validity_extra.py    save each rater's answer on every test pair (GPU)
eval/guesses.py           the two guesses that never read the message, and agreement by tutor
eval/stats.py             cluster bootstrap, paired differences, Benjamini-Hochberg, Spearman
eval/report.py            every agreement statistic, from the saved per-pair results
eval/show_examples.py     print test pairs from the downloaded data
eval/figure.py            the two figures above
modal_app.py              the GPU stages on Modal
tests/                    see above
results/                  saved outputs behind the results
docs/research_log.md      how the analysis developed, by date
docs/background.md        why the question matters, earlier work, future work
```

## Contribution

`docs/research_log.md` and the commit history show how the analysis developed, including two later checks that narrowed earlier conclusions.

I designed this project and made its analysis choices: splitting by conversation so no test conversation is seen in training, resampling whole conversations for every interval because pairs from one conversation share messages, asking the judge in both orders, and comparing each rater with guesses that never read the message. I read and checked every result. The which-tutor comparison (2026-12-09) and the length split (2026-12-10) each narrowed a conclusion I had recorded earlier, and the research log keeps both versions. I used Claude Code, an AI coding assistant, to write most of the code to my specifications and to run the jobs. The data are from Maurya et al. (2025), and the models are the open-weight Qwen3-1.7B and Qwen3-8B.

## References

Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate: A practical and powerful approach to multiple testing. *Journal of the Royal Statistical Society: Series B, 57*(1), 289-300.

Bradley, R. A., & Terry, M. E. (1952). Rank analysis of incomplete block designs: I. The method of paired comparisons. *Biometrika, 39*(3/4), 324-345.

Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2022). LoRA: Low-rank adaptation of large language models. *ICLR 2022*.

Kochmar, E., et al. (2025). Findings of the BEA 2025 shared task on pedagogical ability assessment of AI-powered tutors. arXiv:2507.10579. https://arxiv.org/abs/2507.10579

Maurya, K. K., Srivatsa, K. V. A., Petukhova, K., & Kochmar, E. (2025). Unifying AI tutor evaluation: An evaluation taxonomy for pedagogical ability assessment of LLM-powered AI tutors. *Proceedings of NAACL 2025*, 1234-1251. https://doi.org/10.18653/v1/2025.naacl-long.57

Zheng, L., Chiang, W.-L., Sheng, Y., Zhuang, S., Wu, Z., Zhuang, Y., Lin, Z., Li, Z., Li, D., Xing, E. P., Zhang, H., Gonzalez, J. E., & Stoica, I. (2023). Judging LLM-as-a-judge with MT-Bench and Chatbot Arena. *NeurIPS 2023 Datasets and Benchmarks*.
