# Background

This file goes with the [README](../README.md), which describes the data, methods and results.

## Why this question matters

Automated ratings of tutoring are used to compare AI tutors with each other and with human tutors, to give tutors and teachers feedback on their talk (Demszky et al., 2021, built such a measure for teacher uptake), and as the reward that trains AI tutors. In each use the rating stands in for a human judgment, so it needs the evidence a human-scored measure would need: that the scores reflect the quality being rated and not something else. Educational measurement calls that something else *construct-irrelevant variance* (AERA, APA & NCME, 2014). For automated scoring, Williamson, Xi and Breyer (2012) ask two questions: does the scoring model agree with people, and do its scores depend on features outside what is being measured?

The benchmark this project uses, and the shared task built on it, answer the first question with agreement scores. Agreement alone cannot tell whether a rater judged the message or took a shortcut.

A *shortcut* is a feature that predicts the human rating across many messages without being the quality that was rated. In this data the main one is the writer. In the composite training pairs, Llama-3.1-405B's message won 80% of the comparisons it was in, and Phi-3's won 9% (the win rates the which-tutor guess uses, from `data/processed/pairs_train.jsonl`). A rater that learned to recognize Phi-3's style and rank it low would agree with people on most pairs involving Phi-3 without checking whether a given message points to the student's mistake. The writer is still related to quality, since some tutors do write better messages on average. The shortcut is using the writer's average in place of judging the message itself, and it fails whenever a usually-good tutor writes a weak message, or the rater meets a tutor it has not seen. Length works the same way: people preferred the longer message in 62% of composite test pairs, so "pick the longer one" is right more often than not. Machine learning calls a model's reliance on such features *shortcut learning* (Geirhos et al., 2020).

## What earlier work found, and what it left open

MRBench (Maurya et al., 2025) had trained annotators rate the next message from seven LLMs and from human tutors in 192 math conversations, on eight pedagogical qualities. It also asked two LLMs, Prometheus2 and Llama-3.1-8B, to rate the same messages, and found that their ratings were mostly negatively correlated with the human ones (§6). The authors suggested the two models "have a limited understanding of rich pedagogical concepts."

The BEA 2025 shared task (Kochmar et al., 2025) used the same rating scheme on 300 development conversations and a separate test set. Teams built systems to predict four of the ratings, and the best three-class macro-F1 ranged from 0.58 (providing guidance) to 0.72 (mistake identification). A fifth track asked teams to identify which of nine tutors wrote a message. The best system did so with macro-F1 0.97 (§6.5); the organizers added the track because "various AI tutors have very specific tutoring and linguistic styles" (§3).

Put together, these findings raise a question I did not find tested in either paper. The ratings differ a lot by tutor, and the tutor can be recognized from the text, so a system can score well on the rating tracks by recognizing the tutor and predicting that tutor's usual rating. MRBench also reports that its LLM raters failed without testing why. Studies of LLM judges in other domains found that they favor longer answers (Zheng et al., 2023), and in this data the human tutors write the shorter messages: in 289 of the 350 composite test pairs that compare a human tutor with an LLM, the human's message is shorter. A length preference would work against human tutors.

## What this project adds

- I compare each rater with a guess that never reads the message, the *which-tutor guess*. It knows only which tutor wrote each message and how often that tutor won in the training pairs, and it is scored on the same test pairs as the two raters. A rater that judges the message itself should beat this guess. It should also do better than chance on the pairs where the guess is wrong, which are the pairs where the tutor who usually loses wrote the better message.
- I show why the prompted judge disagrees with people. Splitting its errors by which message people preferred and which message was longer shows that most of them come from preferring the longer message.
- I compare training with prompting on the same pairs: a 1.7-billion-parameter model trained on about 4,000 rated pairs against an 8-billion-parameter model with no training, with paired tests and with intervals that resample whole conversations.

## What this means

A rater's agreement with people should be read against what a guess gets without reading. Here a guess that knew only the writer reached 76%, so the trained model's 82% should be compared with that 76%. The same check applies to automated measures of classroom or coaching talk, where the writer is a teacher or coach: compare the model with a guess that knows only the speaker, and test it on speakers it has not seen.

A prompted LLM judge can favor AI tutors over human tutors because of length. This judge prefers longer messages more than people do, so it scored LLM messages above human tutors' messages even where people preferred the human's. Used as an outcome measure, it would make AI tutors look better than people rated them. Used as a reward, it would train AI tutors to write longer messages.

Training on the human ratings removed the length bias in this data: the reward model prefers the longer message about as often as people do (62%). On two of the four qualities, though, it still did no better than the guess based on who wrote the message.

## Future work

In rough order of cost:

1. Save every raw score. The GPU stage saves, for each pair, whether each rater was right. Saving each message's reward and the judge's probability in each order would let every statistic run without a GPU, would let the two GPU evaluation stages merge into one, and would give the judge's order consistency: how often its answer changes when the two messages swap places.
2. Check calibration. Group test pairs by the reward model's probability and compare it with how often people preferred the higher-reward message.
3. Rate each message in the rubric's own units. Map each reward to Yes, To some extent or No with cut points chosen on the validation set, then report exact agreement, quadratic weighted kappa and macro-F1 for each quality. These numbers can sit next to the annotators' kappas and the BEA 2025 shared task, whose best systems reached three-class macro-F1 from 0.58 to 0.72 on a different test set (Kochmar et al., 2025).
4. Check within each tutor. Correlate the reward with people's ratings across one tutor's messages at a time (tutor fixed effects). If the reward model only knew the writer, these correlations would be near zero.
5. Hold out tutors. Train with one tutor's messages removed and test on that tutor. This is the direct test of whether the reward model reads the message or learned the writers it saw.
6. Give the judge a fair chance. Give it the annotators' guidelines with level descriptions and a few rated examples, ask it to rate each message on its own as the annotators did, try a larger model, and model its choices on length difference and writer together, with errors clustered by conversation.
7. Train with several seeds so the intervals include run-to-run variation.
8. Get a human-human figure for pairs. Ask the MRBench authors for the second ratings, or have two people rate a sample of test messages, and compute their pairwise agreement the same way.
9. Apply the same checks to other automated measures of teaching talk: test on speakers the model has not seen, and compare the model with a guess that knows only who is speaking.

## Where this fits in my research

My research asks when LLM-based tools and synthetic data can support valid statistical inference, with education as the main application. I treat an LLM classifier as a measurement instrument: before its output is used as data, it has to be checked against expert judgment, the way a test is. That view comes from measurement work on teacher knowledge. I was the measurement lead on an NSF-funded project that used the MKT-G assessment of mathematical knowledge for teaching geometry, where I ran the growth and linking analyses (Bardelli et al., 2020).

The other projects ask the same question of different tools and data:

- MathMentorDB, a dataset of 200,332 math tutoring conversations reconstructed from a Discord server, so that tutoring can be studied at a scale hand coding cannot reach (Ion & Collins-Thompson, in revision).
- Bayesian models of how tutoring conversations unfold over time (Ion et al., 2025; Light, Ion & Collins-Thompson, 2026).
- Tests of whether LLM-generated tutoring conversations can stand in for real ones: how well a classifier can tell them apart, as a measure of fidelity (Ion & Collins-Thompson, 2026a), and validity criteria for replacing human data with synthetic data (Ion & Collins-Thompson, 2026b).
- Generating synthetic expert conversations by training against a reward built from real ones (Asthana, Ion & Collins-Thompson, 2026).

This project asks that question of automated raters. The answer matters for the rest of the program, because a generator trained against a reward model is pushed toward whatever that reward model favors, such as one tutor's style or longer messages.

## References

AERA, APA, & NCME (American Educational Research Association, American Psychological Association, & National Council on Measurement in Education). (2014). *Standards for educational and psychological testing*. American Educational Research Association.

Asthana, S., Ion, M., & Collins-Thompson, K. (2026). Beyond mode collapse: Generating diverse synthetic expert conversations via generative flow networks. arXiv:2609.38359. https://arxiv.org/abs/2609.38359

Bardelli, E., Ion, M., Ko, I., & Herbst, P. (2020). Who benefits from mathematics courses for teachers? An analysis of MKT-G growth during Geometry for Teachers courses. *AERA Annual Meeting*. https://doi.org/10.3102/1583884

Demszky, D., Liu, J., Mancenido, Z., Cohen, J., Hill, H., Jurafsky, D., & Hashimoto, T. (2021). Measuring conversational uptake: A case study on student-teacher interactions. *Proceedings of ACL-IJCNLP 2021*, 1638-1653. https://doi.org/10.18653/v1/2021.acl-long.130

Geirhos, R., Jacobsen, J.-H., Michaelis, C., Zemel, R., Brendel, W., Bethge, M., & Wichmann, F. A. (2020). Shortcut learning in deep neural networks. *Nature Machine Intelligence, 2*(11), 665-673.

Ion, M., & Collins-Thompson, K. (2026a). Measuring simulation fidelity via statistical detectability: A diagnostic framework for AI-generated tutoring conversations. *L@S '26*. https://doi.org/10.1145/3774398.3811608

Ion, M., & Collins-Thompson, K. (2026b). When can synthetic data replace human data? Validity criteria for tutoring dialogues. Coordinated paper session "Simulating student responses with LLMs: Diverse purposes, designs, and evaluation frameworks," *NCME 2027*.

Ion, M., & Collins-Thompson, K. (in revision). MathMentorDB: A massive dataset of authentic online mathematics tutoring dialogues.

Ion, M., Light, M., Asthana, S., & Collins-Thompson, K. (2025). Bayesian hierarchical modeling of large-scale math tutoring dialogues. *Joint Statistical Meetings*, Nashville, TN.

Kochmar, E., et al. (2025). Findings of the BEA 2025 shared task on pedagogical ability assessment of AI-powered tutors. arXiv:2507.10579. https://arxiv.org/abs/2507.10579

Light, M., Ion, M., & Collins-Thompson, K. (2026). From moves to pathways: Characterizing pedagogical discourse dynamics in online tutoring with Bayesian generative modeling. *AIED 2026*, Late-Breaking Results. https://doi.org/10.1007/978-3-032-29788-4_63

Maurya, K. K., Srivatsa, K. V. A., Petukhova, K., & Kochmar, E. (2025). Unifying AI tutor evaluation: An evaluation taxonomy for pedagogical ability assessment of LLM-powered AI tutors. *Proceedings of NAACL 2025*, 1234-1251. https://doi.org/10.18653/v1/2025.naacl-long.57

Williamson, D. M., Xi, X., & Breyer, F. J. (2012). A framework for evaluation and use of automated scoring. *Educational Measurement: Issues and Practice, 31*(1), 2-13. https://doi.org/10.1111/j.1745-3992.2011.00223.x

Zheng, L., Chiang, W.-L., Sheng, Y., Zhuang, S., Wu, Z., Zhuang, Y., Lin, Z., Li, Z., Li, D., Xing, E. P., Zhang, H., Gonzalez, J. E., & Stoica, I. (2023). Judging LLM-as-a-judge with MT-Bench and Chatbot Arena. *NeurIPS 2023 Datasets and Benchmarks*.
