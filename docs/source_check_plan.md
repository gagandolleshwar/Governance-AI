# Plan for the source check test

Written on December 25, 2026, before any score was made on the test answers.

**Question.** Can a small local model tell when an answer is not supported by the pages it was written from?

**Data.** The question answering part of [RAGTruth](https://github.com/ParticleMedia/RAGTruth). People marked the parts of each answer that its source does not support. An answer counts as bad if it has at least one marked part.

- Building half: 600 answers to 100 questions from the training part. 197 are bad.
- Test half: 900 answers to 150 questions. 160 are bad. I have seen these counts, but no scores.

**Final setup.** `gemma3:4b` reads one sentence at a time. It copies the closest part of the source, says what differs, and gives a verdict. The answer gets the score of its worst sentence.

**Baseline to beat.** How many different words the answer uses that are in neither the source nor the question. It asks no model.

**Rule.** A person reads the riskiest 20%. The AI check passes if it finds more bad answers than the baseline, and the 95% interval of that gap is above zero. The interval comes from 2,000 redraws of the questions, with the six answers to one question kept together.

**What the building half said.**

| Building half, reading 20% | Bad answers found |
|---|---:|
| Words missing from the source | 46.9% |
| AI check, explains first (final setup) | 36.5% |
| AI check, whole answer at once | 26.9% |
| AI check, yes or no for each sentence | 22.3% |

The final setup is 10.4 points behind the baseline, with an interval from 17.2 to 3.6 points behind. **So I expect it to fail the test.** I still run it, because the rule was fixed in the design and the result should be public either way.

**If it fails.** The design says to use the count of missing words and a number check in the shop workflow, and to say that the AI check did not help. The building half of the [planted problems](planted_plan.md) says that this swap would be a problem there. That choice is written down here before the closed planted cases are run.

## Result

The test half was scored once, on December 25, 2026. **The AI check failed the rule.**

| Test half, reading 20% | Bad answers found |
|---|---:|
| Words missing from the source | 52.5% |
| AI check, explains first (final setup) | 40.6% |
| AI check, whole answer at once | 30.6% |
| AI check, yes or no for each sentence | 23.8% |

The final setup is 11.8 points behind the word count, with an interval from 20.0 to 2.4 points behind. It also takes about 101 seconds per answer on a machine with no GPU. The word count takes no time.

Two of the 16 machines for the simpler AI checks crashed at the start, before they saved anything. Those two parts were run again. No part was scored before all of them were there.

Later the same day, the two checks were put into one score. Its test is in [combined_plan.md](combined_plan.md).
