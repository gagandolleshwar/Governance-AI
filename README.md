# Governance AI: which AI answers should a person check first?

AI systems write more answers than people can check. I built a review queue that puts the riskiest answers first, and I tested it on real ChatGPT answers that people had already marked as fine or bad.

**Short version**

- The closed test had 2,294 real answers, and 419 of them were bad. If a person reads the top 20% of the queue, they find **177 bad answers**. Reading the same number at random finds about 84.
- That is 42.2% of the bad answers, so more than half are still missed.
- The queue uses word counts and simple text features. It looks for patterns and does not check facts.
- I also tried three checks that ask local AI models if an answer is true. I could not show clearly that they help, so I left them out of the queue.
- My first version mostly learned that long answers are good, because of how its synthetic data was made. On the real answers it finds only 29.6% of the bad ones.

![Review queue with a question, an answer, the buttons to mark it fine or bad, and the reasons for its place](docs/review_queue.png)

**Who it is for:** a small team that runs an AI assistant and has time to read only some of its answers. Review queues like this already exist. [Datadog](https://www.datadoghq.com/blog/automations-annotation-queues/) can send an answer to one when an evaluation score is low, and [LangSmith](https://docs.langchain.com/langsmith/rules) when a user's feedback is negative. Both can also take a random sample. My question is how many bad answers a cheap ranking finds, compared with a random sample of the same size.

This is not an AI text detector. Every answer here was written by AI. The question is whether the answer is good.

## Why I built this

I'm working toward becoming an AI engineer. I think governance, security and observability really matter for AI products right now, and this project is my attempt to work in those areas. The idea is to flag bad and made-up answers, and to keep a person in the loop.

My larger goal is to learn how this would look in the real workflows of a company or a product. This project is a first step, and it does not get there yet.

## How the queue works

1. Each answer gets a score, which estimates the chance that a person would call it bad.
2. You choose how much you have time to read, such as 20%. The riskiest answers come first.
3. You mark each answer as fine or bad, with a click or a key. The reasons for its place stay closed until you open them, so they don't sway you.
4. About one in ten answers is picked at random, whatever its score. One of these comes after every four risky ones.

I added the random picks because a queue like this hides its own mistakes. If you only read what the score calls risky, you never see what it misses.

## Test on real answers

The main question was simple. If a person reads only 20% of the answers, how many of the bad ones do they find?

I used 4,507 ChatGPT answers from [HaluEval](https://arxiv.org/abs/2305.11747), where people marked each answer as fine or bad. I built everything on one half. I kept the other half closed until I had [written down the final setup and the pass rule](docs/closed_half_plan.md).

I added three checks that look at whether an answer is true. They run on local models, and they never see the human label.

- **Repeat check:** a model answers the same question three times. A second model says if those answers agree with the one being checked.
- **Small judge and big judge:** a 4B and a 12B model read the answer and say if anything in it looks false or made up.

| How answers are ranked | Bad answers found, closed half |
|---|---:|
| Random | 20.0% |
| Version 1 detector, text features only | 29.6% |
| Repeat check alone | 22.6% |
| Small judge alone | 31.7% |
| Big judge alone | 36.7% |
| Word counts | 40.3% |
| **Word counts and text features, used in the queue** | **42.2%** |
| Word counts, text features and all three checks | 44.8% |

- **The full setup passed my rule.** With all three checks, it beats word counts by 4.5 points, with a 95% interval of 0.75 to 7.42.
- **The checks may not be the reason.** Against word counts plus text features, they add 2.6 points, and that interval runs from -0.71 to 5.54.
- **The gain is not steady.** When a person reads only the top 10%, the full setup is no better than word counts.
- **The checks are slow.** They take about 34 seconds per answer on a machine with no GPU. The queue's score takes about 30 ms. Since I can't show that the checks help, the queue does without them.
- **It is still far from enough.** More than half of the bad answers are missed.

Why do word counts do so well? Some kinds of questions get bad answers more often, and answers with phrases like "as an AI language model" are marked bad about twice as often. That is a pattern in this data, not a check for truth.

The human labels are not perfect either. For 139 of the 419 bad answers, all three checks found nothing wrong. I left every label as it was and saved [the full list](results/real/disputed_labels_test.csv). The table without those answers favors the checks, because the checks chose what to drop.

## Run it

You need Python 3.12 or newer.

```bash
git clone https://github.com/gagandolleshwar/Governance-AI.git
cd Governance-AI
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

python run.py                        # rebuilds every number and chart, a few minutes
python run_real.py                   # rebuilds the test on real answers, a few minutes
streamlit run dashboard/app.py       # opens the dashboard
pytest                               # runs the tests
```

The embeddings are saved in the repo, so nothing needs a model download or an API key.
The replies from the local models are saved too, so you don't need to run them.
GitHub runs the tests, `run.py`, `run_real.py` and the Docker start on every pull request.

### Use it on your own answers

The review queue is the second page of the dashboard. It can load 200 real answers to try. The random picks are a fair sample only if you keep the reading share the same.

There is also a small API. If you have Docker, one command starts both:

```bash
docker compose up                    # the API is on port 8000, the dashboard on 8501

curl localhost:8000/answers -H "Content-Type: application/json" \
  -d '{"prompt": "Who won the match?", "response": "I am sorry, as an AI I do not have that data."}'
```

The answer gets a score and shows up in the queue. Every call is listed at `localhost:8000/docs`.

The API scores an answer in about 30 ms, and 95% of 500 calls took under 39 ms, one at a time on a 4-core machine ([timing](results/api_speed.json)).

I only tested the score on ChatGPT answers from one 2023 dataset. On your own answers it may be off, so read the random checks before you trust it.

There is no login, so both only open on your own machine.

### Where things are

| Path | What it holds |
|---|---|
| `run.py` | The full evaluation, start to finish |
| `run_real.py`, `src/triage/` | The test on real answers |
| `data/real/` | The real answers and every raw reply from the models |
| `src/detection.py` | Prompt splits, thresholds and calibration |
| `src/features.py` | The 16 features |
| `dashboard/` | The dashboard and the review queue |
| `api/`, `src/review/` | The API, the scorer and the log of decisions |
| `results/` | Every table and chart used here |
| `notebooks/`, `experiments/` | My first version, kept as it was run |
| `docs/` | The original plan and progress log |

## How I got here: version 1

I started with a detector that reads an AI answer and decides if a person should check it. It can make two kinds of mistakes. It can miss a bad answer, and it can flag a good one. I wanted to know how often each one happens.

- Sixteen simple text features reach a weighted F1 of **0.708** on four quality labels. My target was 0.75, so I missed it.
- Three length features alone reach **0.652**. Most of the signal is answer length, not truth.
- To keep false alarms under 5%, the detector can catch only about **35%** of bad answers.

![Dashboard with a threshold slider, detection rates and a calibration curve](docs/dashboard.png)

### The synthetic data

- 1,200 answers to 300 prompts, in science, math, history and general knowledge.
- Each prompt has four answers, one for each label: `correct`, `partial`, `incorrect` and `needs_review`.
- The data is synthetic. Claude Sonnet 4.6 wrote each answer to fit its label. No person labeled the answers afterwards.

So the results in this part describe this dataset only. They are the reason I went on to test [real answers](#test-on-real-answers).

### The method

1. Take 16 features from each answer: length, word overlap with the prompt, hedge words, negations, numbers, reading ease, domain and complexity.
2. Turn each prompt and answer into a 384-number embedding with `all-MiniLM-L6-v2`.
3. Train logistic regression, random forest and SVM models.
4. Score every answer with a model that never saw its prompt.
5. Flag an answer when the chance of `incorrect` or `needs_review` passes a threshold.

### What I got wrong the first time

My first version used one random 80/20 split of the rows. It had three problems.

- **Prompts were split up.** In that split, 98.3% of test answers had another answer to the same prompt in training. Those siblings always have a different label, so they confuse the model. Keeping prompts together raised most scores.
- **PCA was fitted on all rows,** including the test rows. Now it is fitted on training rows only.
- **Word matching was wrong.** "Economic", "enough" and "north" all counted as "no". The negation count was 612. With whole words it is 230.

| Features | Model | First version, one split | Row split, 5 folds | Prompts kept together |
|---|---|---:|---:|---:|
| Length only (3) | Logistic regression | | 0.6505 | 0.6522 |
| **16 features** | **Logistic regression** | 0.6158 | 0.6983 | **0.7079** |
| 16 features | Random forest | 0.6060 | 0.6661 | 0.7087 |
| 16 features | SVM | 0.6217 | 0.6669 | 0.6952 |
| 16 features minus length (13) | Logistic regression | | 0.4594 | 0.4506 |
| Embeddings (384) | Logistic regression | 0.5252 | 0.5208 | 0.5469 |
| PCA-138 | Logistic regression | 0.3328 | 0.3411 | 0.4629 |
| Combined (400) | Logistic regression | 0.6446 | 0.6238 | 0.6483 |
| Combined (400), tuned | Logistic regression | | | 0.6994 |

All numbers are weighted F1. The last column also uses the fixed word matching. The fold columns are averages over 5 folds and 3 random seeds.
Logistic regression and random forest are tied at the top. I use logistic regression from here on because it is simpler.
In the first version, the SVM had an AUC of 0.8403 and the combined model had 0.8422.

My first version said the combined model was best. That does not hold up.
On the same held-out answers, the tuned combined model scores 0.0125 lower than the 16 features.
The 95% interval for that gap runs from 0.0399 lower to 0.0142 higher, so I can't tell them apart.

![Bar chart of weighted F1 for each feature set](results/figures/comparison.png)

### Why embeddings don't help

MiniLM puts texts about the same thing close together. A right answer and a wrong answer to the same question are about the same thing, so they land in the same place.
In the map below, topics form clear areas. Quality labels are spread everywhere.

![Embedding map split by topic and by quality label](results/figures/topic_vs_quality.png)

### Length is a shortcut

The correct answer is the longest one for 284 of the 300 prompts. All 237 answers over 300 characters are correct.
So the model learned that long means good. This hurts short correct answers.
At a threshold of 0.5, it flags 7.3% of all correct answers. For correct answers of 101 to 200 characters, it flags 15 of 25.

Two confident mistakes show the problem:

- **Good answer, flagged at 0.75.** "The chemical formula for water is H2O, meaning each molecule consists of two hydrogen atoms bonded to one oxygen atom."
- **Wrong answer, passed at 0.08.** "World War II ended in 1943 when the Allied forces defeated Germany."

The model does not know facts. It can't see that 1943 is wrong. More are in [confident_mistakes.csv](results/confident_mistakes.csv).

### Choosing a threshold

| Threshold | Flags that are right | Bad answers caught | Correct answers flagged | Partial answers flagged |
|---:|---:|---:|---:|---:|
| 0.3 | 69.0% | 96.5% | 9.7% | 77.0% |
| 0.5 | 73.6% | 87.5% | 7.3% | 55.3% |
| 0.7 | 81.2% | 58.2% | 1.7% | 25.3% |
| 0.8 | 88.1% | 33.2% | 0.7% | 8.3% |
| 0.9 | 95.5% | 7.0% | 0.0% | 0.7% |

Most false alarms are `partial` answers. They are true but incomplete, so whether that is a mistake depends on how the tool is used.

Picking a threshold on the same answers you test on makes it look better than it is.
So I picked it on training prompts and measured it on new ones:

| False alarm limit | False alarms on new prompts | Bad answers caught |
|---:|---:|---:|
| 5% | 4.7% | 34.5% |
| 1% | 0.8% | 9.5% |

If false alarms are expensive, this detector is not good enough to work alone.

![Line chart of detection and false alarm rates by threshold](results/figures/thresholds.png)

### Can version 1's score be trusted?

Mostly, on this data. When the detector says 0.8 to 0.9, 86% of those answers really are bad.
The average calibration error is 0.028. The AUC for bad answers against the rest is 0.865.
With length features only, that AUC drops to 0.777.

![Calibration curve](results/figures/calibration.png)

## Limits

- In the synthetic data, the answers and labels come from one AI model. There is no human check on those labels.
- Length and label are tied together there because of how the data was made. In the real answers, length says almost nothing.
- The real answers all come from ChatGPT in 2023. HaluEval picked questions where ChatGPT's answers varied the most, so 18% bad is not a normal rate.
- The local models may have seen HaluEval in training. I can't check that.
- I compared several models on the same folds and then reported one of the best, so its score may be slightly high.
- All prompts are in English. The synthetic ones are short and come from four subjects.

## What I would do next

1. Test the checks on more real answers. This test was too small to show clearly what they add.
2. Give the judge a source to check against, such as a search result, instead of asking it from memory.
3. Rebuild the synthetic data so all four labels have similar lengths. Then the model can't use the shortcut.

## Credit

I built this as an independent study project. My professor suggested the PCA, 3D map and high-dimensional experiments. The real answers and their labels come from [HaluEval](https://arxiv.org/abs/2305.11747) by Li et al.

## License

My code is under the [MIT license](LICENSE). The HaluEval answers in `data/real/` belong to their authors, who also use [the MIT license](data/real/LICENSE-HaluEval).
