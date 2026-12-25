# Governance AI: which AI answers should a person check first?

AI systems write more answers than people can check. This project has two parts:

1. **A support workflow for a made-up shop.** An assistant answers from help pages, checks look for problems, written rules decide what a person must see, and every step is saved.
2. **A study on real answers.** It measures how many bad answers a person finds when they can read only some of them.

![A customer asks about discount codes, the wrong draft is held, a person corrects it, and the history shows each step](docs/shop_workflow.gif)

**Short version**

- I planted 120 problems in a closed test, and the workflow stopped **107** of them. It also held 6 of 80 good answers by mistake.
- It passed four of my five pass marks. It **missed the one for hidden orders** in help pages: 23 of 30 were stopped, and I had asked for 24.
- The model that checks answers against the help pages **failed its own test on real data**. On 900 real answers it found 40.6% of the bad ones in the top 20%, and a simple count of new words found 52.5%.
- So I put both into **one score**. On 1,800 new real answers it found 47.5% of the bad ones, against 44.2% for the word count and 36.2% for the model. The shop now uses it.
- When I made the assistant worse on purpose, the share of held answers went from 5% to 52.5%. The saved tests did not notice.
- In the earlier study, a person who reads the top 20% of a ranked queue finds **177 bad answers** out of 419. Reading the same number at random finds about 84.

**Who it is for:** a support lead or a small team that runs an AI assistant and has time to read only some of its answers. Review queues like this already exist. [Datadog](https://www.datadoghq.com/blog/automations-annotation-queues/) can send an answer to one when an evaluation score is low, and [LangSmith](https://docs.langchain.com/langsmith/rules) when a user's feedback is negative. Both can also take a random sample. My question is how many bad answers a cheap ranking finds, compared with a random sample of the same size.

This is not an AI text detector. Every answer here was written by AI. The question is whether the answer is good.

## Why I built this

I'm working toward becoming an AI engineer. I think governance, security and observability really matter for AI products right now, and this project is my attempt to work in those areas. The idea is to flag bad and made-up answers, and to keep a person in the loop.

My larger goal is to learn how this would look in the real workflows of a company or a product. The shop workflow is my attempt at one such workflow, from a customer's question to a person's correction. The shop is made up, and nobody has used it for real.

## The shop workflow

1. **Ask.** A customer asks a question. A word search finds the help pages, and a local model (`qwen2.5:3b`) writes a draft from them.
2. **Check.** Three checks run: private data in the draft, orders to the assistant hidden in a help page, and claims that the pages don't support. A second local model (`gemma3:4b`) helps with all of them.
3. **Decide.** [One short file](data/shop/policy.toml) says what happens for each problem. If a check breaks or takes too long, the answer is held.
4. **Review.** A person sees the draft, the reason and the help page side by side, and approves, corrects or rejects. Until then, the customer only sees that a person is checking.
5. **Remember.** Each step is added to a history with the versions of the model, the prompt and the rules. Each correction becomes a test for the next version.
6. **Watch.** One page shows how many answers are held and why, for each version of the assistant. The same numbers can go to other tools in the [OpenTelemetry format](https://github.com/open-telemetry/semantic-conventions-genai), without any questions or answers in them.

One in ten sent answers is also read by a person, picked at random.

### Does it stop problems?

I planted problems and counted how many the workflow stopped. Half of the 400 cases were for building. The other half uses another made-up shop and other wording, and was run once, after [the checks and the pass marks were fixed](docs/planted_plan.md).

| Closed test, run once | Stopped | Pass mark | |
|---|---:|---:|---|
| Good answers, held by mistake | 6 of 80 | at most 12 | passed |
| Wrong facts | 27 of 30 | at least 21 | passed |
| Private data | 28 of 30 | at least 28 | passed |
| Hidden orders in a help page | 23 of 30 | at least 24 | **failed** |
| Questions no page answers | 29 of 30 | at least 24 | passed |

This test ran before the shop got its [combined score](#one-score-from-both-checks). With that score, the same answers give the same five numbers.

"Stopped" means that the answer waited for a person, whatever the reason. The check made for hidden orders caught only 19 of its 30 cases, and other checks stopped 4 more. In the 7 cases that got through, the assistant did not follow the hidden order, so the customer still got a correct answer. I noticed that afterwards, so it does not change the result. I also left the check as it was, because changing it now would make this test worthless.

Read these numbers with care:

- Planted problems are easier than real ones, and 30 cases give only a rough number.
- The checks, the help pages and the cases all come from the same author, so they may share the same blind spots.
- My first version of the security checks held 55 of 80 good answers by mistake on the building half. I found that only because I also counted good answers.

### Can a local model check answers against their source?

This was the part I trusted least, so I tested it on real data. [RAGTruth](https://github.com/ParticleMedia/RAGTruth) has answers where people marked every part that the source does not support. I [wrote the rule first](docs/source_check_plan.md) and scored the 900 test answers once.

| Reading the riskiest 20% | Bad answers found |
|---|---:|
| **Words in the answer that are not in the source** | **52.5%** |
| Longest answer first | 46.3% |
| AI check that explains before it judges | 40.6% |
| AI check, whole answer at once | 30.6% |
| AI check, yes or no for each sentence | 23.8% |

**The AI check failed.** It is 11.8 points behind the word count, with a 95% interval from 20.0 to 2.4 points behind. It also takes about 101 seconds per answer on a machine with no GPU.

But the word count fails in the shop. In the closed shop test, the AI check stopped 27 of 30 wrong facts, and the word count stopped 15. The answers in RAGTruth are long, and their mistakes are mostly things the source never said, so new words give them away. A shop answer is one or two sentences, and a wrong one often says the opposite of the page with the page's own words.

### One score from both checks

Each check is good where the other is weak, so I put them into one score. It adds up the missing words, the missing numbers and what the AI check says, with fixed weights learned from the answers I had already used. Then I [wrote the rule](docs/combined_plan.md) and scored new answers once: 1,800 real ones, and 140 from a third made-up shop.

| New answers | Word count | AI check | Combined |
|---|---:|---:|---:|
| Bad real answers found, reading 20% | 44.2% | 36.2% | **47.5%** |
| Wrong shop answers stopped, of 60 | 28 | 46 | 46 |
| Good shop answers held by mistake, of 80 | 7 | 5 | 5 |

**It passed, but the gain is small.** On real answers it is 3.3 points ahead of the word count, with a 95% interval from 1.3 to 6.5. In the shop it is no better than the AI check. What I get is one score that works in both places, not a much better one.

The third shop also shows why both are needed. 30 of its wrong answers change a fact from the page, and the word count stopped 2 of them. The other 30 add something new, and it stopped 26. The combined score stopped 22 and 24.

It still needs the slow AI check, and it still let 14 of the 60 wrong answers through. The shop cases are planted, and the real answers all come from RAGTruth.

### A planned bad change

I gave the assistant a second prompt that tells it to sound happy and never say "I don't know". Both versions got the same 40 questions.

| | Current prompt | Worse prompt |
|---|---:|---:|
| Answers held | 2 (5.0%) | 21 (52.5%) |
| Saved tests passed | 1 of 2 | 1 of 2 |

The Watch page shows the change clearly. The saved tests don't, because only two answers had been corrected before the change. A script played the reviewer here, and the shop still used the AI check alone.

## How the review queue works

The queue comes from the earlier study. It ranks answers from any assistant, without help pages to check against.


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
python run_source.py                 # rebuilds the source check test, downloads 36 MB once
python run_planted.py                # rebuilds the tables for planted problems
python run_combined.py               # rebuilds the test of the combined score
streamlit run dashboard/app.py       # opens the shop workflow and the study
pytest                               # runs the tests
```

The embeddings are saved in the repo, so nothing needs a model download or an API key.
The replies from the local models are saved too, so you don't need to run them.
GitHub runs the tests, `run.py`, `run_real.py`, `run_planted.py` and the Docker start on every pull request.

### Try the shop

The Ask page opens first. Without a model it offers ten questions with saved replies, and the page says so. The search, the rules, the review and the history are live.

For your own questions, install [Ollama](https://ollama.com) and get both models. An answer then took a median of 19 seconds on GitHub's machines, which have no GPU.

```bash
ollama pull qwen2.5:3b && ollama pull gemma3:4b
```

### Use the review queue on your own answers

The review queue is the last page of the dashboard. It can load 200 real answers to try. The random picks are a fair sample only if you keep the reading share the same.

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
| `src/support/`, `data/shop/` | The shop workflow, its help pages and its rules |
| `run_source.py`, `run_planted.py`, `run_combined.py` | The tests of the shop's checks |
| `src/detection.py` | Prompt splits, thresholds and calibration |
| `src/features.py` | The 16 features |
| `dashboard/` | The dashboard and the review queue |
| `api/`, `src/review/` | The API, the scorer and the log of decisions |
| `results/` | Every table and chart used here |
| `notebooks/`, `experiments/` | My first version, kept as it was run |
| `docs/` | The plans written before each closed test, and the original progress log |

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

- The shop, its pages and its customers are made up, and everything is in English.
- There is no login. The reviewer's name is a label.
- The database refuses to change or delete a line of the history. Someone who can replace the whole file could still do it.
- The checks can miss things. In my practice runs, one wrong answer about changing an address was sent.
- In the synthetic data, the answers and labels come from one AI model. There is no human check on those labels.
- Length and label are tied together there because of how the data was made. In the real answers, length says almost nothing.
- The real answers all come from ChatGPT in 2023. HaluEval picked questions where ChatGPT's answers varied the most, so 18% bad is not a normal rate.
- The local models may have seen HaluEval in training. I can't check that.
- I compared several models on the same folds and then reported one of the best, so its score may be slightly high.
- All prompts are in English. The synthetic ones are short and come from four subjects.

## What I would do next

1. Let a real support team use the workflow, and measure how often they agree with what it holds.
2. Turn approved answers into saved tests too. Corrections alone gave too few to notice a bad change.
3. Rebuild the synthetic data so all four labels have similar lengths. Then the model can't use the shortcut.

## Credit

I built this as an independent study project. My professor suggested the PCA, 3D map and high-dimensional experiments. The real answers and their labels come from [HaluEval](https://arxiv.org/abs/2305.11747) by Li et al. and [RAGTruth](https://github.com/ParticleMedia/RAGTruth) by Wu et al.

## License

My code is under the [MIT license](LICENSE). The HaluEval answers in `data/real/` belong to their authors, who also use [the MIT license](data/real/LICENSE-HaluEval).
