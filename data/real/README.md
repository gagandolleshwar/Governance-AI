# Real answers

| File | What it holds |
|---|---|
| `halueval_general.csv.gz` | 4,507 ChatGPT answers. People marked 815 of them as bad (`bad` = 1). |
| `replies_dev.jsonl.gz`, `replies_test.jsonl.gz` | Every raw reply from the small judge and the repeat check |
| `big_judge_dev.jsonl.gz`, `big_judge_test.jsonl.gz` | Every raw reply from the big judge |

**Source.** The "general" part of [HaluEval](https://arxiv.org/abs/2305.11747) by Li et al., 2023, from the Apache-2.0 copy at [pminervini/HaluEval](https://huggingface.co/datasets/pminervini/HaluEval). `scripts/fetch_real_answers.py` rebuilds it. The labels are theirs, and I did not change any. The authors' own release is under the MIT license, saved here as `LICENSE-HaluEval`.

**Halves.** A hash of the question picks the half, so no question is in both.

**Models.** All ran on GitHub's machines with Ollama. The model ids below come from the run logs of the test half.

| Model | Id | Job |
|---|---|---|
| `qwen2.5:3b` | `357c53fb659c` | Answers each question three times |
| `gemma3:4b` | `68ceab7e468a` | Small judge, and compares the answer with the three others |
| `gemma3:12b` | `b92b218582c5` | Big judge |

**Runs.**

- First half: [50935619809](https://github.com/gagandolleshwar/Governance-AI/actions/runs/50935619809), [50936463174](https://github.com/gagandolleshwar/Governance-AI/actions/runs/50936463174), [50949313550](https://github.com/gagandolleshwar/Governance-AI/actions/runs/50949313550), [50954292966](https://github.com/gagandolleshwar/Governance-AI/actions/runs/50954292966), [50958619874](https://github.com/gagandolleshwar/Governance-AI/actions/runs/50958619874)
- Closed half: [50964321380](https://github.com/gagandolleshwar/Governance-AI/actions/runs/50964321380), [50964344637](https://github.com/gagandolleshwar/Governance-AI/actions/runs/50964344637)

A few machines stopped partway, so some parts were run again. Running a judge twice can move its score a little, because these models are compressed. On the first half, added noise of about that size did not change the results.
