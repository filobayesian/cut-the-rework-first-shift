# First Shift

**Cut the Rework · Stream 1 · Filippo Gombac**

First Shift uses a 3.4 MiB LoRA adapter to choose staff from Maya’s eligible roster. The model reads where previously approved staff ranked on five attributes, then generates one anonymous ID per vacancy. Each row shows everyone eligible today.

**240/240 first-pass approvals on dev**, up from 111/240 for Maya. The full run used 16,868 tokens across 194 model calls, with zero fallbacks. Maya escalated the other 46 cases. These are local development results on synthetic data.

| When the desk could choose | Requests | Maya approvals | First Shift approvals |
| --- | ---: | ---: | ---: |
| Several eligible teams | 164 | 35 | 164 |
| Exactly one eligible team | 30 | 30 | 30 |
| Escalation required | 46 | 46 | 46 |

[One-page write-up](WRITEUP.md) · [Full run](runs/positions-full/summary.json) · [People only](runs/positions-on/summary.json) · [HR only](runs/positions-off/summary.json) · [Ablations](runs/checks.json) · [Compute](compute.json)

## What changed the decision?

A training example from Marbury Ward illustrates the task. Maya would send the pair with the best fit to the desk manager. The desk previously preferred lower hourly rates. Qwen picked two other eligible people and the lower cost let the team lead sign. The [write-up](WRITEUP.md) shows the entire 88-token prompt and the two generated IDs.

| Check on released data | Observation |
| --- | --- |
| [Keep the prompt and remove the adapter](runs/checks.json) | 117/240 approvals. The base model needed Maya to replace 163 unusable replies. |
| [Keep the adapter and remove history](runs/checks.json) | 136/240 approvals. |
| [Keep the roster and exchange histories](runs/history-swap.json) | On 162/164 requests with a choice, at least one other desk’s history changed the team. No swapped case has a known verdict. |
| [Test every eligible set and malformed replies](runs/policy.json) | 12,791 distinct request and team combinations, 4,867 invalid replies and 317 escalations passed policy checks across train and dev. These are offline tests with simulated outputs. |
| [Compare input sizes](runs/prompt_sizes.json) | On the same 194 calls, Qwen read 85.18 input tokens on average. The starter’s Maya prompts with 12 past requests averaged 2,661.37. |

The [pilot](runs/pilot.json) kept eight of the 36 training desks separate during fitting. It correctly generated all 256 non-escalated staff sets on those desks with 12 past requests. With six it generated 252. These figures exclude escalation routing and Maya fallbacks.

## Reproduce the benchmark

Use Python 3.11 from the repository root. The drafter needs only the standard library and the official kit. These commands fetch and unpack the kit version used here.

```sh
git clone https://github.com/wolfmagdelinic-creator/cut-the-rework-kit.git kit
git -C kit checkout 5382a8fcbfef7a41fcedf3a62fc6e4aa560e31a6
unzip -oq kit/kit.zip -d kit
export PYTHONPATH="$PWD:$PWD/kit"
python3 -m unittest -v
python3 audit.py
python3 inspect_prompt.py --task D001-T013
python3 inspect_prompt.py --task D001-T013 --format maya_12
```

The audit verifies the kit data and adapter hashes, recomputes all six summaries and replays the 720 first-pass decisions across the three views from saved model replies. It rebuilds the prompts, checks their hashes and asks the official reviewer to assess each plan. The audit runs offline without the base model. Add `--tokenizer .local/qwen/tokenizer.json` after the local setup to independently count every prompt.

Each `runs/positions-*/first_pass.jsonl` contains only first-pass model calls. An escalation has no entry in this file. All tasks, including escalations, appear in `rows.jsonl`. The drafter ignores revision notes, so a missed first pass remains unresolved in the correction loop.

On a CUDA host with vLLM, serve the included adapter in a separate terminal from the repository root. The base revision used locally was `7ae557604adf67be50417f59c2c2f167def9a775`.

```sh
vllm serve Qwen/Qwen2.5-0.5B-Instruct --enable-lora --lora-modules mine=./adapter \
  --revision 7ae557604adf67be50417f59c2c2f167def9a775 --dtype half --max-model-len 4096
```

Point the drafter at the server in the first terminal. Select the adapter by its served name. The drafter uses [vLLM's raw completions endpoint](https://docs.vllm.ai/en/latest/serving/online_serving/) with greedy decoding and no chat template. Pass through the [request parameters](https://github.com/vllm-project/vllm/blob/main/vllm/entrypoints/openai/completion/protocol.py) `repetition_penalty=1.0` and `add_special_tokens=false`. They keep the prompt identical to training and allow copying staff IDs without a penalty.

```sh
export CTR_BASE_URL=http://127.0.0.1:8000/v1 CTR_MODEL=mine CTR_HISTORY=12
python3 evaluate.py --external --name rerun --gpu "NVIDIA L4" --precision float16
```

The wrapper runs the official `ctr.run` on all three Maya settings. For just the main score use the following command.

```sh
python3 -m ctr.run --split dev --drafter drafter:draft --maya full --name full-rerun --gpu "NVIDIA L4"
```

## First-pass export

Put the organiser-provided `tasks_hidden.jsonl`, `desks_hidden.jsonl` and `history_hidden.jsonl` in the ignored `hidden/` directory. The first command only checks the inputs. The second is for the organisers to reproduce the export in a fresh checkout with their endpoint.

```sh
python3 predict.py --inputs hidden
python3 predict.py --inputs hidden --run-once --output .local/rerun.jsonl
python3 audit.py --inputs hidden --output .local/rerun.jsonl
```

The exporter reserves one pass, journals each result, checks eligibility and routing, and refuses to overwrite a previous export. The third command checks the saved results without invoking the model or grading them. The entrant’s default output path is `predictions_hidden.jsonl`.

## Local training and checks

On the Apple GPU used for this entry, set up a separate Python environment after the kit setup. Base weights stay in the ignored local cache. The released adapter can be evaluated without retraining.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 fetch_model.py
export HF_HUB_OFFLINE=1
python3 verify_training.py
python3 inspect_prompt.py --measure .local/qwen/tokenizer.json
python3 evaluate.py --name local-check
python3 rehearse.py
```

The following commands reproduce the training procedure. The released weights are in `adapter/`. New checkpoints remain under `.local/`. GPU kernels and random shuffles can affect retrained weights.

```sh
python3 train.py --name pilot-ranks --holdout --arms full --epochs 4
python3 check_pilot.py
python3 train.py --name positions --epochs 2 --shorten 0.25
python3 evaluate.py --name retrained --adapter .local/positions/epoch-2
```

The diagnostic scripts below use the released adapter. They write results into `runs/`. The policy suite replaces the model with test doubles.

```sh
python3 checks.py
python3 swap_history.py
python3 policy_check.py
```

Training uses the train files only. The pilot checks exact unordered staff sets on non-escalated examples with greedy decoding. The final fit samples a shorter history with probability 0.25 when more than three informative examples are available. The official scorer compares whole plans, including routing and escalation. The local model server binds only to loopback. The reported Mac checks used BF16 with merged LoRA and an independent FP16 check with unmerged LoRA. The L4 rerun is for the organisers.

## Compute

The [compute report](compute.json) covers all training and evaluation runs. The submitted adapter is the second epoch of `positions`. The `positions-full` run records 194 calls, 16,525 prompt tokens and 343 generated tokens. This is 86.95 tokens per call or 70.28 per approved plan including escalations. The local compute ledger is append-only. The report in this repository documents the entrant’s machine. Its training total includes the pilot for the original prototype, the prototype fit, an intermediate all-candidate fit, the rank-table pilot and the final fit.

Released under [Apache 2.0](LICENSE). See [NOTICE](NOTICE) for attribution and the [starter kit](https://github.com/wolfmagdelinic-creator/cut-the-rework-kit) for the challenge.
