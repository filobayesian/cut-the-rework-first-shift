# First Shift

**Cut the Rework · Stream 1 · Filippo Gombac**

First Shift uses a 3.4 MiB LoRA adapter to choose staff from Maya’s eligible roster. The model reads where previously approved staff ranked on five attributes, then generates one anonymous ID per vacancy. Each row shows everyone eligible today.

**240/240 first-pass approvals on dev**, up from 111/240 for Maya. The full run used 10,505 tokens across 194 model calls, with zero fallbacks. Maya escalated the other 46 cases. These are local development results on synthetic data.

| When the desk could choose | Requests | Maya approvals | First Shift approvals |
| --- | ---: | ---: | ---: |
| Several eligible teams | 164 | 35 | 164 |
| Exactly one eligible team | 30 | 30 | 30 |
| Escalation required | 46 | 46 | 46 |

[One-page write-up](WRITEUP.md) · [Full run](runs/first-shift-full/summary.json) · [People only](runs/first-shift-on/summary.json) · [HR only](runs/first-shift-off/summary.json) · [Ablations](runs/retrieved-checks.json) · [Compute](compute.json)

## What changed the decision?

A training example from Marbury Ward illustrates the task. Maya would send the pair with the best fit to the desk manager. The desk previously preferred lower hourly rates. Qwen picked two other eligible people and the lower cost let the team lead sign. The [write-up](WRITEUP.md) shows the entire 78-token prompt and the two generated IDs.

| Check on released data | Observation |
| --- | --- |
| [Keep the prompt and remove the adapter](runs/retrieved-checks.json) | 114/240 approvals. The base model needed Maya to replace 177 unusable replies. |
| [Keep the adapter and remove history](runs/retrieved-checks.json) | 136/240 approvals. |
| [Keep the roster and exchange histories](runs/retrieved-swap.json) | On 162/164 requests with a choice, at least one other desk’s history changed the team. No swapped case has a known verdict. |
| [Test every eligible set and malformed replies](runs/policy.json) | 12,791 distinct request and team combinations, 4,867 invalid replies and 317 escalations passed policy checks across train and dev. These are offline tests with simulated outputs. |
| [Change the roster or policy inputs](runs/roster-changes/summary.json) | All 2,208 derived plans matched, including 692 profile exchanges and 511 cases with one fewer rival. These tests reuse dev requests. |
| [Compare input sizes](runs/prompt_sizes.json) | On the same 194 calls, Qwen read 52.38 input tokens on average. The starter’s Maya prompts with 12 past requests averaged 2,661.37. |

## What did training add?

The [untuned model](runs/base-first-pass.jsonl) received exactly the same 194 prompts and output limits as the [trained one](runs/first-shift-full/first_pass.jsonl). Of its 17 usable replies, seven passed. The other 177 replies triggered Maya’s fallback, which passed 61 times. Both systems escalated the same 46 requests before calling the model. This accounts for all 114 untuned approvals. Untuned Qwen improved four Maya choices and lost one. With the adapter all 194 replies were valid and correct. The [offline audit](audit.py) checks the matched inputs and counts these outcomes.

## Which history does the model read?

When several teams qualify, the drafter takes a pool of 12 historical requests. The [selector](retrieval.py) looks only at their rosters and staffing requirements. It picks old shifts where different ways of ranking the staff would lead to different teams. It prioritises pairs of rankings where it has the fewest examples. The prompt builder then reads the approved teams on up to six selected shifts. On dev, seven desks used four examples and one used five. The selector never sees today’s roster or uses a past approval to choose the examples. If the eligible staff exactly fill the request, the drafter omits past choices. Qwen still sees five complete orderings and returns one staff ID per vacancy.

**When only one to three past shifts distinguish the rankings**, the prompt repeats the whole sequence of rank groups. One appears four times. Two or three appear twice. Repetition adds no observations. Across 29,416 [paired choices](studies/README.md#short-histories) on shortened dev histories, it fixed 1,084 mistakes and introduced 157. Those cases cost 27.9% more tokens. None of the original 44 train and dev histories needed repetition. Each dev prompt stayed identical across the two versions in all three Maya settings.

**When the ranking fields are missing** and there is a choice, the drafter uses every usable approval in the available history. In the HR-only setting, Maya substitutes HR hours and a constant task fit. Choosing a short history using these values [dropped the score to 137/240](runs/retrieved-off/summary.json) from [146/240](runs/positions-off/summary.json). All nine net losses came from one desk. The same check for missing fields applies to any input, irrespective of desk or context setting.

The [original prompt](runs/positions-full/summary.json) used every informative example in the pool. It also passed all 240 requests but consumed 16,868 tokens. Selection reduced the total to [11,178](runs/retrieved-full/summary.json). Removing history on 30 forced shifts saved another 673 tokens, for a 37.7% reduction overall. The 164 requests with alternatives kept the same prompts and replies as the selection control. On six forced shifts Qwen listed the same people in a different order. All final assignments and sign-offs stayed the same.

At all 343 recorded decoding steps, both [FP16](runs/balanced-margin-mps-float16.json) and [FP32](runs/balanced-margin-cpu-float32.json) gave the highest logit to a remaining team member. At two prefixes the preferred member changed within the team. The smallest lead over an outside token was 0.48 in FP16 and 0.47 in FP32, down from 1.05 and 1.02 with the long prompt. These are logit differences. They do not measure probability. The CPU export initially failed an exact reply check. On D042-T037 and D043-T029 it listed the same required staff in a different order. The [rehearsal](rehearse.py) logs both differences and allows only permutations on forced CPU calls. All 240 final plans passed in both exports.

An [earlier pilot](runs/pilot.json) excluded eight of the 36 training desks from its fit. It got all 256 non-escalating assignments right with the selected examples, and 252 with the first six requests in file order. An earlier [selection study](studies/README.md), displaying each choice once across 13,696 alternative histories, found 31 misses with selection and 35 with all available examples. Seven errors disappeared and three new ones appeared. These histories come from 214 choices on the same eight pilot desks. They test sensitivity to the past examples and cannot establish accuracy on new desks.

## Reproduce the benchmark

Use Python 3.11 from the repository root. The drafter needs only the standard library and the official kit. These commands fetch and unpack the kit version used here.

```sh
git clone https://github.com/wolfmagdelinic-creator/cut-the-rework-kit.git kit
git -C kit checkout 5382a8fcbfef7a41fcedf3a62fc6e4aa560e31a6
unzip -oq kit/kit.zip -d kit
export PYTHONPATH="$PWD:$PWD/kit"
python3 -m unittest -v
python3 audit.py
python3 stress.py
python3 sparse_study.py
python3 inspect_prompt.py --task D001-T013
python3 inspect_prompt.py --task D001-T013 --format maya_12
```

The audit verifies the kit data and adapter hashes, recomputes all twelve summaries and replays 2,160 first-pass decisions for three prompt variants across the three views from saved model replies. It rebuilds the prompts, checks their hashes and asks the official reviewer to assess each plan. The audit runs offline without the base model. Add `--tokenizer .local/qwen/tokenizer.json` after the local setup to independently count every prompt.

The latest history comparison in [retrieved-checks.json](runs/retrieved-checks.json) includes rank repetition. With pools of 0, 1, 2, 3, 6 and 12 requests the adapter passed 136, 176, 219, 227, 240 and 240. Earlier runs displayed each approval once.

The latest runs under `runs/first-shift-*` carry `forced_history=0` in the compute report. Earlier runs with the same names showed history on forced shifts. The controls are `runs/positions-*` for all usable examples and `runs/retrieved-*` for selection even with incomplete ranking fields. Each `first_pass.jsonl` contains only first-pass model calls. An escalation has no entry in this file. All tasks, including escalations, appear in `rows.jsonl`. The drafter ignores revision notes, so a missed first pass remains unresolved in the correction loop.

The [roster checks](stress.py) also replay saved model calls offline. A profile exchange swaps every work attribute, including human context, between an approved person and another eligible person. These cases require distinct fit values so that ID tie-breaking cannot change the result. The selected team should follow the profiles. Marking a rival unavailable should preserve the original choice. Other probes change sign-off or force the result through the policy gates. These expectations come from the original approvals and the kit rules. They are separate from the organiser’s official dev and hidden results.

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
python3 audit.py --inputs hidden --output .local/rerun.jsonl --usage-log .local/hidden.usage
```

The exporter reserves one pass, journals each result, checks eligibility and routing, and refuses to overwrite a previous export. The third command checks schema, order, routing, prompt hashes and the correspondence between recorded replies and staff assignments. It makes no model calls and never grades the hidden predictions. The private call log stays outside Git. The entrant’s default output path is `predictions_hidden.jsonl`.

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
python3 rehearse.py --cpu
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
python3 margins.py
python3 margins.py --device cpu --precision float32 --gpu none
```

Training uses only the train files. People-only context removes sign-off authority, which Qwen never reads. The staff prompts match full context on all 1,169 non-escalating training examples and all 194 such dev requests. The offline tests check this with and without example selection. The pilot checks exact unordered staff sets on non-escalated examples with greedy decoding. The final fit samples a shorter history with probability 0.25 when more than three informative examples are available. The official scorer compares whole plans, including routing and escalation. The local model server binds only to loopback. The reported Mac checks used merged BF16 on the GPU, unmerged FP16 on the GPU and unmerged FP32 on the CPU. The L4 rerun is for the organisers.

## Compute

The [compute report](compute.json) covers First Shift training and evaluation, including exploratory runs and checks on modified dev cases. The submitted adapter is the second epoch of `positions`. The latest `first-shift-full` run records 194 calls, 10,162 prompt tokens and 343 generated tokens. This is 54.15 tokens per call or 43.77 per approved plan including escalations. The local compute ledger is append-only. The report in this repository documents the entrant’s machine. Its training total includes the pilot for the original prototype, the prototype fit, an intermediate all-candidate fit, the rank-table pilot and the final fit.

Filippo Gombac directed this solo entry. Codex implemented the code and ran training and evaluation. All fitting used synthetic training data from the kit. Development results informed design choices.

Released under [Apache 2.0](LICENSE). See [NOTICE](NOTICE) for attribution and the [starter kit](https://github.com/wolfmagdelinic-creator/cut-the-rework-kit) for the challenge.
