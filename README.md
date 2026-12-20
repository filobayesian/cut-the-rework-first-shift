# First Shift

**Cut the Rework · Stream 1 · Filippo Gombac**

First Shift uses a 3.4 MiB LoRA adapter to choose staff from Maya’s eligible roster. It shows Qwen how past approved teams ranked on five attributes. For today’s shift every eligible person has a single uppercase ID. The model generates one ID per vacancy.

**240/240 first-pass approvals on dev**, up from 111/240 for Maya. All 129 additional approvals came on shifts with competing teams. The full run used **9,147 tokens** across 194 model calls with zero fallbacks, or **38.11 tokens per approved plan** counting 46 zero-token escalations. These are local results on eight synthetic development desks.

| When the desk could choose | Requests | Maya approvals | First Shift approvals |
| --- | ---: | ---: | ---: |
| Several eligible teams | 164 | 35 | 164 |
| Exactly one eligible team | 30 | 30 | 30 |
| Escalation required | 46 | 46 | 46 |

[One-page write-up](WRITEUP.md) · [Full run](runs/first-shift-full/summary.json) · [People only](runs/first-shift-on/summary.json) · [HR only](runs/first-shift-off/summary.json) · [Ablations](runs/retrieved-checks.json) · [Compute](compute.json)

## What changed the decision?

A training example from Marbury Ward illustrates the task. Maya would send the pair with the best fit to the desk manager. The desk previously preferred lower hourly rates. Qwen picked two other eligible people and the lower cost let the team lead sign. The [write-up](WRITEUP.md) shows the entire 67-token prompt and the two generated IDs.

| Check on released data | Observation |
| --- | --- |
| [Keep the prompt and remove the adapter](runs/retrieved-checks.json) | 117/240 approvals. The base model needed Maya to replace 168 unusable replies. |
| [Keep the adapter and remove history](runs/retrieved-checks.json) | 132/240 approvals. |
| [Keep the roster and exchange histories](runs/retrieved-swap.json) | On 162/164 requests with a choice, at least one other desk’s history changed the team. No swapped case has a known verdict. |
| [Test every eligible set and malformed replies](runs/policy.json) | 12,791 distinct request and team combinations, 4,867 invalid replies and 317 escalations passed policy checks across train and dev. These are offline tests with simulated outputs. |
| [Change the roster or policy inputs](runs/roster-changes/summary.json) | All 2,208 derived plans matched, including 692 profile exchanges and 511 cases with one fewer rival. These tests reuse dev requests. |
| [Compare input sizes](runs/prompt_sizes.json) | On the same 194 calls, Qwen read 45.38 input tokens on average. The starter’s Maya prompts with 12 past requests averaged 2,661.37. |

## What did training add?

Two comparisons answer different questions. **Maya is the only tool in the entry that suggests a team.** The selector compares past rosters to decide which examples to show. It never scores anyone against past approvals. When Qwen gives a usable reply, the drafter accepts any eligible set of the requested size.

The [untuned model](runs/base-first-pass.jsonl) received exactly the same 194 prompts and output limits as the [trained one](runs/first-shift-full/first_pass.jsonl). Of its 26 usable replies, 11 passed. Maya replaced 168 replies and 60 of those substitutions passed. Both systems escalated the same 46 requests before inference. This accounts for all 117 untuned approvals. Untuned Qwen gained seven approvals over Maya and lost one. All 194 replies with the adapter were valid and correct. The [offline audit](audit.py) checks the matched inputs and counts these outcomes.

### How far can a generic history counter get on its own?

The [first prototype](https://github.com/filobayesian/cut-the-rework-first-shift/blob/67a8f53ff562221d50bfd8871e64e3942de798ad/features.py) counted how often each of the five orderings disagreed with earlier approved teams. It gave the model those counts and five proposed teams. With its own adapter it passed 240/240 at 4,192 tokens (17.47 per approval). The model could achieve that score just by copying the team beside the zero. On every dev desk a single ordering had zero disagreements with the full history.

For the [standalone comparison](studies/helper.py), I took the ordering with the fewest disagreements and used its top staff directly, keeping Maya’s eligibility checks and sign-off. The count helper alone needs no model calls. It is a dev control. The submitted drafter uses neither the counts nor the proposed teams.

| First-pass approvals on 240 dev requests | Maya | Count helper alone | First Shift | Identical plans from helper and entry |
|---|---:|---:|---:|---:|
| HR only | 74 | 146 | 146 | 240 |
| People | 102 | 214 | 214 | 240 |
| People and approver | 111 | 240 | 240 | 240 |

**Fine-tuning added 123 approvals over untuned Qwen with the same input. First Shift gained zero over the standalone counter.** With only the four or five examples selected for each full-context desk, the counter still matched every plan. This benchmark therefore shows that a trained model can recover the same choices from ranks. A fixed algorithm also suffices on these desks.

With fewer examples the answer can depend on the tie rule. The [study](studies/README.md#counting-past-disagreements) reports all 120 fixed priority orders. The counter is never imported by the drafter. No hidden data enters this comparison.

## Which history does the model read?

When several teams qualify, the drafter takes a pool of 12 historical requests. The [selector](retrieval.py) looks only at their rosters and staffing requirements. It picks old shifts where different ways of ranking the staff would lead to different teams. It prioritises pairs of rankings where it has the fewest examples. The prompt builder then reads the approved teams on up to six selected shifts. On dev, seven desks used four examples and one used five. The selector never sees today’s roster or uses a past approval to choose the examples. If everyone eligible is needed, the drafter omits past choices. For these forced shifts of one to three people, it shows the list of IDs once. Qwen must still supply every ID.

**Short histories.** If only one to three past shifts distinguish the rankings and all ranking fields are available, the prompt repeats the full sequence. One appears four times. Two or three appear twice. Repetition adds no observations. On the earlier, fully spaced prompt this fixed 1,084 mistakes and introduced 157 across 29,416 [modified choices](studies/README.md#short-histories). Those cases cost 27.9% more tokens. None of the original 44 train and dev histories needed repetition.

**When the ranking fields are missing** and there is a choice, the drafter uses every usable approval in the available history. In the HR-only setting, Maya substitutes HR hours and a constant task fit. Choosing a short history using these values [dropped the score to 137/240](runs/retrieved-off/summary.json) from [146/240](runs/positions-off/summary.json). All nine net losses came from one desk. The same check for missing fields applies to any input, irrespective of desk or context setting.

## How much can we shorten each prompt?

If the request is for two people, Qwen might see `F E HBGDCA`. All eight IDs appear in order. The first two stand apart, and the remaining six run together. On one-person shifts the first ID stands alone. Every eligible person can appear in the reply. For a choice of three or more, [changing the spacing sometimes changed the third person](studies/README.md#history-transfer), so the drafter leaves all spaces in place. It does the same when ranking data are missing, because an earlier change to spacing lost one approval with HR-only records.

| Full dev format | Tokens including replies | Saved at this step |
|---|---:|---:|
| [All usable history](runs/positions-full/summary.json) | 16,868 | — |
| [Select up to six examples](runs/retrieved-full/summary.json) | 11,178 | 5,690 |
| [Omit history on forced shifts](runs/prompt_sizes.json) | 10,505 | 673 |
| List forced teams once | 10,065 | 440 |
| Separate the first three IDs | 9,383 | 682 |
| Separate as many IDs as vacancies | 8,963 | 420 |
| [Restore all spaces for choices of three or more](runs/first-shift-full/first_pass.jsonl) | 9,147 | −184 |

All seven formats yield the same staff sets on full dev. The fourth line combines the 164 choice calls from the previous format with the 30 forced calls from the final format. The cumulative saving is 45.8%. [Prompt sizes](runs/prompt_sizes.json) lists the seven rank formats in table order. To check the cost without running a model, use `python3 inspect_prompt.py --measure .local/qwen/tokenizer.json` after local setup. It counts the input tokens and adds the 343 recorded output tokens to each rank format. The starter prompts use different reply formats, so their figures cover input only.

The [format study](studies/README.md#roster-format) shows why spelling out the first few IDs matters. In 13,696 paired pilot choices, matching the spaces to headcount fixed six errors and introduced three compared with keeping the first three IDs apart. The final version agreed with the fully spaced display on all 5,740 [pairings with training histories](studies/README.md#history-transfer). Those pairings have no official verdict.

The code keeps at most sixteen sets of past ranks in memory, keyed by the entire supplied history and card. New requests always go through Maya. Each non-escalated request makes its own model call.

At all 343 recorded decoding steps, [FP16](runs/balanced-margin-mps-float16.json) and [FP32](runs/balanced-margin-cpu-float32.json) gave the highest logit to a remaining team member. The smallest lead over an outside token was 0.172 in FP16 and 0.175 in FP32. The corresponding margins were 1.05 and 1.02 for the longer all-history prompt. These differences measure scores before normalisation. Both local [exports](rehearse.py) exactly reproduced all 194 recorded replies. The organisers measure reproducibility on an L4.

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
python3 studies/helper.py
python3 stress.py
python3 sparse_study.py
python3 studies/formats/replay.py
python3 studies/transfer/replay.py
python3 inspect_prompt.py --task D001-T013
python3 inspect_prompt.py --task D001-T013 --format maya_12
```

The audit verifies the kit data and adapter hashes, recomputes all twelve summaries and replays 2,160 first-pass decisions for three prompt variants across the three views from saved model replies. It rebuilds the prompts, checks their hashes and asks the official reviewer to assess each plan. The audit runs offline without the base model. Add `--tokenizer .local/qwen/tokenizer.json` after the local setup to independently count every prompt.

The [current format](runs/retrieved-checks.json) and the earlier [fully spaced format](studies/short/prefix-after.json) use the first records in file order. A different subset can change the score. With twelve records to choose from, selection used fewer tokens than it did with six.

| Past requests available | 0 | 1 | 2 | 3 | 6 | 12 |
|---|---:|---:|---:|---:|---:|---:|
| Earlier approvals out of 240 | 136 | 176 | 219 | 227 | 240 | 240 |
| Current approvals out of 240 | 132 | 181 | 222 | 227 | 240 | 240 |
| Current first-pass tokens | 5,559 | 8,839 | 9,139 | 9,939 | 9,461 | 9,147 |

The latest official development runs in [compute.json](compute.json) are the last completed entries named `first-shift-full`, `first-shift-on` and `first-shift-off`. Their records identify the forced-team format, how many IDs are kept apart and the history cache. Earlier trials share the same names. The controls are `runs/positions-*` for all usable examples and `runs/retrieved-*` for selection even with incomplete ranking fields. Each `first_pass.jsonl` contains only first-pass calls. All tasks, including escalations, appear in `rows.jsonl`. The drafter ignores revision notes, so a missed first pass remains unresolved in the correction loop.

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

The [compute report](compute.json) covers First Shift training and evaluation, including exploratory runs and checks on modified dev cases. The entry uses epoch two of `positions`. On full dev, 8,804 input and 343 output tokens give 47.15 tokens per model call and 38.11 per approved plan, counting escalations. The report includes all five training experiments on the entrant’s Mac. These were the prototype pilot, prototype fit, intermediate fit with all candidates, pilot with ranks and final fit. Evaluation hours are reported separately. Some diagnostics ran concurrently, and the evaluation total sums their individual elapsed GPU times.

Filippo Gombac directed this solo entry. Codex implemented the code and ran training and evaluation. All fitting used synthetic training data from the kit. Development results informed design choices.

Released under [Apache 2.0](LICENSE). See [NOTICE](NOTICE) for attribution and the [starter kit](https://github.com/wolfmagdelinic-creator/cut-the-rework-kit) for the challenge.
