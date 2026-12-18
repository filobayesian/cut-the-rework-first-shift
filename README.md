# First Shift

**Cut the Rework · Stream 1 · Filippo Gombac**

First Shift uses a 3.4 MiB LoRA adapter to choose staff from Maya’s eligible roster. It compresses a desk’s last 12 decisions into five lines of evidence and generates one anonymous staff ID per vacancy.

**240/240 first-pass approvals on dev**, up from 111/240 for Maya. The full run used 4,192 tokens across 194 model calls. Maya escalated the other 46 cases. These are local development results on synthetic data.

| When the desk could choose | Requests | Maya approvals | First Shift approvals |
| --- | ---: | ---: | ---: |
| Several eligible teams | 164 | 35 | 164 |
| Exactly one eligible team | 30 | 30 | 30 |
| Escalation required | 46 | 46 | 46 |

[One-page write-up](WRITEUP.md) · [Full run](runs/compact-full/summary.json) · [People only](runs/compact-on/summary.json) · [HR only](runs/compact-off/summary.json) · [Ablations](runs/checks.json) · [Compute](compute.json)

## Reproduce the benchmark

Use Python 3.11 from the repository root. The drafter needs only the standard library and the official kit. These commands fetch the kit version used here. Its first import extracts the data.

```sh
git clone https://github.com/wolfmagdelinic-creator/cut-the-rework-kit.git kit
git -C kit checkout 5382a8fcbfef7a41fcedf3a62fc6e4aa560e31a6
unzip -oq kit/kit.zip -d kit
export PYTHONPATH="$PWD:$PWD/kit"
python3 -m unittest -v
python3 audit.py
```

The audit checks the kit data against its manifest, recomputes all six summaries and counts first-pass approvals by request type. It uses the saved run rows without loading a model.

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
python3 evaluate.py --name local-check
python3 rehearse.py
```

The following commands reproduce the training procedure. The released weights are in `adapter/`. New checkpoints remain under `.local/`. GPU kernels and random shuffles can affect retrained weights.

```sh
python3 train.py --name pilot --holdout
python3 train.py --name compact --epochs 2
python3 evaluate.py --name retrained --adapter .local/compact/epoch-2
python3 checks.py
```

Training uses the train files only. The holdout checks exact ordered alias sequences on non-escalated examples. The official scorer compares whole plans, including routing and escalation. The local model server binds only to loopback. The reported Mac checks used BF16 with merged LoRA and an independent FP16 check with unmerged LoRA. The L4 rerun is for the organisers.

Released under [Apache 2.0](LICENSE). See [NOTICE](NOTICE) for attribution and the [starter kit](https://github.com/wolfmagdelinic-creator/cut-the-rework-kit) for the challenge.
