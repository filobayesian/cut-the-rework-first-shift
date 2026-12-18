# First Shift

**Filippo Gombac · Stream 1 · Train it**

All 240 plans passed first time on eight unseen development desks, including 60 fictional defence cases. The clearest comparison is the 164 requests with several eligible teams. Maya passed 35, First Shift passed 164. Both handled the 30 forced assignments and 46 escalations correctly.

| Context | Maya first pass | First Shift | Mean corrections | First-pass tokens per task |
|---|---:|---:|---:|---:|
| HR record only | 74/240 | 146/240 (60.8%) | 2.35 | 18.45 |
| People | 102/240 | 214/240 (89.2%) | 0.65 | 17.47 |
| People and approver | 111/240 | 240/240 (100%) | 0.00 | 17.47 |

## What the model sees

Take training request D001-T013. Two people are needed. Maya has already checked eligibility. Each line below pairs a count of disagreements with past approvals and the aliases of the two highest-ranked eligible people on one attribute.

```text
6 F H
6 A F
0 E F
6 A D
5 C D
> E F
```

The rows represent fewer confirmed hours, higher grade, lower hourly rate, more rest and higher task fit. Ties preserve Maya’s order. The rate ranking agreed with every informative past plan. Qwen generated `E F` after the prompt ended at `>`. It generates one alias per vacancy. Each eligible person has an alias, and the decoder accepts any valid set, including combinations absent from the rows. The code never picks a winning row.

## What training changed

I used [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) (Apache-2.0) with rank-8 LoRA on query, value and output projections. An eight-desk holdout within train preceded the final fit on all 36 training desks. Each of two epochs used 1,169 full-context and 1,154 HR-only examples, with aliases and feature rows shuffled. People-only and full give the chooser identical inputs. Loss covered only the approved aliases. The final fit took 198 steps. Both runs together used 0.033 GPU-hours on an Apple M4 Pro.

The untuned model failed the compact output format on all 194 calls and fell back to Maya. The adapter needed zero fallbacks. With 0, 1, 3, 6 and 12 past requests it scored 59.2%, 80.4%, 94.2%, 100% and 100% on dev. Twelve gives more evidence at the same 4,192 total tokens. Shuffled rosters and unmerged FP16 weights preserved the result in separate checks.

## Tools and limits

Maya handles eligibility, escalation, fit ordering and sign-off. Python computes the five rankings, counts past mismatches (capped at nine), maps IDs, checks output and falls back to Maya on invalid choices. Only the fine-tuned model chooses staff on valid calls. Inference uses the supplied model endpoint. No reviewer notes affect predictions. Codex assisted development, training and testing. All task data came from the kit.

The five rankings fit these synthetic desks unusually well. A changing preference or uninformative history can defeat this approach. On training desk D032, nine past requests escalated and three had only one possible team. Every ranking fit equally well. On dev, HR alone missed nine escalations and withholding sign-off limits cost 26 approvals.
