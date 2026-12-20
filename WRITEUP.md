# First Shift

**Filippo Gombac · Stream 1 · Train It**

First Shift earned **129 more first-pass approvals than Maya** on dev (+53.75 points). With a choice of teams, approvals rose from 35/164 to 164/164. Both passed 30 forced assignments and 46 escalations. Approvals on the two fictional defence desks rose from 26/60 to 60/60. I used all eight dev desks to refine prompts and kept them separate from the 36 training desks.

| Context | Maya | Helper alone | First Shift | Mean corrections | Tokens/approval |
|---|---:|---:|---:|---:|---:|
| HR only | 74/240 | 146/240 | 146/240 | 2.35 | 106.73 |
| People | 102/240 | 214/240 | 214/240 | 0.65 | 42.74 |
| People and approver | 111/240 | 240/240 | 240/240 | 0.00 | 38.11 |

First Shift’s costs include rejected drafts and 46 zero-token escalations. Sign-off alone fixed 26 plans.

## What did training add?

My prototype showed Qwen five teams and how often each ranking disagreed with past approvals. It passed 240/240 at 17.47 tokens per approval. The [helper’s top pick](studies/helper.py) alone also passed all 240. Qwen could just copy it. I removed the counts and proposals. Holding the new prompts and tools fixed, fine-tuning raised approvals from **117/240 to 240/240** and cut fallbacks from 168 to zero.

## How Qwen chooses

Before reading approvals, Python selects up to six of 12 past requests where rankings favour different teams. First Shift averaged 45 input tokens per call versus 2,661 for the kit’s Maya prompt. Marbury Ward needs two people for 12 hours (train D001-T013). Qwen generated the final two letters.

```text
abd abc ac ad cg : F H GADCEB
ace bcd ce ac bd : F A DCBGHE
abc abc ab ab ab : F E HBGDCA
abd acd af bd ah : A D FHGECB
bcd abc de bd bc : D C HGEFBA
> F E
```

Rows rank staff by fewest confirmed hours, highest grade, lowest rate, most rest and best fit. Lowercase letters mark past picks (`ac` means first and third). Only the rate row puts every past team first. Capitals identify everyone eligible. Qwen’s pair cost 360, under the lead’s 450 limit. Maya’s cost 636.

## Training and lessons

I fine-tuned [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) (Apache-2.0) with rank-8 LoRA. Training rewards any remaining approved ID. Each of two epochs used 1,169 full and 1,154 HR examples, for 198 steps in total. Five fits used 0.1536 GPU-hours on an Apple M4 Pro.

With 0, 3, 6 and 12 past requests, approvals reached 132, 227, 240 and 240. Tighter spacing passed all 240 but [changed one shift’s third pick](studies/README.md#history-transfer) under seven alternative histories. I restored spaces for choices of three or more at a cost of 184 tokens. Overall, selection and spacing cut tokens from 16,868 to 9,147.

**Next time** I’d score the helper alone before training and vary histories before shortening prompts. The perfect dev score hid both the shortcut and the sensitivity to spacing.

## Tools

Maya checks eligibility, escalates and routes sign-off. Python selects and reuses historical ranks, maps IDs and falls back to Maya on invalid replies. Qwen chooses staff via `CTR_BASE_URL`. The drafter ignores revision notes. Codex implemented, trained and tested this entry under my direction.
