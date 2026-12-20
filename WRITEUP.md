# First Shift

**Filippo Gombac · Stream 1 · Train It**

First Shift earned **129 more first-pass approvals than Maya** (+53.75 percentage points). On the 164 dev shifts with competing teams, Maya passed 35 and First Shift all 164. Both passed 30 forced assignments and 46 escalations. On two fictional defence desks, approvals rose from 26/60 to 60/60. The eight dev desks informed prompt design and were excluded from training.

| Context | Maya | Helper alone | First Shift | Mean corrections | Tokens/approval |
|---|---:|---:|---:|---:|---:|
| HR only | 74/240 | 146/240 | 146/240 | 2.35 | 106.73 |
| People | 102/240 | 214/240 | 214/240 | 0.65 | 42.74 |
| People and approver | 111/240 | 240/240 | 240/240 | 0.00 | 38.11 |

Corrections and cost refer to First Shift. Costs include rejected first drafts. Escalations use zero tokens. Sign-off context fixed 26 plans without changing staff.

## What did training add?

My prototype showed Qwen five proposed teams and each ranking’s count of past disagreements. The [helper’s top pick](studies/helper.py) alone matched every First Shift plan on dev. I removed both counts and proposals. With the entry’s prompts and tools held fixed, fine-tuning raised approvals from **117/240 to 240/240** and cut fallbacks from 168 to zero.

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

Rows rank everyone eligible by fewest confirmed hours, highest grade, lowest rate, most rest and highest fit. Lowercase groups show approved positions, so `ac` means first and third. Only the rate row puts each past team first. Each uppercase letter identifies one person. Two vacancies mean two IDs stand apart. Qwen’s pair costs 360, within the lead’s 450 limit. Maya’s costs 636.

## Training and limits

I fine-tuned [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) (Apache-2.0) with rank-8 LoRA. Each step rewards any remaining approved ID. Two epochs on 36 train desks used 1,169 full and 1,154 HR examples each, 198 steps total. Five fits used 0.1536 GPU-hours on an Apple M4 Pro.

With 0, 3, 6 and 12 past requests, approvals reached 132, 227, 240 and 240. Selection and spacing cut total tokens from 16,868 to 9,147. I kept all spaces on three-person choices after tighter spacing [changed the third ID](studies/README.md#history-transfer) under seven alternative histories. All five rankings fit training desk D032’s history of nine escalations and three forced teams.

## Tools

Maya checks eligibility, escalates and routes sign-off. Python selects and reuses historical ranks, maps IDs and falls back to Maya on invalid replies. Qwen chooses staff via `CTR_BASE_URL`. The drafter ignores revision notes. Codex implemented, trained and tested this entry under my direction.
