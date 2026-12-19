# First Shift

**Filippo Gombac · Stream 1 · Train It**

First Shift earned **129 more first-pass approvals than Maya** (+53.75 percentage points). Where several teams qualified, Maya passed 35/164 and First Shift 164/164. Both passed 30 forced assignments and 46 escalations. On two fictional defence desks, approvals rose from 26/60 to 60/60. The eight dev desks informed prompt design and were excluded from training.

| Context | Maya | First Shift | Mean corrections | Tokens per approval |
|---|---:|---:|---:|---:|
| HR only | 74/240 | 146/240 | 2.35 | 106.73 |
| People | 102/240 | 214/240 | 0.65 | 42.74 |
| People and approver | 111/240 | 240/240 | 0.00 | 38.11 |

Cost includes input and output tokens spent on rejected first drafts. Escalations cost zero tokens. Sign-off context fixed 26 plans without changing staff.

## How Qwen chooses

With 12 past requests the kit’s Maya prompt averaged 2,661 input tokens. First Shift averaged 45. It compares past rosters before reading approvals, keeping up to six where rankings favour different teams. Marbury Ward needs two people for 12 hours (train D001-T013). Qwen saw five examples and generated the final two letters.

```text
abd abc ac ad cg : F H GADCEB
ace bcd ce ac bd : F A DCBGHE
abc abc ab ab ab : F E HBGDCA
abd acd af bd ah : A D FHGECB
bcd abc de bd bc : D C HGEFBA
> F E
```

Rows rank everyone eligible by fewest confirmed hours, highest grade, lowest rate, most rest and highest fit. Lowercase groups show approved positions, so `ac` means first and third. Only the rate row puts every approved team first. Each uppercase letter identifies one person. Two vacancies mean two IDs stand apart. Qwen’s pair costs 360, within the team lead’s 450 limit. Maya’s costs 636.

## Training and limits

I fine-tuned [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) (Apache-2.0) with rank-8 LoRA. Each step rewards any remaining approved ID. Two epochs on 36 train desks used 1,169 full and 1,154 HR examples each, 198 steps total. Five fits used 0.1536 GPU-hours on an Apple M4 Pro.

My prototype counted past mistakes for each ranking and proposed teams. That left too little for Qwen to learn, so I removed both cues. Untuned Qwen passed 117/240 with 168 fallbacks. All 194 trained replies were valid. With 0, 3, 6 and 12 past requests, approvals reached 132, 227, 240 and 240.

Selection and spacing cut the full-history rank format from 16,868 to 9,147 tokens (45.8%). I kept all spaces on three-person choices after tighter spacing [changed the third ID](studies/README.md#history-transfer) under seven alternative histories. On training desk D032, nine escalations and three forced teams left its preference unknown.

## Tools

Maya checks eligibility, escalates and routes sign-off. Python selects and reuses historical ranks, maps IDs and falls back to Maya on invalid replies. Qwen chooses staff via `CTR_BASE_URL`. The drafter ignores revision notes. Codex implemented, trained and tested this entry under my direction.
