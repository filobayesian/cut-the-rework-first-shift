# First Shift

**Filippo Gombac · Stream 1 · Train it**

First Shift gained 129 first-pass approvals over Maya on eight dev desks excluded from fitting. All gains came from the 164 shifts with several eligible teams. Maya passed 35 and First Shift passed 164. Both passed 30 forced assignments and 46 escalations. First Shift passed all 60 fictional defence cases.

| Context | Maya | First Shift | Mean corrections | Tokens/task¹ |
|---|---:|---:|---:|---:|
| HR only | 74/240 | 146/240 | 2.35 | 74.84 |
| People | 102/240 | 214/240 | 0.65 | 46.58 |
| People and approver | 111/240 | 240/240 | 0.00 | 46.58 |

¹ First-pass input and output, including zero-token escalations.

## What Qwen sees

Marbury Ward needs two staff. Seven of 12 past shifts offered a choice. Before reading approvals, a tool selects shifts where different rankings favour different teams. It seeks repeated evidence for each pair of rankings, usually keeping four to six examples. Training request D001-T013 shows five. Qwen’s reply follows the final marker.

```text
abd abc ac ad cg : F H G A D C E B
ace bcd ce ac bd : F A D C B G H E
abc abc ab ab ab : F E H B G D C A
abd acd af bd ah : A D F H G E C B
bcd abc de bd bc : D C H G E F B A
> F E
```

Rows order staff by fewest confirmed hours, highest grade, lowest rate, most rest and highest fit. Lowercase groups record past approvals by rank. For example, `ac` means first and third. Every group on the rate row starts at the front. Uppercase IDs cover everyone eligible today. Headcount sets the output length.

## Training and results

I used [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) (Apache-2.0) with rank-8 LoRA on query, value and output projections. The loss rewards any remaining approved ID. Training shuffled IDs, rows, history and targets, sometimes shortening history. The final fit used 36 train desks, 1,169 full and 1,154 HR examples per epoch, two epochs and 198 steps. People-only prompts match full because sign-off happens afterwards. Five fits used 0.1536 training GPU-hours on an Apple M4 Pro.

The first prototype gave Qwen five teams and disagreement counts. A unique zero exposed the choice, so I removed both. Untuned Qwen now passes 114/240 with 172 fallbacks. The adapter uses none. With pools of 0, 1, 2, 3, 6 and 12 requests it passes 136, 168, 218, 232, 240 and 240. Selection cut full-context tokens by 33.7%. With HR records alone it cost nine approvals, so the tool retains all usable examples when confirmed hours or fit are missing.

## Tools and limits

Maya gates eligibility, escalates, resolves ties by fit then ID and routes sign-off. Python selects past examples, records ranks, maps IDs and substitutes Maya’s pick for invalid replies. Qwen chooses staff through the supplied endpoint. Revision notes are ignored. Codex implemented the code and ran training and evaluation under my direction using kit data.

Changing only the history changed the team on 162/164 choices at least once. On 13,696 [resampled histories](studies/README.md) a separate pilot missed 31 choices. The method assumes stable preferences. Training desk D032 offered no evidence at all, with nine escalations and three forced teams.
