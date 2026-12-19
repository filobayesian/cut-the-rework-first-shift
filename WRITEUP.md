# First Shift

**Filippo Gombac · Stream 1 · Train it**

On eight dev desks excluded from fitting, First Shift earned **129 more first-pass approvals than Maya**. All gains came on the 164 shifts with competing teams. Maya passed 35 and First Shift passed 164. Both passed 30 forced assignments and 46 escalations. First Shift passed all 60 fictional defence cases.

| Context | Maya | First Shift | Mean corrections | Tokens/task¹ |
|---|---:|---:|---:|---:|
| HR only | 74/240 | 146/240 | 2.35 | 67.43 |
| People | 102/240 | 214/240 | 0.65 | 43.77 |
| People and approver | 111/240 | 240/240 | 0.00 | 43.77 |

¹ First-pass input and output, including zero-token escalations.

## How Qwen chooses

Marbury Ward needs two people. A selector examines 12 prior rosters before reading approvals. It keeps up to six shifts where rankings favour different teams. Training request D001-T013 shows five. Qwen generated the final two letters.

```text
abd abc ac ad cg : F H G A D C E B
ace bcd ce ac bd : F A D C B G H E
abc abc ab ab ab : F E H B G D C A
abd acd af bd ah : A D F H G E C B
bcd abc de bd bc : D C H G E F B A
> F E
```

Rows rank everyone eligible by fewest confirmed hours, highest grade, lowest rate, most rest and highest fit. Lowercase groups show approved positions. For example, `ac` means first and third. The rate row always starts at the front. F and E are cheapest today.

## Training and trade-offs

I fine-tuned [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) (Apache-2.0) with rank-8 LoRA on query, value and output projections. The loss rewards any remaining approved ID. Training shuffled IDs, rows, history and targets. Two epochs on 36 train desks used 1,169 full and 1,154 HR examples per epoch, 198 steps. People-only prompts match full. Five fits used 0.1536 GPU-hours on an Apple M4 Pro.

An early prototype exposed the answer through disagreement counts. I removed them and the proposed teams. Untuned Qwen passed 114/240 with 177 fallbacks. All 194 trained replies were valid. With pools of 0, 1, 2, 3, 6 and 12 requests it passed 136, 176, 219, 227, 240 and 240. Selection and skipping history on forced shifts cut tokens 37.7% against all usable history. In HR-only mode selection lost nine approvals, so I keep all usable examples there.

With complete ranking fields and one to three useful approvals, I repeat the ranks to show four or six groups. Across 29,416 [modified dev cases](studies/README.md) this fixed 1,084 mistakes, introduced 157 and cost 28% more tokens. No original desk needed it. Some histories reveal nothing. At D032, nine escalations and three forced teams left all five rankings possible.

## Tools

Maya gates eligibility, escalates, breaks ties by fit then ID and routes sign-off. Python selects examples, encodes ranks, maps IDs and substitutes Maya’s pick for invalid replies. Qwen chooses staff through the supplied endpoint. Revision notes are ignored. Codex implemented, trained and tested this entry under my direction using kit data.
