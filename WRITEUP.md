# First Shift

**Filippo Gombac · Stream 1 · Train it**

On eight unseen dev desks, First Shift earned 129 more first-pass approvals than Maya. Every gain came from the 164 shifts with a choice. Maya passed 35 of those, First Shift passed 164. Both passed 30 forced assignments and 46 escalations. First Shift passed all 60 fictional defence cases.

| Context | Maya | First Shift | Mean corrections | Tokens/task¹ |
|---|---:|---:|---:|---:|
| HR only | 74/240 | 146/240 | 2.35 | 74.84 |
| People | 102/240 | 214/240 | 0.65 | 70.28 |
| People and approver | 111/240 | 240/240 | 0.00 | 70.28 |

¹ First-pass input and output, including zero-token escalations.

## What Qwen sees

Marbury Ward needs two staff. Seven of 12 past requests offered a choice. Here is training example D001-T013 with the model’s reply after the final marker.

```text
abd b ad abc ac ad cg : F H G A D C E B
ace a ad bcd ce ac bd : F A D C B G H E
abc a ab abc ab ab ab : F E H B G D C A
abd a bd acd af bd ah : A D F H G E C B
bcd a ad abc de bd bc : D C H G E F B A
> F E
```

Rows order people by fewest hours, highest grade, lowest rate, most rest and highest fit. Lowercase groups record past approvals by rank. For example, `ac` means first and third. On the rate row every team came from the front. Uppercase IDs cover everyone eligible today. Headcount sets the output length and leaves the prompt unchanged.

## What worked

My first prototype offered five teams with disagreement counts. Every dev desk had one zero, making the answer easy to copy. I removed both the teams and the counts. Swapping histories while keeping rosters fixed changed Qwen’s choice on 162 of 164 requests at least once. This measures sensitivity, with no verdict for swapped cases.

I tuned [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) (Apache-2.0) with rank-8 LoRA on query, value and output projections. The loss rewards any remaining approved ID. I shuffled aliases, rows, history and target order, sometimes shortening history. The final fit covered 36 train desks, 1,169 full and 1,154 HR-only examples per epoch, two epochs and 198 steps. All five experiments used 0.1536 training GPU-hours on an Apple M4 Pro.

Untuned Qwen needed 163 fallbacks in 194 calls and passed 117/240. The adapter needed none. With 0, 1, 2, 3, 6 and 12 past requests it passed 136, 168, 218, 232, 240 and 240. Six missed four assignments in a separate training holdout, so I kept 12.

## Tools and limits

Maya gates, escalates, orders ties by fit then ID and routes sign-off. Python records ranks, maps IDs, validates replies and uses Maya’s pick on invalid output. Qwen selects staff through the supplied endpoint. Reviewer notes never affect predictions. Codex helped implement, train and test this entry using only kit data.

The method assumes stable preferences. Training desk D032 illustrates the risk of sparse evidence. Nine past requests escalated. The other three had exactly enough staff. None revealed a preference.
