# How much history should a shift use?

The live entry gets the first 12 past requests. A forced assignment says little about the preference because every ordering selects the same people. An escalation has no staff choice at all. The original rank prompt kept all earlier approvals with a usable choice. The shorter one first asks which **old rosters** could distinguish between different ways of ranking staff.

## What the selector knows

For each past request, Maya supplies the eligible roster and the requested headcount. For every pair of attributes, record whether their first groups of that size differ. There are ten possible pairs among five attributes. The selector cannot read the approval or see today’s roster. It prioritises records that distinguish the most pairs still missing, then pairs seen only once, and so on. File order resolves ties.

After four records it stops when each pair has appeared three times or all its available examples have been taken. It also stops when it runs out of useful rosters or reaches six. Only then does the prompt builder read those historical approvals. It places their ranks beside all eligible people today. The model decides which people to copy. The same selected history applies to every request with competing teams at that desk. If only one team qualifies, First Shift sends the five orderings without past approvals.

## When the evidence runs out

One training desk illustrates the limit. Of D032’s twelve past requests, nine were escalations and three needed everyone eligible. All five orderings therefore fit every past approval. On 14 of the next 40 requests, at least two orderings put different teams first. The same missing information affects several choices at once. The [offline test](../test_retrieval.py) counts those disagreements using the visible rosters alone. It does not predict how often a similar desk will appear.

## Why the pilot matters

The released adapter learned from all 36 training desks. The **pilot** in [pilot/](pilot/) learned from 28 of those desks. The other eight cover the five preferences in the guide. The [pilot record](../runs/pilot.json) identifies the weights and desks. Only the adapter under [../adapter/](../adapter/) is used for the entry.

With the kit’s original histories the pilot generated 256/256 correct staff sets with all past choices, 256/256 with the shorter selection and 252/256 with the first six requests. These 256 requests include 42 forced teams. The model’s job is harder on the other 214. The [selection check](../runs/pilot-retrieval.json) uses the same original histories and the same pilot weights.

We also drew 12 different records from the other 51 released requests on the same desk, excluding the query every time. The first two experiments explored selection settings on these 214 choices. A fixed-size selector preferred new distinctions and then the most distinctions overall. Three selected examples had been sufficient on dev, yet on the first 5,136 rotations the pilot missed 96 with this approach and 19 with all available history. The next experiment tested giving repeated evidence to the least represented pairs.

| Paired study | Draws per request | Available history | Fixed number selected | Repeated coverage |
|---|---:|---:|---|---:|
| Exploration, seed 20261218 | 24 | 19 misses | 3 gave 96, 4 gave 20, 6 gave 18 | — |
| Selection, seed 918203 | 32 | 20 misses | 5 gave 13, 6 gave 18 | 13 misses |

The [last comparison](../runs/pilot-rotations.json) used seed 110307 with 64 draws per request. Both methods used the same samples. Every model reply was valid.

| Result on 13,696 rotations | All usable examples | Selected examples |
|---|---:|---:|
| Errors | 35 | 31 |
| Errors with several plausible rankings | 16 of 25 | 17 of 25 |
| Errors with just one plausible ranking | 19 of 13,671 | 14 of 13,671 |
| Prompt and output tokens, counting every view | 1,108,657 | 806,425 |

Selection fixed seven errors and introduced three. Even when a single ordering explains the past, Qwen sometimes fails to use it. In 25 trials several orderings could explain the entire history. Shortening the prompt left the number of ambiguous trials unchanged. The cases reuse the same eight desks and 214 queries, so the four fewer errors give little evidence of an advantage on new desks. The clearer benefit was the smaller prompt. No tuning used the hidden test.

## Replay

After the local setup in the [README](../README.md), run these commands from the repository root. The last command takes several minutes on the M4 Pro. It reuses a prediction only for identical token sequences with the same headcount. The per-method token totals count each view separately.

```sh
python3 check_pilot.py --adapter studies/pilot
python3 history_study.py
python3 history_study.py --draws 64 --seed 110307
```

The study writes to `.local/` by default. The JSON reports compare the full history (`all`) and selected examples (`balanced`). `correct` counts exact staff sets after the usual fallback, `valid` counts usable replies before fallback, and `multiple` counts cases where the historical approvals are consistent with several rankings. The latter is an evaluation diagnostic. It never influences inference. For each trial where at least one method fails, the report lists the training query, zero-based draw number and, for both methods, whether the plan matched, the number of compatible rankings and the number of examples displayed. The offline audit recounts errors, regressions and rescues.

The [precision check](../margins.py) separately measures how far the best remaining member of the saved team is ahead of the best other token at each observed decoding step. It checks the released adapter on dev. A smaller gap means a less decisive choice under that comparison. These are logits, without any calibration as probabilities.
