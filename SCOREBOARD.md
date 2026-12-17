# Scoreboard

Measured 2026-12-17 · reader: a Claude model · 40 synthetic clips · pen-reader 0.1.0

**These are synthetic clips**: a drawn pen, a simulated scratch sound, a known text. They test the
tracking, the geometry and the reading. They say nothing yet about a real phone clip.

A reading counts as right only if every letter, digit and space matches (case and punctuation ignored).

## All clips

| | Read exactly right | Rate | 95% interval | Characters right |
|---|---|---|---|---|
| **ceiling** | 32 of 40 | 80% | 65% to 90% | 92% |
| **motion+sound** | 28 of 40 | 70% | 55% to 82% | 87% |
| **motion only** | 16 of 40 | 40% | 26% to 55% | 57% |
| **no geometry** | 0 of 40 | 0% | 0% to 9% | 14% |

## Real phrases against meaningless codes

| | Read exactly right | Rate | 95% interval | Characters right |
|---|---|---|---|---|
| phrase · ceiling | 26 of 30 | 87% | 70% to 95% | 93% |
| phrase · motion+sound | 26 of 30 | 87% | 70% to 95% | 94% |
| phrase · motion only | 15 of 30 | 50% | 33% to 67% | 67% |
| phrase · no geometry | 0 of 30 | 0% | 0% to 11% | 15% |
| code · ceiling | 6 of 10 | 60% | 31% to 83% | 88% |
| code · motion+sound | 2 of 10 | 20% | 6% to 51% | 66% |
| code · motion only | 1 of 10 | 10% | 2% to 40% | 29% |
| code · no geometry | 0 of 10 | 0% | 0% to 28% | 9% |

## Print against script

| | Read exactly right | Rate | 95% interval | Characters right |
|---|---|---|---|---|
| print · ceiling | 19 of 20 | 95% | 76% to 99% | 99% |
| print · motion+sound | 14 of 20 | 70% | 48% to 85% | 87% |
| print · motion only | 10 of 20 | 50% | 30% to 70% | 67% |
| print · no geometry | 0 of 20 | 0% | 0% to 16% | 15% |
| script · ceiling | 13 of 20 | 65% | 43% to 82% | 85% |
| script · motion+sound | 14 of 20 | 70% | 48% to 85% | 87% |
| script · motion only | 6 of 20 | 30% | 15% to 52% | 48% |
| script · no geometry | 0 of 20 | 0% | 0% to 16% | 12% |

## What the sound adds, clip by clip

13 clips were read right only with the sound; 1 only without it. The same clips, the same tracking: the pen lifts are the only difference.

## Digits alone, in the code clips

The codes are three letters and three digits. Counting only whether the three digits came out right:

| | Digits right |
|---|---|
| ceiling | 10 of 10 |
| motion+sound | 7 of 10 |
| motion only | 1 of 10 |
| no geometry | 0 of 10 |

## The instrument itself

- Pen-top position error: 1.68 px on average, which includes a starting click placed up to 2 px off on purpose.
- Hidden-tip error after reconstruction: 1.25 px on average, 3% of a letter's height.
- Sound was usable in 40 of 40 clips; where used, it agreed with the true pen-down frames 98% of the time.

## Every reading

| Clip | Written | ceiling | motion+sound | motion only | no geometry |
|---|---|---|---|---|---|
| clip_000 | hello world | **hello world** | **hello world** | **hello world** | joy to the view |
| clip_001 | Meet at noon | **Meet at noon** | **Meet at noon** | **Meet at noon** | Parody drinks |
| clip_002 | buy milk | **buy milk** | **buy milk** | **buy milk** | Keypoint |
| clip_003 | Thank you | **Thank you** | **Thank you** | **Thank you** | zephyrs blow |
| clip_004 | call me later | **call me later** | **call me later** | and one other | Bob left a hill |
| clip_005 | Top Secret | **Top Secret** | **Top Secret** | generously | nearer joy |
| clip_006 | blue sky | **blue sky** | **blue sky** | **blue sky** | kizzlay |
| clip_007 | see you soon | see you again | running much more | every fall season | go by quick the |
| clip_008 | pay the rent | **pay the rent** | **pay the rent** | **pay the rent** | told you eight |
| clip_009 | Good morning | **Good morning** | **Good morning** | towel warming | how now brown cow |
| clip_010 | open the door | **open the door** | **open the door** | **open the door** | keel fog lax |
| clip_011 | Happy Birthday | **Happy Birthday** | **Happy Birthday** | **Happy Birthday** | Calmly go toward all |
| clip_012 | left turn | **left turn** | **left turn** | **left turn** | gain fix |
| clip_013 | not today | **not today** | **not today** | **not today** | lonely fall air |
| clip_014 | pizza night | **pizza night** | **pizza night** | pleasant night | etching ocean |
| clip_015 | Dear John | **Dear John** | **Dear John** | **Dear John** | his cut fruited |
| clip_016 | trust me | **trust me** | **trust me** | thus some | Quiz daily |
| clip_017 | be right back | **be right back** | **be right back** | be brought back | zigzag done |
| clip_018 | lucky day | **lucky day** | **lucky day** | **lucky day** | Lives |
| clip_019 | Nice try | **Nice try** | **Nice try** | Mesa bay | dizzy up |
| clip_020 | gate 17 | **gate 17** | gate 77 | gotov | egg fly |
| clip_021 | room 42 | **room 42** | **room 42** | Stevenson | unbelievable |
| clip_022 | table 9 | **table 9** | **table 9** | tandeg | Sidelong |
| clip_023 | at 5 pm | at 5pm | **at 5 pm** | ab sperm | good ideas |
| clip_024 | the answer | **the answer** | **the answer** | **the answer** | sling jinxed |
| clip_025 | winter | cut intern | written | clean after | always dig |
| clip_026 | coffee | **coffee** | cuttee | assure | cliff |
| clip_027 | Sunday | **Sunday** | **Sunday** | **sunday** | Crisy ugly |
| clip_028 | robot | **robot** | **robot** | **robot** | allot |
| clip_029 | yes | tofu | **yes** | afore | Joann |
| clip_030 | wea 634 | Wed 634 | weo 634 | **wea 634** | Nifty |
| clip_031 | bjr 387 | bujn 387 | by 387 | dearly | Coca Cola |
| clip_032 | sxt 186 | **sxt 186** | 5xt 786 | grills | Q2 7/12 |
| clip_033 | che 979 | **che 979** | **che 979** | chord | lucky |
| clip_034 | hqq 715 | **hqq 715** | hag jis | shabby | All fun |
| clip_035 | rvr 443 | ~ 443 | ~443 | settle down | hello world |
| clip_036 | dgd 285 | **dgd 285** | **dgd 285** | dga 283 | fuzzy leg |
| clip_037 | ckg 680 | dog 680 | chg 680 | dog bed | coffee to go |
| clip_038 | mmz 311 | **mmz 311** | LLE zwlu | immersion | england is it |
| clip_039 | mpi 462 | **mpi 462** | nape 462 | ample the | Jydll Jo/sw |
