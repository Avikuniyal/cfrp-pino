# Output normalization: decision log

**Status:** not decided yet. Using option (a) while building the pipeline.

## Why we normalize
We normalize because the panel's response is much louder at some frequencies than others. Without scaling, the network would only learn from the louder frequencies and ignore the quieter ones.

## Options
| Option | What it does | Possible weakness |
|---|---|---|
| (a) Envelope | divides g by its usual size at that frequency |some examples at the same frequency can still be much louder than others |
| (b) Log size + phase | predicts the log of the size, plus the phase (where in its swing each spot is)|phase means little where the panel barely moves |
| (c) Frequency-aware layers |builds the frequency into every layer of the network |more complicated |

## What we've measured so far
The loud-to-quiet spread went from about 131X to 4X with option a. This was from one simulated shard from the simple solver

## Decision rule (set before seeing results)
Every option gets the same training budget, and the lowest error near resonances on panels the network hasn't seen wins.


*Empty untill the real solver is ready*
## Results
| Option | Overall error | Error near resonances |
|---|---|---|
| (a) | | |
| (b) | | |
| (c) | | |

## Decision