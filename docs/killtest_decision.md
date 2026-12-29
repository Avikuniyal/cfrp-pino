# Kill test assumption

Dec 22, 2026. Anirudh. Avik still needs to confirm.

Avik's kill test results won't be ready until after Jan 4, but I need to keep
building the dataset code now. So for now I'm going with Outcome 1 (it passed and
the defect shows up in the FRF, spec 11.2). Writing down what depends on that so
I know what to recheck later.

## What I picked and when it would change

- Defect sizes: keeping 8-60 mm. If it's Outcome 3 (only ~30 mm+ defects show up),
  train on 20-60 mm and only keep 8-20 mm in the test set.
- Noise in simulate_measurement.py: using placeholder numbers for now, all in one
  place. Swap in the remount spread (Test 0b) and tap scatter (Test 4) once I have them.
- Tau term (spec 8.6): not building it. Only needed if it's Outcome 2 (defect only
  shows up in tau).
- Damping ranges: leaving the defaults (FBH 1-2x, delam 2-10x) unless the measured
  Q on Panel B says otherwise.

## If I guessed wrong

- Outcome 3: change the size range, rerun the coverage test, regenerate the
  dataset (#18) and retrain (#19).
- Outcome 2: add the tau term, about a week of work.
- Outcome 4 or 5: talk to Avik first.

Everything before #18 (generator, shards, stub solver, training code) works no
matter which outcome it is.

## When the results come in

- write down the actual outcome
- put in the real noise numbers
- check the size and damping ranges against the list above