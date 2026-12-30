# Agent guidelines

## OpenCV as reference

When a change is hard to fix, or does not close the performance gap, check how OpenCV does that operation (algorithm,
SIMD path, threading) and work out a solution using it as the reference. Do this before more tuning and before proposing
an exception. Include this rule in the prompt of every agent that works on this repository.
