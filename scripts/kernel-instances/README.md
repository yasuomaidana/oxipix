# kernel-instances

A calling crate for `scripts/check-kernel-instances.sh`. It is not published and is not a member of the workspace.

It makes the calls a user of oxipix-imgproc makes to the Gaussian and median filters (`src/lib.rs`, one function per
call) and prints the shortest time of each (`src/main.rs`). The check builds it with the default release profile and
with `codegen-units = 1`, and fails when

- a function compiled in this crate is larger than a few hundred bytes: a kernel was compiled here and not inside
  oxipix-imgproc, so its code depends on the calling crate;
- a vector instruction of `core::arch` is left as a function of its own: it is called from code that was compiled
  without its instruction set, which happens to a closure that is not inlined into its `#[target_feature]` function;
- a call takes more than 1.5 times as long in one of the two builds as in the other: a kernel lost its vector
  instructions in that build. Before the window of 11 taps had vector code of its own, the default profile was the
  slow one, seven times.

Add a function here, and its line in `src/main.rs`, for every kernel that gets a thin generic front.
