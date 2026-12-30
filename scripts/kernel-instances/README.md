# kernel-instances

A calling crate for `scripts/check-kernel-instances.sh`. It is not published and is not a member of the workspace.

It makes the calls a user of oxipix-imgproc makes to the Gaussian and median filters (`src/lib.rs`, one function per
call) and prints the shortest time of each (`src/main.rs`). The check builds it with the default release profile and
with `codegen-units = 1`, and fails when

- a function compiled in this crate is larger than a few hundred bytes: a kernel was compiled here and not inside
  oxipix-imgproc, so its code depends on the calling crate;
- a call takes more than 1.5 times as long with `codegen-units = 1`: a kernel lost its vector instructions.

Add a function here, and its line in `src/main.rs`, for every kernel that gets a thin generic front.
