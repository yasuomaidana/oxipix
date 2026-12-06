//! The one call into Grand Central Dispatch (the only `unsafe` of the bands).

use std::ffi::c_void;

/// Entry point of `dispatch_apply_f`: `context` is the `&&(dyn Fn(usize) + Sync)` that [`apply`] passed.
///
/// # Safety
///
/// `context` must point to a live `&(dyn Fn(usize) + Sync)`.
unsafe extern "C-unwind" fn call(context: *mut c_void, index: usize) {
    // SAFETY: `apply` passes the address of a reference that outlives the synchronous `dispatch_apply_f`.
    let each = unsafe { &*context.cast::<&(dyn Fn(usize) + Sync)>() };
    each(index);
}

/// Calls `each(i)` for every `i < count` on the dispatch library's workers and the calling thread, and returns
/// when all calls are done. `each` must not unwind: its panics would cross the C frames of the library.
pub(super) fn apply(count: usize, each: &(dyn Fn(usize) + Sync)) {
    let mut each = each;
    // SAFETY: `dispatch_apply_f` returns only after every call of `call` returned, so the address of `each` (a local
    // that lives to the end of this function) is valid for all of them, and sharing `*each` between threads is
    // allowed by its `Sync` bound. `None` is `DISPATCH_APPLY_AUTO`.
    unsafe {
        dispatch2::DispatchQueue::apply_f(count, None, (&raw mut each).cast(), call);
    }
}
