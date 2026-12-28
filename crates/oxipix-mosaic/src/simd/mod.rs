//! The only `unsafe` code of this crate (ADR-0006): new pictures whose memory is not cleared first, and a row loop
//! that is compiled for AVX2 too.

#![deny(unsafe_op_in_unsafe_fn)]

pub(crate) mod canvas;
pub(crate) mod fade;
