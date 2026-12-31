#![doc = include_str!("../README.md")]
#![deny(missing_docs)]

#[doc(inline)]
pub use oxipix_core::density;

#[cfg(feature = "gpu")]
#[doc(inline)]
pub use oxipix_gpu as gpu;

#[cfg(feature = "mosaic")]
#[doc(inline)]
pub use oxipix_mosaic as mosaic;

#[cfg(feature = "vectorize")]
#[doc(inline)]
pub use oxipix_vectorize as vectorize;

#[cfg(feature = "imgproc")]
#[doc(inline)]
pub use oxipix_imgproc as imgproc;
