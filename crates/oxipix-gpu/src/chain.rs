//! Chains of operations on resident images, recorded into one submission.

use std::sync::Arc;

use super::op::check_second;
use super::op::sealed::Pass;
use super::pool::Gpu;
use super::{GpuChannels, GpuContext, GpuError, GpuImage, GpuOp};

/// Operations run one after the other on a [`GpuImage`], created by [`GpuContext::chain`].
///
/// The whole chain is one queue submission and nothing is copied back, so uploading the input and downloading
/// a result are each paid once. A chain can be run any number of times.
#[must_use = "a chain does nothing until it is run"]
pub struct GpuChain<'a> {
    context: &'a GpuContext,
    ops: Vec<Box<dyn GpuOp>>,
}

/// The checked passes of one operation, the second picture its first pass reads and the shape of its result.
struct Planned<'a> {
    passes: Vec<Pass>,
    second: Option<&'a GpuImage>,
    shape: (u32, u32, GpuChannels),
}

impl GpuContext {
    /// An empty chain of operations on images of this context.
    ///
    /// # Examples
    ///
    /// ```
    /// use oxipix_gpu::{Convolve3x3, GpuContext, WarpPerspective};
    ///
    /// # fn main() -> Result<(), oxipix_gpu::GpuError> {
    /// let Some(ctx) = GpuContext::global() else { return Ok(()) };
    /// let page = image::RgbaImage::new(64, 48);
    /// let identity = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    /// let out = ctx
    ///     .chain()
    ///     .then(Convolve3x3 { kernel: identity })
    ///     .then(WarpPerspective { inv_h: identity, width: 32, height: 24 })
    ///     .run(&ctx.upload(&page)?)?;
    /// assert_eq!((out.width(), out.height()), (32, 24));
    /// # Ok(())
    /// # }
    /// ```
    pub fn chain(&self) -> GpuChain<'_> {
        GpuChain {
            context: self,
            ops: Vec::new(),
        }
    }
}

impl GpuChain<'_> {
    /// Appends an operation.
    pub fn then(mut self, op: impl GpuOp + 'static) -> Self {
        self.ops.push(Box::new(op));
        self
    }

    /// Submits the chain and returns the result of its last operation; an empty chain returns a copy of
    /// `input`. Does not wait for the device. Intermediate buffers are reused within the chain.
    ///
    /// # Errors
    ///
    /// Checked before anything is submitted:
    /// - [`GpuError::ForeignImage`] when `input`, or the second picture of an operation, belongs to another context;
    /// - [`GpuError::UnsupportedChannels`] when an operation does not accept the layout it is given;
    /// - [`GpuError::InvalidInput`] when an operation would read or write an empty picture;
    /// - [`GpuError::TooLarge`] when a result, or an operation's table, exceeds the device limits.
    pub fn run(&self, input: &GpuImage) -> Result<GpuImage, GpuError> {
        let mut images = self.submit(input, false)?;
        Ok(images.pop().expect("submit returns at least one image"))
    }

    /// Like [`GpuChain::run`], but returns the result of every operation in order (not `input`), as needed to
    /// build an image pyramid. An empty chain returns no image.
    ///
    /// # Errors
    ///
    /// As [`GpuChain::run`].
    pub fn run_keep_all(&self, input: &GpuImage) -> Result<Vec<GpuImage>, GpuError> {
        if self.ops.is_empty() {
            self.plan(input)?;
            return Ok(Vec::new());
        }
        self.submit(input, true)
    }

    /// The shapes and passes of every operation, or the first reason the chain cannot run.
    fn plan(&self, input: &GpuImage) -> Result<Vec<Planned<'_>>, GpuError> {
        let gpu = &self.context.gpu;
        if !Arc::ptr_eq(gpu, input.gpu()) {
            return Err(GpuError::ForeignImage);
        }
        let mut shape = (input.width(), input.height(), input.channels());
        let mut plan = Vec::with_capacity(self.ops.len());
        for op in &self.ops {
            let (width, height, channels) = shape;
            let out_channels = op
                .output_channels(channels)
                .ok_or(GpuError::UnsupportedChannels(channels))?;
            let (out_w, out_h) = op.output_size(width, height);
            for (width, height) in [(width, height), (out_w, out_h)] {
                if width == 0 || height == 0 {
                    return Err(GpuError::InvalidInput {
                        width,
                        height,
                        len: 0,
                    });
                }
            }
            let second = self.second_of(op.as_ref(), shape)?;
            let len = out_channels.buffer_len(out_w, out_h);
            let passes = Self::passes_of(gpu, op.as_ref(), shape, len)?;
            shape = (out_w, out_h, out_channels);
            plan.push(Planned {
                passes,
                second,
                shape,
            });
        }
        Ok(plan)
    }

    /// The passes of `op` on a picture of `shape`, each checked against the device limits for a result of `len` bytes.
    fn passes_of(
        gpu: &Gpu,
        op: &dyn GpuOp,
        (width, height, channels): (u32, u32, GpuChannels),
        len: u64,
    ) -> Result<Vec<Pass>, GpuError> {
        let first = Pass {
            step: op.step_for(width, height, channels),
            source: 0,
            other: None,
        };
        let mut passes = vec![first];
        passes.extend(op.then(width, height));
        gpu.check_size(len.max(op.scratch_len(width, height)))?;
        for pass in &passes {
            gpu.check_grid(pass.step.grid, len)?;
            for table in &pass.step.tables {
                gpu.check_size(table.len() as u64)?;
            }
        }
        Ok(passes)
    }

    /// The second picture of `op`, checked against this context and the shape of the picture it reads.
    fn second_of<'op>(
        &self,
        op: &'op dyn GpuOp,
        shape: (u32, u32, GpuChannels),
    ) -> Result<Option<&'op GpuImage>, GpuError> {
        let second = op.second();
        if second.is_some_and(|image| !Arc::ptr_eq(&self.context.gpu, image.gpu())) {
            return Err(GpuError::ForeignImage);
        }
        check_second(second, shape)?;
        Ok(second)
    }

    /// Records and submits the chain. Returns every result when `keep_all`, else only the last one.
    fn submit(&self, input: &GpuImage, keep_all: bool) -> Result<Vec<GpuImage>, GpuError> {
        let plan = self.plan(input)?;
        let context = self.context;
        let mut encoder = context.gpu.encoder();
        let mut images: Vec<GpuImage> = Vec::new();
        // Results already consumed by a later pass; reusing one within the encoder is safe, as passes are
        // ordered. They return to the pool only after the submission.
        let mut spare: Vec<GpuImage> = Vec::new();
        // Uniform buffers stay out of the pool until the whole chain has been submitted.
        let mut uniforms = Vec::new();
        for Planned {
            passes,
            second,
            shape,
        } in &plan
        {
            let (width, height, channels) = *shape;
            let source = images.last().unwrap_or(input);
            // The results of the passes of this operation; all but the last are free once it is recorded.
            let mut results: Vec<GpuImage> = Vec::new();
            for (n, pass) in passes.iter().enumerate() {
                let output = match spare.iter().position(|image| image.shape() == *shape) {
                    Some(at) => spare.swap_remove(at),
                    None => context.create_image(width, height, channels)?,
                };
                // Only the first pass reads the operation's second picture.
                let own = second.filter(|_| n == 0).map(GpuImage::buffer);
                let read: Vec<&wgpu::Buffer> = std::iter::once(pass.source)
                    .chain(pass.other)
                    .map(|k| k.checked_sub(1).map_or(source, |k| &results[k]).buffer())
                    .chain(own)
                    .collect();
                uniforms.extend(context.dispatch(&mut encoder, &pass.step, &read, output.buffer()));
                results.push(output);
            }
            let output = results.pop().expect("an operation has a pass");
            spare.append(&mut results);
            if !keep_all {
                spare.extend(images.pop());
            }
            images.push(output);
        }
        if plan.is_empty() {
            images.push(input.record_copy(context, &mut encoder)?);
        }
        context.gpu.queue.submit(Some(encoder.finish()));
        Ok(images)
    }
}
