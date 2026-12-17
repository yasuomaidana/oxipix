//! Device limits and reading results back.

use std::sync::Arc;

use futures_channel::oneshot;

use super::GpuError;
use super::op::sealed::Step;
use super::pool::Gpu;

/// Side of the square workgroup of every kernel.
pub(crate) const WORKGROUP: u32 = 16;

impl Gpu {
    /// Fails when a storage buffer of `len` bytes cannot be created and bound.
    pub(crate) fn check_size(&self, len: u64) -> Result<(), GpuError> {
        let limits = self.device.limits();
        if len
            > limits
                .max_storage_buffer_binding_size
                .min(limits.max_buffer_size)
        {
            return Err(GpuError::TooLarge(len));
        }
        Ok(())
    }

    /// Fails when the device cannot run `step` into a result of `len` bytes.
    pub(crate) fn check_step(&self, step: &Step, len: u64) -> Result<(), GpuError> {
        self.check_size(len)?;
        self.check_grid(step.grid, len)?;
        step.tables
            .iter()
            .try_for_each(|table| self.check_size(table.len() as u64))
    }

    /// Fails when `grid` needs more workgroups in a dimension than the device dispatches.
    pub(crate) fn check_grid(&self, grid: (u32, u32), len: u64) -> Result<(), GpuError> {
        let max = self.device.limits().max_compute_workgroups_per_dimension;
        if grid.0.max(grid.1).div_ceil(WORKGROUP) > max {
            return Err(GpuError::TooLarge(len));
        }
        Ok(())
    }

    pub(crate) fn encoder(&self) -> wgpu::CommandEncoder {
        self.device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None })
    }

    /// Copies the first `len` bytes of `source` into a staging buffer at the end of `encoder`, submits it
    /// and reads the bytes back. In the browser the future resolves from the event loop.
    pub(crate) async fn read(
        self: &Arc<Self>,
        mut encoder: wgpu::CommandEncoder,
        source: &wgpu::Buffer,
        len: u64,
    ) -> Result<Vec<u8>, GpuError> {
        let mut staging = self.buffer(
            len,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        );
        encoder.copy_buffer_to_buffer(source, 0, &staging, 0, len);
        self.queue.submit(Some(encoder.finish()));

        // Not reusable until unmapped, also if this future is dropped half-way.
        staging.reusable = false;
        let (tx, rx) = oneshot::channel();
        staging.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        // Drives the mapping on native targets; a no-op on WebGPU.
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| GpuError::Execution(format!("{e:?}")))?;
        rx.await
            .map_err(|e| GpuError::Execution(e.to_string()))?
            .map_err(|e| GpuError::Execution(format!("{e:?}")))?;
        let data = staging
            .slice(..)
            .get_mapped_range()
            .map_err(|e| GpuError::Execution(format!("{e:?}")))?;
        let out = data.to_vec();
        drop(data);
        staging.unmap();
        staging.reusable = true;
        Ok(out)
    }

    /// [`Gpu::read`], blocking the thread.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn read_blocking(
        self: &Arc<Self>,
        encoder: wgpu::CommandEncoder,
        source: &wgpu::Buffer,
        len: u64,
    ) -> Result<Vec<u8>, GpuError> {
        pollster::block_on(self.read(encoder, source, len))
    }

    /// The browser cannot block while it waits for a mapping.
    #[cfg(target_arch = "wasm32")]
    pub(crate) fn read_blocking(
        self: &Arc<Self>,
        _encoder: wgpu::CommandEncoder,
        _source: &wgpu::Buffer,
        _len: u64,
    ) -> Result<Vec<u8>, GpuError> {
        Err(GpuError::Execution(
            "blocking readback is unavailable on wasm32".into(),
        ))
    }
}
