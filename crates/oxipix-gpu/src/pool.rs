//! The device handle shared by a context and its images, with the buffer pool.

use std::ops::Deref;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// Idle bytes the pool keeps at most.
const MAX_IDLE_BYTES: u64 = 256 << 20;
/// Idle buffers the pool keeps at most.
const MAX_IDLE_BUFFERS: usize = 128;

/// Counters of the buffer pool of a [`GpuContext`](super::GpuContext).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PoolStats {
    /// Buffers created on the device since the context was created.
    pub created: u64,
    /// Requests served by an idle buffer.
    pub reused: u64,
    /// Buffers waiting for reuse.
    pub idle_buffers: usize,
    /// Bytes held by the idle buffers.
    pub idle_bytes: u64,
}

type Key = (u64, wgpu::BufferUsages);

/// Idle items in the order they were returned, so that the oldest is evicted first.
struct Idle<T> {
    entries: Vec<(Key, T)>,
    stats: PoolStats,
}

impl<T> Idle<T> {
    fn new() -> Self {
        Self {
            entries: Vec::new(),
            stats: PoolStats::default(),
        }
    }

    /// The most recently returned item of this size and usage; counts a creation when there is none.
    fn take(&mut self, key: Key) -> Option<T> {
        let Some(at) = self.entries.iter().rposition(|(k, _)| *k == key) else {
            self.stats.created += 1;
            return None;
        };
        self.stats.reused += 1;
        self.stats.idle_bytes -= key.0;
        self.stats.idle_buffers -= 1;
        Some(self.entries.remove(at).1)
    }

    /// Keeps an item, evicting the oldest ones while the pool is over its caps.
    fn put(&mut self, key: Key, item: T) {
        if key.0 > MAX_IDLE_BYTES {
            return;
        }
        self.entries.push((key, item));
        self.stats.idle_bytes += key.0;
        while self.stats.idle_bytes > MAX_IDLE_BYTES || self.entries.len() > MAX_IDLE_BUFFERS {
            let (old, _) = self.entries.remove(0);
            self.stats.idle_bytes -= old.0;
        }
        self.stats.idle_buffers = self.entries.len();
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.stats.idle_bytes = 0;
        self.stats.idle_buffers = 0;
    }
}

/// Device, queue and idle buffers.
pub(crate) struct Gpu {
    pub(crate) device: wgpu::Device,
    pub(crate) queue: wgpu::Queue,
    idle: Mutex<Idle<wgpu::Buffer>>,
}

impl Gpu {
    pub(crate) fn new(device: wgpu::Device, queue: wgpu::Queue) -> Self {
        Self {
            device,
            queue,
            idle: Mutex::new(Idle::new()),
        }
    }

    fn idle(&self) -> MutexGuard<'_, Idle<wgpu::Buffer>> {
        self.idle.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub(crate) fn stats(&self) -> PoolStats {
        self.idle().stats
    }

    pub(crate) fn clear(&self) {
        self.idle().clear();
    }

    /// A buffer of exactly `size` bytes with `usage`, reused if possible. Its contents are unspecified.
    ///
    /// It returns to the pool when dropped. Work recorded with it must be submitted first, because a later
    /// `write_buffer` by the next user runs before any command buffer submitted after it.
    pub(crate) fn buffer(self: &Arc<Self>, size: u64, usage: wgpu::BufferUsages) -> PooledBuffer {
        let idle = self.idle().take((size, usage));
        let buffer = idle.unwrap_or_else(|| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("oxipix pooled"),
                size,
                usage,
                mapped_at_creation: false,
            })
        });
        PooledBuffer {
            buffer,
            gpu: Arc::clone(self),
            reusable: true,
        }
    }

    /// A pooled storage buffer that can be written, bound and copied from.
    pub(crate) fn storage(self: &Arc<Self>, size: u64) -> PooledBuffer {
        self.buffer(
            size,
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        )
    }

    /// Schedules `bytes` (a multiple of 4 long) to be copied to the start of `buffer`.
    pub(crate) fn write(&self, buffer: &wgpu::Buffer, bytes: &[u8]) {
        self.queue.write_buffer(buffer, 0, bytes);
    }
}

/// A buffer borrowed from the pool.
pub(crate) struct PooledBuffer {
    buffer: wgpu::Buffer,
    gpu: Arc<Gpu>,
    /// Cleared while the buffer is in a state the next user must not see, such as a pending mapping.
    pub(crate) reusable: bool,
}

impl Deref for PooledBuffer {
    type Target = wgpu::Buffer;

    fn deref(&self) -> &wgpu::Buffer {
        &self.buffer
    }
}

impl Drop for PooledBuffer {
    fn drop(&mut self) {
        if self.reusable {
            let key = (self.buffer.size(), self.buffer.usage());
            self.gpu.idle().put(key, self.buffer.clone());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const A: Key = (16, wgpu::BufferUsages::STORAGE);

    #[test]
    fn items_are_reused_only_for_the_same_size_and_usage() {
        let mut idle = Idle::new();
        assert_eq!(idle.take(A), None);
        idle.put(A, 1);
        assert_eq!(idle.take((32, A.1)), None);
        assert_eq!(idle.take((A.0, wgpu::BufferUsages::UNIFORM)), None);
        assert_eq!(idle.take(A), Some(1));
        let want = PoolStats {
            created: 3,
            reused: 1,
            idle_buffers: 0,
            idle_bytes: 0,
        };
        assert_eq!(idle.stats, want);
    }

    #[test]
    fn the_oldest_items_are_evicted_and_clear_empties_the_pool() {
        let mut idle = Idle::new();
        let half = (MAX_IDLE_BYTES / 2, A.1);
        idle.put(A, 0);
        idle.put(half, 1);
        idle.put(half, 2);
        assert_eq!(idle.stats.idle_bytes, MAX_IDLE_BYTES);
        assert_eq!(idle.take(A), None);
        idle.put((MAX_IDLE_BYTES + 1, A.1), 3);
        assert_eq!(idle.stats.idle_buffers, 2);
        idle.clear();
        assert_eq!((idle.stats.idle_buffers, idle.stats.idle_bytes), (0, 0));
        for i in 0..=MAX_IDLE_BUFFERS {
            idle.put(A, i);
        }
        assert_eq!(idle.stats.idle_buffers, MAX_IDLE_BUFFERS);
    }
}
