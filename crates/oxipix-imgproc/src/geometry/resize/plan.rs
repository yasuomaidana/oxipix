//! The horizontal plan of the KleidiCV bilinear kernel.
//!
//! KleidiCV produces a row in blocks of 16 output bytes (and a tail of blocks of 8). Each block loads a
//! window of 16 to 48 source bytes, gathers the two neighbours of every output byte from it with a table
//! lookup (bytes outside the window read as zero) and blends them with 15-bit weights. Which window a block
//! loads, and the source position of each of its bytes, depend on the block's place in the row, so the plan
//! lists the blocks of a row once; it applies to every row of the picture.

/// A block of up to 16 output bytes: the source bytes and weights of each.
pub(crate) struct Block {
    /// First output byte of the row and number of bytes (8 or 16).
    pub(crate) out: usize,
    pub(crate) len: usize,
    /// Left and right source element of each byte; `row` (one past the end) stands for the value 0.
    pub(crate) left: [u32; 16],
    pub(crate) right: [u32; 16],
    /// Weight of the right element, 0 to 32767.
    pub(crate) weight: [u16; 16],
}

/// A block as table lookups into a window of `regs * 16` source bytes starting at `base`: byte `i` is
/// `lerp(window[left[i]], window[right[i]], weight[i])` where `right[i] = left[i].saturating_add(channels)`.
/// Indices `>= 16 * regs` (such as 255) read as zero.
#[derive(Clone, Copy)]
#[repr(C, align(16))]
pub(crate) struct Table {
    pub(crate) left: [u8; 16],
    /// `left` plus the channel count, saturating: what the vector code would otherwise compute per block.
    pub(crate) right: [u8; 16],
    pub(crate) weight: [i16; 16],
    pub(crate) base: u32,
    pub(crate) out: u32,
}

impl Table {
    /// When byte `k` takes the source bytes `o + 2k` and `o + 2k + 1` for one `o`, moves the window to start at `o`
    /// (it then lies in `0..32`, inside the old one) and returns true.
    fn make_pairs(&mut self) -> bool {
        let o = self.left[0];
        let regular = (0..16).all(|k| {
            usize::from(o) + 2 * k + 1 < 255
                && self.left[k] == o + 2 * k as u8
                && self.right[k] == self.left[k] + 1
        });
        if regular {
            self.base += u32::from(o);
            self.left = std::array::from_fn(|k| 2 * k as u8);
            self.right = std::array::from_fn(|k| 2 * k as u8 + 1);
        }
        regular
    }
}

/// Consecutive blocks of a row that are applied the same way.
pub(crate) enum Segment {
    /// Blocks of `len` bytes (8 or 16) that load a window of `regs` registers (1 to 3) and look up in it.
    Tables {
        regs: usize,
        len: usize,
        /// Every block takes the even bytes as left and the odd bytes as right neighbours of a 32 byte window
        /// (a shrink by two of a grey picture): a de-interleaving load replaces the lookups.
        pairs: bool,
        tables: Vec<Table>,
    },
    /// A block that needs bytes outside its window.
    Loose(Block),
}

/// The blocks of one resized row, in the order they are applied (later blocks overwrite earlier bytes).
pub(crate) struct Plan {
    pub(crate) src_len: usize,
    pub(crate) dst_len: usize,
    /// Bytes per pixel; the tables carry the right indices now, so only the tests read it.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) channels: u8,
    pub(crate) segments: Vec<Segment>,
}

/// The geometry of one horizontal resize.
struct Axis {
    /// Source and destination widths in pixels.
    sw: i64,
    dw: i64,
    channels: i64,
    /// Enlarging (or keeping) the width: neighbours are clamped instead of windowed.
    up: bool,
    /// Bytes of the full-vector window and of the half-block window.
    full: i64,
    half: i64,
    /// cn = 3, shrinking by 2.8 or more with the widest window: the right neighbour of a vector's last byte
    /// is read from the source row even outside the window.
    leaky: bool,
    /// Q32 anchor of the first vector.
    first: i64,
    /// Offsets in Q16 of 0 to 16 destination pixels.
    steps: [i64; 17],
}

/// A window of source bytes `start .. start + len`.
#[derive(Clone, Copy)]
struct Window {
    start: i64,
    len: i64,
}

fn rdiv(n: i64, d: i64) -> i64 {
    (n + d / 2) / d
}

/// The load-window class of KleidiCV: 1 when the picture is enlarged by more than about 7% (3 for 3 and 4
/// channels), then 2 or 3 by how much it shrinks. A window is `16 * class` bytes.
fn window_class(channels: i64, sw: i64, dw: i64) -> i64 {
    let wide = match channels {
        1 => 14 * dw > 15 * sw,
        2 => 6 * dw > 7 * sw,
        _ => 2 * dw > 3 * sw,
    };
    let shrink_limit = if channels == 3 {
        sw as f64 / dw as f64 >= 1.8
    } else {
        2 * dw < sw
    };
    if wide {
        1
    } else if dw >= sw || !shrink_limit {
        2
    } else {
        3
    }
}

impl Axis {
    fn new(channels: usize, sw: usize, dw: usize) -> Self {
        let (cn, sw, dw) = (channels as i64, sw as i64, dw as i64);
        let up = dw >= sw;
        let class = window_class(cn, sw, dw);
        Self {
            sw,
            dw,
            channels: cn,
            up,
            full: 16 * class,
            half: if !up && (class == 3 || cn == 3) {
                32
            } else {
                16
            },
            leaky: cn == 3 && !up && class == 3 && sw as f64 / dw as f64 >= 2.8,
            first: rdiv(sw << 31, dw) - (1 << 31) + (3 << 15),
            steps: std::array::from_fn(|i| rdiv((i as i64 * sw) << 16, dw)),
        }
    }

    /// Offset in Q16 of `i` destination pixels, `0 <= i <= 16`.
    fn step(&self, i: i64) -> i64 {
        self.steps[i as usize]
    }

    /// Centre-aligned source position (Q16) of destination pixel `x`.
    fn direct(&self, x: i64) -> i64 {
        rdiv(((x << 16) + 32768) * self.sw, self.dw) - 32768 + 1
    }

    /// Q32 advance between consecutive vectors of `per` pixels each.
    fn increment(&self, per: i64) -> i64 {
        rdiv((self.sw * per) << 32, self.dw)
    }

    /// Q16 anchor of vector `v`, the vectors advancing by `increment`.
    fn anchor(&self, v: i64, increment: i64) -> i64 {
        (self.first + v * increment) >> 16
    }

    /// Source elements and weight of the byte of channel `c` at Q16 position `x`.
    fn tap(&self, x: i64, c: i64, window: Window, leak: bool) -> (u32, u32, u16) {
        let ix = x >> 16;
        let weight = ((x & 0xFFFF) >> 1) as u16;
        let row = self.sw * self.channels;
        if self.up {
            let at = |i: i64| (i.clamp(0, self.sw - 1) * self.channels + c) as u32;
            return (at(ix), at(ix + 1), weight);
        }
        let seen = |e: i64| {
            let inside = e >= window.start && e < window.start + window.len;
            if inside && e < row {
                e as u32
            } else {
                row as u32
            }
        };
        let left = seen(ix * self.channels + c);
        let e = (ix + 1) * self.channels + c;
        let right = if leak && e >= 0 && e < row {
            e as u32
        } else {
            seen(e)
        };
        (left, right, weight)
    }
}

/// The block builder: collects blocks into segments.
struct Builder {
    row: usize,
    dst_len: usize,
    channels: u8,
    segments: Vec<Segment>,
}

impl Builder {
    /// Adds a block of `len` bytes from `out`, byte `k` given by `tap(k)`, loading `window`.
    fn push(
        &mut self,
        out: usize,
        len: usize,
        window: Window,
        tap: impl Fn(usize) -> (u32, u32, u16),
    ) {
        let mut block = Block {
            out,
            len,
            left: [0; 16],
            right: [0; 16],
            weight: [0; 16],
        };
        for k in 0..len {
            (block.left[k], block.right[k], block.weight[k]) = tap(k);
        }
        let Some(mut table) = self.lookup(&block, window) else {
            self.segments.push(Segment::Loose(block));
            return;
        };
        let mut regs = window.len as usize / 16;
        let pairs = self.channels == 1 && len == 16 && table.make_pairs();
        if pairs {
            regs = 2;
        }
        if let Some(Segment::Tables {
            regs: r,
            len: l,
            pairs: p,
            tables,
        }) = self.segments.last_mut()
            && (*r, *l, *p) == (regs, len, pairs)
        {
            tables.push(table);
            return;
        }
        self.segments.push(Segment::Tables {
            regs,
            len,
            pairs,
            tables: vec![table],
        });
    }

    /// The table form of `block`, if all its bytes lie in the window (or are zero), the window is in the
    /// row, and every right index equals `left.saturating_add(channels)` under table-lookup clamping.
    fn lookup(&self, block: &Block, window: Window) -> Option<Table> {
        let (base, bytes, row) = (window.start as usize, window.len as usize, self.row);
        if base + bytes > row || block.out + block.len > self.dst_len {
            return None;
        }
        let index = |e: u32| {
            (e as usize)
                .checked_sub(base)
                .filter(|rel| *rel < bytes)
                .map(|rel| rel as u8)
        };
        let mut table = Table {
            left: [255; 16],
            right: [255; 16],
            weight: [0; 16],
            base: base as u32,
            out: block.out as u32,
        };
        for k in 0..block.len {
            let l = index(block.left[k])?;
            let r = index(block.right[k])?;
            let exp = l.saturating_add(self.channels);
            if (usize::from(exp) < bytes) != (usize::from(r) < bytes)
                || (usize::from(r) < bytes && r != exp)
            {
                return None;
            }
            table.left[k] = l;
            table.right[k] = exp;
            table.weight[k] = block.weight[k] as i16;
        }
        Some(table)
    }
}

impl Plan {
    /// The plan for rows of `sw` pixels resized to `dw`, `channels` bytes per pixel.
    pub(crate) fn new(channels: usize, sw: usize, dw: usize) -> Self {
        let axis = Axis::new(channels, sw, dw);
        let len = dw * channels;
        let vectors = if (sw * channels) as i64 >= axis.full {
            2 * (len as i64 / 32)
        } else {
            0
        };
        let mut builder = Builder {
            row: sw * channels,
            dst_len: len,
            channels: channels as u8,
            segments: Vec::new(),
        };
        if channels == 3 {
            vectors_rgb(&axis, vectors, &mut builder);
            halves_rgb(&axis, vectors, &mut builder);
        } else {
            vectors_planar(&axis, vectors, &mut builder);
            halves_planar(&axis, vectors, &mut builder);
        }
        Self {
            src_len: sw * channels,
            dst_len: len,
            channels: channels as u8,
            segments: builder.segments,
        }
    }
}

/// Full vectors of 1, 2 or 4 channels.
fn vectors_planar(a: &Axis, count: i64, builder: &mut Builder) {
    let per = 16 / a.channels;
    let increment = a.increment(per);
    for v in 0..count {
        let g = a.anchor(v, increment);
        let base = (g >> 16).clamp(0, (a.sw * a.channels - a.full).max(0) / a.channels);
        let window = Window {
            start: base * a.channels,
            len: a.full,
        };
        builder.push(16 * v as usize, 16, window, |k| {
            let (p, c) = (k as i64 / a.channels, k as i64 % a.channels);
            a.tap(g + a.step(p), c, window, false)
        });
    }
}

/// Eight-byte tail blocks of 1, 2 or 4 channels, the last one pulled back to end at the row end.
fn halves_planar(a: &Axis, vectors: i64, builder: &mut Builder) {
    let per = 8 / a.channels;
    let mut d = vectors * (16 / a.channels);
    let mut p = a.direct(d);
    while d < a.dw {
        let back = d.min(a.dw - per);
        p -= (d - back) * a.step(1);
        d = back;
        let limit = (a.sw * a.channels - a.half) / a.channels;
        let base = (p >> 16).clamp(0, limit.max(0));
        let window = Window {
            start: base * a.channels,
            len: a.half,
        };
        builder.push((d * a.channels) as usize, 8, window, |k| {
            let (q, c) = (k as i64 / a.channels, k as i64 % a.channels);
            a.tap(p + a.step(q), c, window, false)
        });
        d += per;
        p += rdiv((a.sw * 8 / a.channels) << 16, a.dw);
    }
}

/// Full vectors of 3 channels, which come in triples of 16 pixels.
fn vectors_rgb(a: &Axis, count: i64, builder: &mut Builder) {
    let increment = a.increment(16);
    for v in 0..count {
        let g = a.anchor(v / 3, increment);
        let first = (v % 3) * 16;
        let low = (0..3)
            .map(|k| {
                let j = first + k;
                let ix = (g + a.step(j / 3)) >> 16;
                let ix = if a.up { ix.clamp(0, a.sw - 1) } else { ix };
                ix * 3 + j % 3
            })
            .min()
            .unwrap_or(0);
        let window = Window {
            start: low.clamp(0, (a.sw * 3 - a.full).max(0)),
            len: a.full,
        };
        builder.push(16 * v as usize, 16, window, |k| {
            let j = first + k as i64;
            a.tap(g + a.step(j / 3), j % 3, window, a.leaky && k == 15)
        });
    }
}

/// Eight-byte tail blocks of 3 channels.
fn halves_rgb(a: &Axis, vectors: i64, builder: &mut Builder) {
    let len = a.dw * 3;
    let mut e = 16 * vectors;
    while e < len {
        e = e.min(len - 8);
        let (x, c0) = (e / 3, e % 3);
        let (p0, p1) = (a.direct(x), a.direct(x + 1));
        let first = (p0 >> 16) * 3 + c0;
        let window = Window {
            start: first
                .min((p1 >> 16) * 3)
                .clamp(0, (a.sw * 3 - a.half).max(0)),
            len: a.half,
        };
        builder.push(e as usize, 8, window, |k| {
            let (pixel, c) = ((e + k as i64) / 3 - x, (e + k as i64) % 3);
            let (l, r, w) = a.tap(p0 + pixel * a.step(1), c, window, false);
            (
                l,
                r,
                if pixel == 0 && first < window.start {
                    0
                } else {
                    w
                },
            )
        });
        e += 8;
    }
}

/// Source rows and weight of `count` output rows starting at `first`, without allocation or per-row division.
pub(crate) struct VerticalIter {
    sh: i64,
    dh: i64,
    quotient: i64,
    rest: i64,
    step_q: i64,
    step_r: i64,
    remaining: usize,
}

impl VerticalIter {
    /// Creates an iterator for output rows `first..first + count` of a `sh` -> `dh` vertical resize.
    pub(crate) fn new(sh: usize, dh: usize, first: usize, count: usize) -> Self {
        let (sh_i, dh_i) = (sh as i64, dh as i64);
        let start = (((first as i64) << 16) + 32768) * sh_i + dh_i / 2;
        let step = 65536 * sh_i;
        Self {
            sh: sh_i,
            dh: dh_i,
            quotient: start / dh_i,
            rest: start % dh_i,
            step_q: step / dh_i,
            step_r: step % dh_i,
            remaining: count,
        }
    }
}

impl Iterator for VerticalIter {
    type Item = (usize, usize, u16);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            return None;
        }
        self.remaining -= 1;
        let position = self.quotient - 32768 + 1;
        self.quotient += self.step_q;
        self.rest += self.step_r;
        if self.rest >= self.dh {
            self.rest -= self.dh;
            self.quotient += 1;
        }
        let row = position >> 16;
        let at = |r: i64| r.clamp(0, self.sh - 1) as usize;
        Some((at(row), at(row + 1), ((position & 0xFFFF) >> 1) as u16))
    }
}

/// Source rows and weight of each output row.
#[cfg(test)]
pub(crate) fn vertical(sh: usize, dh: usize) -> Vec<(usize, usize, u16)> {
    VerticalIter::new(sh, dh, 0, dh).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use rstest::rstest;

    fn segments(plan: &Plan) -> (usize, usize) {
        let tables = plan
            .segments
            .iter()
            .filter(|s| matches!(s, Segment::Tables { .. }))
            .count();
        (tables, plan.segments.len() - tables)
    }

    #[rstest]
    #[case(1, 64, 53, 0)]
    #[case(1, 200, 90, 0)]
    #[case(1, 100, 35, 0)]
    #[case(3, 64, 53, 0)]
    #[case(4, 64, 128, 2)]
    fn typical_sizes_are_all_table_lookups(
        #[case] channels: usize,
        #[case] sw: usize,
        #[case] dw: usize,
        #[case] max_loose: usize,
    ) {
        let (tables, loose) = segments(&Plan::new(channels, sw, dw));
        assert!(tables > 0);
        assert!(loose <= max_loose, "got {loose} loose blocks");
    }

    /// How many 16 byte blocks of `plan` use the de-interleaving load.
    fn paired(plan: &Plan) -> usize {
        plan.segments
            .iter()
            .map(|s| match s {
                Segment::Tables {
                    pairs: true,
                    tables,
                    ..
                } => tables.len(),
                _ => 0,
            })
            .sum()
    }

    #[rstest]
    #[case(1, 1920, 960, true)]
    #[case(1, 256, 128, true)]
    #[case(1, 451, 225, true)]
    #[case(1, 64, 53, false)]
    #[case(1, 64, 128, false)]
    #[case(3, 1920, 960, false)]
    #[case(4, 1920, 960, false)]
    fn a_grey_shrink_by_two_pairs_even_and_odd_bytes(
        #[case] channels: usize,
        #[case] sw: usize,
        #[case] dw: usize,
        #[case] pairs: bool,
    ) {
        let plan = Plan::new(channels, sw, dw);
        assert_eq!(paired(&plan) > 0, pairs);
        // Pair windows stay inside the row and their indices still describe the same bytes.
        for segment in &plan.segments {
            if let Segment::Tables {
                pairs: true,
                tables,
                regs,
                ..
            } = segment
            {
                assert_eq!(*regs, 2);
                for t in tables {
                    assert!(t.base as usize + 32 <= sw);
                    assert!(
                        (0..16).all(|k| t.left[k] == 2 * k as u8 && t.right[k] == t.left[k] + 1)
                    );
                }
            }
        }
    }

    #[test]
    fn a_vector_reading_outside_its_window_is_a_loose_block() {
        // 3 channels shrunk by 3: the right neighbour of the last byte of a vector is read outside its window.
        let found = (30..200).any(|dw| segments(&Plan::new(3, 3 * dw, dw)).1 > 0);
        assert!(found);
    }

    #[test]
    fn a_window_wider_than_the_row_is_a_loose_block() {
        // Not a size KleidiCV accepts: the 16-byte window does not fit the 8-byte row.
        let (tables, loose) = segments(&Plan::new(1, 8, 4));
        assert_eq!((tables, loose > 0), (0, true));
    }

    #[test]
    fn the_blocks_cover_the_row() {
        for (channels, sw, dw) in [
            (1, 64, 53),
            (3, 64, 53),
            (4, 70, 33),
            (2, 40, 100),
            (3, 90, 31),
        ] {
            let plan = Plan::new(channels, sw, dw);
            let mut covered = vec![false; dw * channels];
            for segment in &plan.segments {
                match segment {
                    Segment::Loose(block) => covered[block.out..block.out + block.len].fill(true),
                    Segment::Tables { len, tables, .. } => {
                        for t in tables {
                            covered[t.out as usize..t.out as usize + len].fill(true);
                        }
                    }
                }
            }
            assert!(covered.iter().all(|c| *c), "{channels} {sw} {dw}");
        }
    }

    #[rstest]
    #[case(1, 100, 110, 1)]
    #[case(1, 100, 100, 2)]
    #[case(1, 100, 50, 2)]
    #[case(1, 100, 49, 3)]
    #[case(3, 100, 110, 2)]
    #[case(3, 100, 90, 2)]
    #[case(3, 100, 60, 2)]
    #[case(3, 100, 50, 3)]
    #[case(4, 100, 160, 1)]
    #[case(4, 100, 70, 2)]
    #[case(2, 100, 120, 1)]
    #[case(2, 100, 40, 3)]
    fn window_classes(#[case] channels: i64, #[case] sw: i64, #[case] dw: i64, #[case] want: i64) {
        assert_eq!(window_class(channels, sw, dw), want);
    }

    #[test]
    fn vertical_positions_stay_in_the_picture() {
        for (sh, dh) in [(48, 24), (48, 96), (1, 5), (7, 3), (100, 83)] {
            let rows = vertical(sh, dh);
            assert_eq!(rows.len(), dh);
            for (a, b, w) in &rows {
                assert!(*a < sh && *b < sh && *w < 32768);
            }
            let suffix: Vec<_> = VerticalIter::new(sh, dh, dh / 2, dh - dh / 2).collect();
            assert_eq!(suffix, rows[dh / 2..]);
        }
        assert_eq!(
            vertical(4, 4),
            vec![(0, 1, 0), (1, 2, 0), (2, 3, 0), (3, 3, 0)]
        );
    }
}
