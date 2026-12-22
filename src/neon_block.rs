//! Block-vectorized NEON catalog scanners, and kernels for pairs of byte arrays.
//!
//! Scanned one by one, records spend most of their time in reducing a popcount
//! vector and moving the sum to a general register. Here a block of records is
//! reduced with a `vpaddq` tree into one vector holding every record's
//! distance, compared against the threshold once, and compressed into a scalar
//! mask. Only blocks that contain a candidate leave the vector unit.
//!
//! Records that do not fill whole vectors are read with one that reaches into
//! the next record, or overlaps the vector before it, and has the extra lanes
//! masked off. They cost about as much as the next multiple of 16 bytes.
//!
//! Lane types are wide enough for the largest possible distance at every step
//! (`u8` sums up to 255, `u16` for records of up to 64 bytes), so all sums are
//! exact.

use crate::api::{ArrayScanner, NEAR_LIMIT};
use crate::block::{self, load_partial, with_block, Block};
use std::arch::aarch64::*;

#[inline(always)]
unsafe fn popcount16(record: *const u8, query: uint8x16_t) -> uint8x16_t {
    vcntq_u8(veorq_u8(vld1q_u8(record), query))
}

/// `v(0)..v(16)`, each the per-byte counts of one record or part of one, summed
/// into one lane each. Sums must fit a `u8`.
#[inline(always)]
unsafe fn sum16(v: impl Fn(usize) -> uint8x16_t) -> uint8x16_t {
    let t = |k: usize| vpaddq_u8(v(2 * k), v(2 * k + 1));
    let u = |k: usize| vpaddq_u8(t(2 * k), t(2 * k + 1));
    vpaddq_u8(vpaddq_u8(u(0), u(1)), vpaddq_u8(u(2), u(3)))
}

/// Bit `4 * lane` for every lane within `limit`, which must fit a `u8`.
#[inline(always)]
unsafe fn within_u8(totals: uint8x16_t, limit: u64) -> u64 {
    let hits = vcleq_u8(totals, vdupq_n_u8(limit as u8));
    // Narrow each 0x00/0xFF lane to a nibble, then keep one bit per lane.
    let nibbles = vshrn_n_u16(vreinterpretq_u16_u8(hits), 4);
    vget_lane_u64::<0>(vreinterpret_u64_u8(nibbles)) & 0x1111_1111_1111_1111
}

/// Bit `8 * lane` for every lane within `limit`, which must fit a `u16`.
#[inline(always)]
unsafe fn within_u16(totals: uint16x8_t, limit: u64) -> u64 {
    let hits = vmovn_u16(vcleq_u16(totals, vdupq_n_u16(limit as u16)));
    vget_lane_u64::<0>(vreinterpret_u64_u8(hits)) & 0x0101_0101_0101_0101
}

/// The rest of [`Block::visit`] for a block's distances, or `totals`.
#[inline(always)]
unsafe fn visit_u8(
    totals: uint8x16_t,
    limit: u64,
    f: impl FnMut(u64, usize) -> Option<u64>,
) -> Option<u64> {
    let within = within_u8(totals, limit);
    if within == 0 {
        return Some(limit);
    }
    let mut lanes = [0u8; 16];
    vst1q_u8(lanes.as_mut_ptr(), totals);
    visit_lanes::<_, 4>(&lanes, within, 0x1111_1111_1111_1111, limit, f)
}

/// [`visit_u8`] for `u16` distances.
#[inline(always)]
unsafe fn visit_u16(
    totals: uint16x8_t,
    limit: u64,
    f: impl FnMut(u64, usize) -> Option<u64>,
) -> Option<u64> {
    let within = within_u16(totals, limit);
    if within == 0 {
        return Some(limit);
    }
    let mut lanes = [0u16; 8];
    vst1q_u16(lanes.as_mut_ptr(), totals);
    visit_lanes::<_, 8>(&lanes, within, 0x0101_0101_0101_0101, limit, f)
}

/// Visits the lanes whose bit, `STRIDE` apart, is set in `within`; it is `all`
/// when every lane's is.
#[inline(always)]
fn visit_lanes<T: Copy + Into<u64>, const STRIDE: u32>(
    totals: &[T],
    mut within: u64,
    all: u64,
    mut limit: u64,
    mut f: impl FnMut(u64, usize) -> Option<u64>,
) -> Option<u64> {
    // Dense results visit every lane without searching for it.
    let dense = within == all;
    let mut lane = 0;
    while within != 0 {
        if !dense {
            lane = (within.trailing_zeros() / STRIDE) as usize;
        }
        within &= within - 1;
        limit = f(totals[lane].into(), lane)?;
        lane += 1;
    }
    Some(limit)
}

/// [`Block::visit_near`], where `start` is the first 16 bytes of the query.
#[inline(always)]
unsafe fn visit_near<B: Block>(
    block: &B,
    start: uint8x16_t,
    records: *const u8,
    mut limit: u64,
    near: &mut usize,
    mut f: impl FnMut(u64, usize) -> Option<u64>,
) -> Option<u64> {
    let width = block.width();
    let totals = sum16(|k| popcount16(records.add(k * width), start));
    let mut within = within_u8(totals, limit);
    while within != 0 {
        let lane = (within.trailing_zeros() / 4) as usize;
        within &= within - 1;
        *near += 1;
        let distance = block.distance(records.add(lane * width));
        if distance <= limit {
            limit = f(distance, lane)?;
        }
    }
    Some(limit)
}

/// Loaded at byte offset `n` (0 to 16), `0xFF` in the last `n` lanes and zero
/// in the others; at offset `32 - n`, `0xFF` in the first `n`.
static LANES: [u8; 48] = {
    let mut lanes = [0; 48];
    let mut i = 16;
    while i < 32 {
        lanes[i] = 0xFF;
        i += 1;
    }
    lanes
};

#[inline(always)]
unsafe fn first_lanes(n: usize) -> uint8x16_t {
    debug_assert!(n <= 16);
    vld1q_u8(LANES.as_ptr().add(32 - n))
}

#[inline(always)]
unsafe fn last_lanes(n: usize) -> uint8x16_t {
    debug_assert!(n <= 16);
    vld1q_u8(LANES.as_ptr().add(n))
}

/// 8-byte records, two to a vector.
#[derive(Clone, Copy)]
struct W8(uint8x16_t);

impl Block for W8 {
    const RECORDS: usize = 16;

    #[inline(always)]
    unsafe fn new(query: &[u8]) -> Self {
        assert_eq!(query.len(), 8);
        let query = query.as_ptr().cast::<u64>().read_unaligned();
        Self(vreinterpretq_u8_u64(vdupq_n_u64(query)))
    }

    #[inline(always)]
    fn width(&self) -> usize {
        8
    }

    #[inline(always)]
    unsafe fn distance(&self, record: *const u8) -> u64 {
        let query = vgetq_lane_u64::<0>(vreinterpretq_u64_u8(self.0));
        (record.cast::<u64>().read_unaligned() ^ query).count_ones() as u64
    }

    #[inline(always)]
    unsafe fn visit(
        &self,
        records: *const u8,
        limit: u64,
        f: impl FnMut(u64, usize) -> Option<u64>,
    ) -> Option<u64> {
        let v = |k: usize| popcount16(records.add(16 * k), self.0);
        let t = |k: usize| vpaddq_u8(v(2 * k), v(2 * k + 1));
        let totals = vpaddq_u8(vpaddq_u8(t(0), t(1)), vpaddq_u8(t(2), t(3)));
        visit_u8(totals, limit, f)
    }
}

/// Records of up to 16 bytes, one vector each. Unless `FULL` (16 bytes), loads
/// run into the records after it, and those lanes are masked off.
#[derive(Clone, Copy)]
struct Narrow<const FULL: bool> {
    width: usize,
    query: uint8x16_t,
    own: uint8x16_t,
}

impl<const FULL: bool> Narrow<FULL> {
    /// The record at `p`, then zeros. Reads nothing else.
    #[inline(always)]
    unsafe fn load(p: *const u8, width: usize) -> uint8x16_t {
        if FULL {
            return vld1q_u8(p);
        }
        let low = load_partial(p, width.min(8));
        let high = if width > 8 {
            load_partial(p.add(8), width - 8)
        } else {
            0
        };
        vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(low), vcreate_u64(high)))
    }
}

impl<const FULL: bool> Block for Narrow<FULL> {
    const RECORDS: usize = 16;

    #[inline(always)]
    unsafe fn new(query: &[u8]) -> Self {
        let width = query.len();
        assert!((1..=16).contains(&width) && (width == 16) == FULL);
        Self {
            width,
            query: Self::load(query.as_ptr(), width),
            own: first_lanes(width),
        }
    }

    #[inline(always)]
    fn width(&self) -> usize {
        if FULL {
            16
        } else {
            self.width
        }
    }

    #[inline(always)]
    fn overread(&self) -> usize {
        16 - self.width()
    }

    #[inline(always)]
    unsafe fn distance(&self, record: *const u8) -> u64 {
        let x = veorq_u8(Self::load(record, self.width), self.query);
        u64::from(vaddlvq_u8(vcntq_u8(x)))
    }

    #[inline(always)]
    unsafe fn visit(
        &self,
        records: *const u8,
        limit: u64,
        f: impl FnMut(u64, usize) -> Option<u64>,
    ) -> Option<u64> {
        let width = self.width();
        let totals = sum16(|k| {
            let x = veorq_u8(vld1q_u8(records.add(k * width)), self.query);
            vcntq_u8(if FULL { x } else { vandq_u8(x, self.own) })
        });
        visit_u8(totals, limit, f)
    }
}

/// Records of 17 to 64 bytes, `C` vectors each. The last of them ends with the
/// record and has the lanes it shares with the vector before masked off. With
/// `FULL`, records are `16 * C` bytes, and there are none.
#[derive(Clone, Copy)]
struct Wide<const C: usize, const FULL: bool> {
    width: usize,
    query: [uint8x16_t; C],
    fresh: uint8x16_t,
}

impl<const C: usize, const FULL: bool> Wide<C, FULL> {
    /// Per-lane popcount of one record (at most `8 * C` per lane).
    #[inline(always)]
    unsafe fn lanes(&self, record: *const u8) -> uint8x16_t {
        let x = veorq_u8(vld1q_u8(record.add(self.width() - 16)), self.query[C - 1]);
        let mut lanes = vcntq_u8(if FULL { x } else { vandq_u8(x, self.fresh) });
        for k in 0..C - 1 {
            lanes = vaddq_u8(lanes, popcount16(record.add(16 * k), self.query[k]));
        }
        lanes
    }
}

impl<const C: usize, const FULL: bool> Block for Wide<C, FULL> {
    const RECORDS: usize = 8;
    const HAS_NEAR: bool = true;

    #[inline(always)]
    unsafe fn new(query: &[u8]) -> Self {
        let width = query.len();
        assert!((2..=4).contains(&C) && width.div_ceil(16) == C && (width == 16 * C || !FULL));
        let mut chunks = [vld1q_u8(query.as_ptr().add(width - 16)); C];
        for (k, chunk) in chunks[..C - 1].iter_mut().enumerate() {
            *chunk = vld1q_u8(query.as_ptr().add(16 * k));
        }
        Self {
            width,
            query: chunks,
            fresh: last_lanes(width - 16 * (C - 1)),
        }
    }

    #[inline(always)]
    fn width(&self) -> usize {
        if FULL {
            16 * C
        } else {
            self.width
        }
    }

    #[inline(always)]
    unsafe fn distance(&self, record: *const u8) -> u64 {
        u64::from(vaddlvq_u8(self.lanes(record)))
    }

    #[inline(always)]
    unsafe fn visit(
        &self,
        records: *const u8,
        limit: u64,
        f: impl FnMut(u64, usize) -> Option<u64>,
    ) -> Option<u64> {
        let width = self.width();
        let v = |k: usize| self.lanes(records.add(k * width));
        let t = |k: usize| vpaddq_u8(v(2 * k), v(2 * k + 1));
        let totals = if C < 4 {
            vpaddlq_u8(vpaddq_u8(vpaddq_u8(t(0), t(1)), vpaddq_u8(t(2), t(3))))
        } else {
            // Eight lanes of 32 would overflow a `u8`.
            let u = |k: usize| vpaddlq_u8(vpaddq_u8(t(2 * k), t(2 * k + 1)));
            vpaddq_u16(u(0), u(1))
        };
        visit_u16(totals, limit, f)
    }

    #[inline(always)]
    unsafe fn visit_near(
        &self,
        records: *const u8,
        limit: u64,
        near: &mut usize,
        f: impl FnMut(u64, usize) -> Option<u64>,
    ) -> Option<u64> {
        visit_near(self, self.query[0], records, limit, near, f)
    }
}

/// Records of more than 64 bytes, compared one at a time and given up once over
/// the limit. The last vector is read as in [`Wide`].
#[derive(Clone, Copy)]
struct Long {
    width: usize,
    query: *const u8,
    fresh: uint8x16_t,
    /// Vectors before the last, beyond a multiple of 64 bytes.
    odd: usize,
}

impl Long {
    /// The distance, or if that is over `limit`, a number that also is.
    #[inline(always)]
    unsafe fn distance_within(&self, record: *const u8, limit: u64) -> u64 {
        let v = |at: usize| popcount16(record.add(at), vld1q_u8(self.query.add(at)));
        if limit <= NEAR_LIMIT {
            let start = u64::from(vaddlvq_u8(v(0)));
            if start > limit {
                return start;
            }
        }
        // Per-lane popcount of 64 bytes (at most 32 per lane).
        let four = |at: usize| {
            vaddq_u8(
                vaddq_u8(v(at), v(at + 16)),
                vaddq_u8(v(at + 32), v(at + 48)),
            )
        };
        let last = self.width - 16;
        let end = (self.width - 1) / 64 * 64;
        let mut distance = 0;
        let mut at = 0;
        while at + 128 <= end {
            distance += u64::from(vaddlvq_u8(vaddq_u8(four(at), four(at + 64))));
            if distance > limit {
                return distance;
            }
            at += 128;
        }

        let x = veorq_u8(vld1q_u8(record.add(last)), vld1q_u8(self.query.add(last)));
        let mut lanes = vcntq_u8(vandq_u8(x, self.fresh));
        if at < end {
            lanes = vaddq_u8(lanes, four(at));
        }
        // The same for every record, so these branches are free.
        if self.odd > 0 {
            lanes = vaddq_u8(lanes, v(end));
        }
        if self.odd > 1 {
            lanes = vaddq_u8(lanes, v(end + 16));
        }
        if self.odd > 2 {
            lanes = vaddq_u8(lanes, v(end + 32));
        }
        distance + u64::from(vaddlvq_u8(lanes))
    }
}

impl Block for Long {
    const RECORDS: usize = 1;
    const HAS_NEAR: bool = true;

    #[inline(always)]
    unsafe fn new(query: &[u8]) -> Self {
        let width = query.len();
        assert!(width > 64);
        Self {
            width,
            query: query.as_ptr(),
            fresh: last_lanes((width - 1) % 16 + 1),
            odd: (width - 1) / 16 % 4,
        }
    }

    #[inline(always)]
    fn width(&self) -> usize {
        self.width
    }

    #[inline(always)]
    unsafe fn distance(&self, record: *const u8) -> u64 {
        self.distance_within(record, u64::MAX)
    }

    #[inline(always)]
    unsafe fn visit(
        &self,
        records: *const u8,
        limit: u64,
        mut f: impl FnMut(u64, usize) -> Option<u64>,
    ) -> Option<u64> {
        let distance = self.distance_within(records, limit);
        if distance <= limit {
            return f(distance, 0);
        }
        Some(limit)
    }

    #[inline(always)]
    unsafe fn visit_near(
        &self,
        records: *const u8,
        limit: u64,
        near: &mut usize,
        f: impl FnMut(u64, usize) -> Option<u64>,
    ) -> Option<u64> {
        visit_near(self, vld1q_u8(self.query), records, limit, near, f)
    }
}

/// Evaluates `$body` with `$B` as the [`Block`] for records of `$width` bytes.
macro_rules! with_scanner {
    ($width:expr, $B:ident => $body:expr) => {
        with_block!($width, $B => $body, {
            8 => W8,
            1..=15 => Narrow<false>,
            16 => Narrow<true>,
            17..=31 => Wide<2, false>,
            32 => Wide<2, true>,
            33..=47 => Wide<3, false>,
            48 => Wide<3, true>,
            49..=63 => Wide<4, false>,
            64 => Wide<4, true>,
            65.. => Long,
        })
    };
}

/// The scanners for records of `width` bytes.
#[inline]
pub(crate) fn scanner(width: usize) -> ArrayScanner {
    // SAFETY: `with_scanner` selects the type for the width.
    with_scanner!(width, B => ArrayScanner {
        first: |records, query, max_dist| unsafe { block::first::<B>(records, query, max_dist) },
        best: |records, query, max_dist| unsafe { block::best::<B>(records, query, max_dist) },
        all: |records, query, max_dist| unsafe { block::all::<B>(records, query, max_dist) },
    })
}

/// Calls `f(distance, index)` for every record within `max_dist`, in order.
#[inline]
pub(crate) fn visit_matches(
    records: &[u8],
    query: &[u8],
    max_dist: i64,
    f: impl FnMut(u64, usize),
) {
    // SAFETY: `with_scanner` selects the type for the width.
    with_scanner!(query.len(), B => unsafe { block::visit::<B>(records, query, max_dist, f) })
}

/// The distance between inputs of the same length, more than 64 bytes, or
/// `u64::MAX` if it is over `max_dist` and that is not negative.
pub(crate) fn long_distance(a: &[u8], b: &[u8], max_dist: i64) -> u64 {
    assert_eq!(a.len(), b.len());
    let limit = u64::try_from(max_dist).unwrap_or(u64::MAX);
    // SAFETY: `Long` handles any width over 64 bytes, and checks it.
    let distance = unsafe { Long::new(b).distance_within(a.as_ptr(), limit) };
    if distance > limit {
        u64::MAX
    } else {
        distance
    }
}

/// Distance between two `WIDTH`-byte records for the pairwise widths.
///
/// SAFETY: `a` and `b` are valid for `WIDTH` bytes.
#[inline(always)]
unsafe fn pair_distance<const WIDTH: usize>(a: *const u8, b: *const u8) -> u64 {
    match WIDTH {
        8 => (a.cast::<u64>().read_unaligned() ^ b.cast::<u64>().read_unaligned()).count_ones()
            as u64,
        20 => {
            let head = vaddlvq_u8(vcntq_u8(veorq_u8(vld1q_u8(a), vld1q_u8(b)))) as u64;
            let tail =
                a.add(16).cast::<u32>().read_unaligned() ^ b.add(16).cast::<u32>().read_unaligned();
            head + tail.count_ones() as u64
        }
        _ => {
            // Multiples of 16 up to 64 bytes: at most 32 per lane.
            let mut lanes = vdupq_n_u8(0);
            for chunk in 0..WIDTH / 16 {
                let x = veorq_u8(vld1q_u8(a.add(16 * chunk)), vld1q_u8(b.add(16 * chunk)));
                lanes = vaddq_u8(lanes, vcntq_u8(x));
            }
            vaddlvq_u8(lanes) as u64
        }
    }
}

/// Call `emit(index, distance)` for every record pair, four pairs per
/// iteration so the independent reductions overlap.
#[inline(always)]
fn for_each_pair<const WIDTH: usize>(a: &[u8], b: &[u8], mut emit: impl FnMut(usize, u64)) {
    assert!(matches!(WIDTH, 8 | 16 | 20 | 32 | 64));
    assert_eq!(a.len(), b.len());
    let count = a.len() / WIDTH;
    let (ap, bp) = (a.as_ptr(), b.as_ptr());
    let mut i = 0;
    unsafe {
        while i + 4 <= count {
            let d0 = pair_distance::<WIDTH>(ap.add(i * WIDTH), bp.add(i * WIDTH));
            let d1 = pair_distance::<WIDTH>(ap.add((i + 1) * WIDTH), bp.add((i + 1) * WIDTH));
            let d2 = pair_distance::<WIDTH>(ap.add((i + 2) * WIDTH), bp.add((i + 2) * WIDTH));
            let d3 = pair_distance::<WIDTH>(ap.add((i + 3) * WIDTH), bp.add((i + 3) * WIDTH));
            emit(i, d0);
            emit(i + 1, d1);
            emit(i + 2, d2);
            emit(i + 3, d3);
            i += 4;
        }
        while i < count {
            emit(
                i,
                pair_distance::<WIDTH>(ap.add(i * WIDTH), bp.add(i * WIDTH)),
            );
            i += 1;
        }
    }
}

/// Widths with a dedicated pairwise kernel.
#[inline]
pub(crate) fn has_pairwise_kernel(width: usize) -> bool {
    matches!(width, 8 | 16 | 20 | 32 | 64)
}

macro_rules! dispatch_pair_width {
    ($width:expr, $body:ident) => {
        match $width {
            8 => $body!(8),
            16 => $body!(16),
            20 => $body!(20),
            32 => $body!(32),
            64 => $body!(64),
            _ => unreachable!("no pairwise kernel for width {}", $width),
        }
    };
}

/// Pairwise distances for a width accepted by [`has_pairwise_kernel`].
pub(crate) fn pairwise_distances(a: &[u8], b: &[u8], width: usize) -> Vec<u64> {
    let mut out = Vec::with_capacity(a.len() / width);
    macro_rules! run {
        ($w:literal) => {
            for_each_pair::<$w>(a, b, |_, d| out.push(d))
        };
    }
    dispatch_pair_width!(width, run);
    out
}

/// Write little-endian pairwise distances into `out` (8 bytes per record) for
/// a width accepted by [`has_pairwise_kernel`].
pub(crate) fn pairwise_distances_into(a: &[u8], b: &[u8], width: usize, out: &mut [u8]) {
    assert_eq!(out.len(), a.len() / width * 8);
    macro_rules! run {
        ($w:literal) => {
            for_each_pair::<$w>(a, b, |i, d| {
                out[i * 8..i * 8 + 8].copy_from_slice(&d.to_le_bytes())
            })
        };
    }
    dispatch_pair_width!(width, run);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block::tests::{check_scanner, distance, pseudo_random, widths};

    #[test]
    fn scanners_match_oracle() {
        for width in widths() {
            check_scanner(width, scanner(width));
        }
    }

    #[test]
    fn long_distance_matches_oracle() {
        for len in (65..=300).chain([1000, 4096]) {
            let a = pseudo_random(len, 1);
            let mut near = a.clone();
            near[len / 2] ^= 1;
            near[len - 1] ^= 0x80;
            for b in [pseudo_random(len, 2), near] {
                let want = distance(&a, &b) as i64;
                for max_dist in [-1, 0, want - 1, want, want + 1, i64::MAX] {
                    let within = max_dist < 0 || want <= max_dist;
                    assert_eq!(
                        long_distance(&a, &b, max_dist),
                        if within { want as u64 } else { u64::MAX },
                        "len={len} distance={want} max_dist={max_dist}"
                    );
                }
            }
        }
    }

    #[test]
    fn pairwise_matches_oracle() {
        for width in [8usize, 16, 20, 32, 64] {
            for count in [0usize, 1, 3, 4, 5, 8, 17, 40] {
                let a = pseudo_random(count * width, 0x11 + width as u64);
                let mut b = pseudo_random(count * width, 0x22 + width as u64);
                if count > 1 {
                    b[..width]
                        .iter_mut()
                        .zip(&a[..width])
                        .for_each(|(y, x)| *y = !x);
                }
                let want: Vec<u64> = a
                    .chunks_exact(width)
                    .zip(b.chunks_exact(width))
                    .map(|(x, y)| distance(x, y))
                    .collect();
                assert_eq!(pairwise_distances(&a, &b, width), want, "width={width}");
                let mut out = vec![0u8; count * 8];
                pairwise_distances_into(&a, &b, width, &mut out);
                let got: Vec<u64> = out
                    .chunks_exact(8)
                    .map(|chunk| u64::from_le_bytes(chunk.try_into().unwrap()))
                    .collect();
                assert_eq!(got, want, "into width={width}");
            }
        }
        assert!(!has_pairwise_kernel(24));
    }
}
