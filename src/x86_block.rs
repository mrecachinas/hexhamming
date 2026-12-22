//! AVX2 and AVX-512 catalog scanners, and AVX2 pairwise kernels.
//!
//! With AVX2, records of up to 64 bytes are counted a word at a time, which
//! POPCNT does about as fast as a VPSHUFB table does whole vectors, without the
//! horizontal sums. Longer ones use the table. A last word or vector that the
//! record does not fill is read so that it ends with the record, and the bytes
//! it shares with the one before are masked off.
//!
//! With AVX-512, records of 8, 16, 32 and 64 bytes are compared in blocks of 16.
//! Each block is XORed with the broadcast query and counted per 8-byte lane with
//! VPOPCNTQ. A tree of VPERMT2D even/odd selections and adds then folds those
//! partial counts into one ZMM holding the 16 distances as u32 lanes in record
//! order, so one unsigned compare yields a 16-bit hit mask and blocks without
//! hits need no scalar work. Per 16 records the fold costs 1 (8 B), 5 (16 B), 13
//! (32 B) or 29 (64 B) shuffle/add uops on top of one load+XOR and one VPOPCNTQ
//! per 64 bytes. (VPOPCNTQ instead of VPOPCNTB + VPSADBW saves one port-5 uop
//! per 64 bytes on Intel.)

use crate::api::{ArrayScanner, NEAR_LIMIT};
use crate::block::{self, load_partial, with_block, Block};
use crate::ALGO_AVX512;
use std::arch::x86_64::*;

#[inline(always)]
unsafe fn load8(p: *const u8) -> u64 {
    p.cast::<u64>().read_unaligned()
}

#[inline(always)]
unsafe fn popcount8(record: *const u8, query: u64) -> u64 {
    u64::from((load8(record) ^ query).count_ones())
}

/// [`Block::visit`] for `count` records whose distances are computed one by one.
#[inline(always)]
unsafe fn visit_each(
    count: usize,
    limit: u64,
    distance: impl Fn(usize) -> u64,
    mut f: impl FnMut(u64, usize) -> Option<u64>,
) -> Option<u64> {
    let mut next = limit;
    for lane in 0..count {
        let distance = distance(lane);
        if distance <= limit {
            next = f(distance, lane)?;
        }
    }
    Some(next)
}

/// Whether the first 16 bytes of `record` and `query` are within `limit`.
#[inline(always)]
unsafe fn is_near(record: *const u8, query: *const u8, limit: u64) -> bool {
    popcount8(record, load8(query)) + popcount8(record.add(8), load8(query.add(8))) <= limit
}

/// [`Block::visit_near`].
#[inline(always)]
unsafe fn visit_near<B: Block>(
    block: &B,
    query: *const u8,
    records: *const u8,
    limit: u64,
    near: &mut usize,
    mut f: impl FnMut(u64, usize) -> Option<u64>,
) -> Option<u64> {
    let mut next = limit;
    for lane in 0..16 {
        let record = records.add(lane * block.width());
        if is_near(record, query, limit) {
            *near += 1;
            let distance = block.distance(record);
            if distance <= limit {
                next = f(distance, lane)?;
            }
        }
    }
    Some(next)
}

/// Records of fewer than 8 bytes. Loads run into the records after them, and
/// those bytes are masked off.
#[derive(Clone, Copy)]
struct Short {
    width: usize,
    query: u64,
    own: u64,
}

impl Block for Short {
    const RECORDS: usize = 8;

    #[inline(always)]
    unsafe fn new(query: &[u8]) -> Self {
        let width = query.len();
        assert!((1..8).contains(&width));
        Self {
            width,
            query: load_partial(query.as_ptr(), width),
            own: u64::MAX >> (64 - 8 * width),
        }
    }

    #[inline(always)]
    fn width(&self) -> usize {
        self.width
    }

    #[inline(always)]
    fn overread(&self) -> usize {
        8 - self.width
    }

    #[inline(always)]
    unsafe fn distance(&self, record: *const u8) -> u64 {
        u64::from((load_partial(record, self.width) ^ self.query).count_ones())
    }

    #[inline(always)]
    unsafe fn visit(
        &self,
        records: *const u8,
        limit: u64,
        f: impl FnMut(u64, usize) -> Option<u64>,
    ) -> Option<u64> {
        let distance = |lane: usize| {
            let x = load8(records.add(lane * self.width)) ^ self.query;
            u64::from((x & self.own).count_ones())
        };
        visit_each(Self::RECORDS, limit, distance, f)
    }
}

/// Records of 8 to 64 bytes, `N` words each. With `FULL`, that is `8 * N` bytes,
/// and there is nothing to mask off.
#[derive(Clone, Copy)]
struct Words<const N: usize, const FULL: bool> {
    width: usize,
    query: [u64; N],
    fresh: u64,
}

impl<const N: usize, const FULL: bool> Block for Words<N, FULL> {
    const RECORDS: usize = if N <= 2 { 8 } else { 4 };
    const HAS_NEAR: bool = N > 2;

    #[inline(always)]
    unsafe fn new(query: &[u8]) -> Self {
        let width = query.len();
        assert!((1..=8).contains(&N) && width.div_ceil(8) == N && (width == 8 * N || !FULL));
        let mut words = [load8(query.as_ptr().add(width - 8)); N];
        for (k, word) in words[..N - 1].iter_mut().enumerate() {
            *word = load8(query.as_ptr().add(8 * k));
        }
        Self {
            width,
            query: words,
            fresh: u64::MAX << (8 * (8 * N - width)),
        }
    }

    #[inline(always)]
    fn width(&self) -> usize {
        if FULL {
            8 * N
        } else {
            self.width
        }
    }

    #[inline(always)]
    unsafe fn distance(&self, record: *const u8) -> u64 {
        let mut distance = 0;
        for k in 0..N - 1 {
            distance += popcount8(record.add(8 * k), self.query[k]);
        }
        let x = load8(record.add(self.width() - 8)) ^ self.query[N - 1];
        distance + u64::from((if FULL { x } else { x & self.fresh }).count_ones())
    }

    #[inline(always)]
    unsafe fn visit(
        &self,
        records: *const u8,
        limit: u64,
        f: impl FnMut(u64, usize) -> Option<u64>,
    ) -> Option<u64> {
        let distance = |lane: usize| self.distance(records.add(lane * self.width()));
        visit_each(Self::RECORDS, limit, distance, f)
    }

    #[inline(always)]
    unsafe fn visit_near(
        &self,
        records: *const u8,
        limit: u64,
        near: &mut usize,
        f: impl FnMut(u64, usize) -> Option<u64>,
    ) -> Option<u64> {
        visit_near(self, self.query.as_ptr().cast(), records, limit, near, f)
    }
}

/// Loaded so that it ends `n` bytes past the middle, `0xFF` in the last `n`
/// lanes of a vector and zero in the others.
static LANES: [u8; 128] = {
    let mut lanes = [0; 128];
    let mut i = 64;
    while i < 128 {
        lanes[i] = 0xFF;
        i += 1;
    }
    lanes
};

/// What [`Long`] needs from a vector of `BYTES` bytes.
trait Vector: Copy {
    const BYTES: usize;

    unsafe fn load(p: *const u8) -> Self;
    unsafe fn xor(self, other: Self) -> Self;
    unsafe fn and(self, other: Self) -> Self;
    /// Bit counts per lane. At least 31 of them can be added without overflow.
    unsafe fn popcount(self) -> Self;
    /// Adds the lanes of two bit counts.
    unsafe fn add(self, other: Self) -> Self;
    /// The sum of a bit count's lanes.
    unsafe fn sum(self) -> u64;
}

impl Vector for __m256i {
    const BYTES: usize = 32;

    #[inline(always)]
    unsafe fn popcount(self) -> Self {
        let table = _mm256_setr_epi8(
            0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2,
            3, 3, 4,
        );
        let nibble = _mm256_set1_epi8(0x0F);
        let low = _mm256_and_si256(self, nibble);
        let high = _mm256_and_si256(_mm256_srli_epi16::<4>(self), nibble);
        _mm256_add_epi8(
            _mm256_shuffle_epi8(table, low),
            _mm256_shuffle_epi8(table, high),
        )
    }

    #[inline(always)]
    unsafe fn load(p: *const u8) -> Self {
        _mm256_loadu_si256(p.cast())
    }

    #[inline(always)]
    unsafe fn xor(self, other: Self) -> Self {
        _mm256_xor_si256(self, other)
    }

    #[inline(always)]
    unsafe fn and(self, other: Self) -> Self {
        _mm256_and_si256(self, other)
    }

    #[inline(always)]
    unsafe fn add(self, other: Self) -> Self {
        _mm256_add_epi8(self, other)
    }

    #[inline(always)]
    unsafe fn sum(self) -> u64 {
        let sums = _mm256_sad_epu8(self, _mm256_setzero_si256());
        let sums = _mm_add_epi64(
            _mm256_castsi256_si128(sums),
            _mm256_extracti128_si256::<1>(sums),
        );
        _mm_cvtsi128_si64(_mm_add_epi64(sums, _mm_unpackhi_epi64(sums, sums))) as u64
    }
}

impl Vector for __m512i {
    const BYTES: usize = 64;

    #[inline(always)]
    unsafe fn popcount(self) -> Self {
        _mm512_popcnt_epi64(self)
    }

    #[inline(always)]
    unsafe fn load(p: *const u8) -> Self {
        _mm512_loadu_si512(p.cast())
    }

    #[inline(always)]
    unsafe fn xor(self, other: Self) -> Self {
        _mm512_xor_si512(self, other)
    }

    #[inline(always)]
    unsafe fn and(self, other: Self) -> Self {
        _mm512_and_si512(self, other)
    }

    #[inline(always)]
    unsafe fn add(self, other: Self) -> Self {
        _mm512_add_epi64(self, other)
    }

    #[inline(always)]
    unsafe fn sum(self) -> u64 {
        _mm512_reduce_add_epi64(self) as u64
    }
}

/// Records of more than 64 bytes, compared one at a time and given up once over
/// the limit.
#[derive(Clone, Copy)]
struct Long<V> {
    width: usize,
    query: *const u8,
    fresh: V,
    /// Vectors before the last, beyond a multiple of 4.
    odd: usize,
}

impl<V: Vector> Long<V> {
    /// The distance, or if that is over `limit`, a number that also is.
    #[inline(always)]
    unsafe fn distance_within(&self, record: *const u8, limit: u64) -> u64 {
        let xor = |at: usize| V::load(record.add(at)).xor(V::load(self.query.add(at)));
        let v = |at: usize| xor(at).popcount();
        let four = |at: usize| {
            let (a, b) = (v(at).add(v(at + V::BYTES)), at + 2 * V::BYTES);
            a.add(v(b).add(v(b + V::BYTES)))
        };
        let end = (self.width - 1) / (4 * V::BYTES) * (4 * V::BYTES);
        let mut distance = 0;
        let mut at = 0;
        while at + 8 * V::BYTES <= end {
            distance += four(at).add(four(at + 4 * V::BYTES)).sum();
            if distance > limit {
                return distance;
            }
            at += 8 * V::BYTES;
        }

        let mut lanes = xor(self.width - V::BYTES).and(self.fresh).popcount();
        if at < end {
            lanes = lanes.add(four(at));
        }
        // The same for every record, so these branches are free.
        if self.odd > 0 {
            lanes = lanes.add(v(end));
        }
        if self.odd > 1 {
            lanes = lanes.add(v(end + V::BYTES));
        }
        if self.odd > 2 {
            lanes = lanes.add(v(end + 2 * V::BYTES));
        }
        distance + lanes.sum()
    }
}

impl<V: Vector> Block for Long<V> {
    const RECORDS: usize = 1;
    const HAS_NEAR: bool = true;

    #[inline(always)]
    unsafe fn new(query: &[u8]) -> Self {
        let width = query.len();
        assert!(width > 64);
        let fresh = (width - 1) % V::BYTES + 1;
        Self {
            width,
            query: query.as_ptr(),
            fresh: V::load(LANES.as_ptr().add(64 + fresh - V::BYTES)),
            odd: (width - 1) / V::BYTES % 4,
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
        f: impl FnMut(u64, usize) -> Option<u64>,
    ) -> Option<u64> {
        if limit <= NEAR_LIMIT && !is_near(records, self.query, limit) {
            return Some(limit);
        }
        visit_each(1, limit, |_| self.distance_within(records, limit), f)
    }

    #[inline(always)]
    unsafe fn visit_near(
        &self,
        records: *const u8,
        limit: u64,
        near: &mut usize,
        f: impl FnMut(u64, usize) -> Option<u64>,
    ) -> Option<u64> {
        visit_near(self, self.query, records, limit, near, f)
    }
}

/// The even u32 lanes of `a` followed by the even u32 lanes of `b`.
#[inline(always)]
unsafe fn even_dwords(a: __m512i, b: __m512i) -> __m512i {
    let idx = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    _mm512_permutex2var_epi32(a, idx, b)
}

/// `a` and `b` hold consecutive records whose partial sums fill groups of an
/// even number of adjacent u32 lanes. Returns `a`'s records then `b`'s with
/// adjacent partial sums added: half the group size, same record order.
#[inline(always)]
unsafe fn fold_pairs(a: __m512i, b: __m512i) -> __m512i {
    let odd = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
    _mm512_add_epi32(even_dwords(a, b), _mm512_permutex2var_epi32(a, odd, b))
}

/// Bit counts of `records ^ query` for 64 bytes, one per 8-byte lane.
#[inline(always)]
unsafe fn lane_counts(records: *const u8, query: __m512i) -> __m512i {
    let x = _mm512_xor_si512(_mm512_loadu_si512(records as *const __m512i), query);
    _mm512_popcnt_epi64(x)
}

/// The query repeated once per record slot of a ZMM.
#[inline(always)]
unsafe fn broadcast_query<const WIDTH: usize>(query: *const u8) -> __m512i {
    match WIDTH {
        8 => _mm512_set1_epi64(core::ptr::read_unaligned(query as *const i64)),
        16 => _mm512_broadcast_i32x4(_mm_loadu_si128(query as *const __m128i)),
        32 => _mm512_broadcast_i64x4(_mm256_loadu_si256(query as *const __m256i)),
        64 => _mm512_loadu_si512(query as *const __m512i),
        _ => core::hint::unreachable_unchecked(),
    }
}

/// The 256 bytes at `records` reduced to 16 u32 lanes of per-record partial
/// sums in record order: `WIDTH / 16` lanes per record for WIDTH >= 16.
#[inline(always)]
unsafe fn fold256(records: *const u8, query: __m512i) -> __m512i {
    fold_pairs(
        even_dwords(
            lane_counts(records, query),
            lane_counts(records.add(64), query),
        ),
        even_dwords(
            lane_counts(records.add(128), query),
            lane_counts(records.add(192), query),
        ),
    )
}

/// Distances of the 16 records at `records`, as u32 lanes in record order.
///
/// SAFETY: `records` must be valid for `16 * WIDTH` readable bytes.
#[inline(always)]
unsafe fn block16_distances<const WIDTH: usize>(records: *const u8, query: __m512i) -> __m512i {
    match WIDTH {
        // Each 8-byte lane is one whole record.
        8 => even_dwords(
            lane_counts(records, query),
            lane_counts(records.add(64), query),
        ),
        16 => fold256(records, query),
        32 => fold_pairs(fold256(records, query), fold256(records.add(256), query)),
        64 => fold_pairs(
            fold_pairs(fold256(records, query), fold256(records.add(256), query)),
            fold_pairs(
                fold256(records.add(512), query),
                fold256(records.add(768), query),
            ),
        ),
        _ => core::hint::unreachable_unchecked(),
    }
}

/// Records of 8, 16, 32 or 64 bytes, 16 at a time.
#[derive(Clone, Copy)]
struct Zmm<const WIDTH: usize> {
    blocks: __m512i,
    query: *const u8,
}

impl<const WIDTH: usize> Block for Zmm<WIDTH> {
    const RECORDS: usize = 16;

    #[inline(always)]
    unsafe fn new(query: &[u8]) -> Self {
        assert!(matches!(WIDTH, 8 | 16 | 32 | 64) && query.len() == WIDTH);
        Self {
            blocks: broadcast_query::<WIDTH>(query.as_ptr()),
            query: query.as_ptr(),
        }
    }

    #[inline(always)]
    fn width(&self) -> usize {
        WIDTH
    }

    #[inline(always)]
    unsafe fn distance(&self, record: *const u8) -> u64 {
        pair_distance::<WIDTH>(record, self.query)
    }

    #[inline(always)]
    unsafe fn visit(
        &self,
        records: *const u8,
        limit: u64,
        mut f: impl FnMut(u64, usize) -> Option<u64>,
    ) -> Option<u64> {
        let distances = block16_distances::<WIDTH>(records, self.blocks);
        let mut hits = _mm512_cmple_epu32_mask(distances, _mm512_set1_epi32(limit as i32));
        let mut next = limit;
        if hits != 0 {
            let mut lanes = [0u32; 16];
            _mm512_storeu_si512(lanes.as_mut_ptr() as *mut __m512i, distances);
            while hits != 0 {
                let lane = hits.trailing_zeros() as usize;
                hits &= hits - 1;
                next = f(u64::from(lanes[lane]), lane)?;
            }
        }
        Some(next)
    }
}

/// The drivers in [`block`], compiled for `$features`.
macro_rules! scanners {
    ($module:ident, $features:literal) => {
        mod $module {
            use super::*;

            #[target_feature(enable = $features)]
            pub(super) unsafe fn first<B: Block>(
                records: &[u8],
                query: &[u8],
                max_dist: i64,
            ) -> Option<usize> {
                block::first::<B>(records, query, max_dist)
            }

            #[target_feature(enable = $features)]
            pub(super) unsafe fn best<B: Block>(
                records: &[u8],
                query: &[u8],
                max_dist: i64,
            ) -> Option<(u64, usize)> {
                block::best::<B>(records, query, max_dist)
            }

            #[target_feature(enable = $features)]
            pub(super) unsafe fn all<B: Block>(
                records: &[u8],
                query: &[u8],
                max_dist: i64,
            ) -> Vec<(u64, usize)> {
                block::all::<B>(records, query, max_dist)
            }

            #[target_feature(enable = $features)]
            pub(super) unsafe fn visit<B: Block>(
                records: &[u8],
                query: &[u8],
                max_dist: i64,
                f: impl FnMut(u64, usize),
            ) {
                block::visit::<B>(records, query, max_dist, f)
            }
        }
    };
}

scanners!(avx2, "avx2,popcnt");
scanners!(avx512, "avx512f,avx512vpopcntdq,popcnt");

/// Whether AVX-512 has a faster scanner than AVX2 for records of `width` bytes.
#[inline]
pub(crate) fn has_avx512_scanner(width: usize) -> bool {
    matches!(width, 8 | 16 | 32 | 64..)
}

/// Evaluates `$body` with `$run` as the drivers for `$algo` and `$B` as its
/// [`Block`] for records of `$width` bytes.
macro_rules! with_scanner {
    ($algo:expr, $width:expr, ($run:ident, $B:ident) => $body:expr) => {
        if $algo == ALGO_AVX512 {
            use avx512 as $run;
            with_block!($width, $B => $body, {
                8 => Zmm<8>,
                16 => Zmm<16>,
                32 => Zmm<32>,
                64 => Zmm<64>,
                65.. => Long<__m512i>,
            })
        } else {
            use avx2 as $run;
            with_block!($width, $B => $body, {
                1..=7 => Short,
                8 => Words<1, true>,
                9..=15 => Words<2, false>,
                16 => Words<2, true>,
                17..=24 => Words<3, false>,
                25..=31 => Words<4, false>,
                32 => Words<4, true>,
                33..=40 => Words<5, false>,
                41..=48 => Words<6, false>,
                49..=56 => Words<7, false>,
                57..=63 => Words<8, false>,
                64 => Words<8, true>,
                65.. => Long<__m256i>,
            })
        }
    };
}

/// The scanners `algo` has for records of `width` bytes.
///
/// SAFETY: for `ALGO_AVX512`, the CPU supports AVX-512 F and VPOPCNTDQ, and
/// [`has_avx512_scanner`]; for `ALGO_AVX2`, it supports AVX2. Either needs
/// POPCNT.
#[inline]
pub(crate) unsafe fn scanner(algo: u8, width: usize) -> ArrayScanner {
    with_scanner!(algo, width, (run, B) => ArrayScanner {
        first: |records, query, max_dist| unsafe { run::first::<B>(records, query, max_dist) },
        best: |records, query, max_dist| unsafe { run::best::<B>(records, query, max_dist) },
        all: |records, query, max_dist| unsafe { run::all::<B>(records, query, max_dist) },
    })
}

/// Calls `f(distance, index)` for every record within `max_dist`, in order.
///
/// SAFETY: as for [`scanner`].
#[inline]
pub(crate) unsafe fn visit_matches(
    algo: u8,
    records: &[u8],
    query: &[u8],
    max_dist: i64,
    f: impl FnMut(u64, usize),
) {
    with_scanner!(algo, query.len(), (run, B) => run::visit::<B>(records, query, max_dist, f))
}

/// Distance between two records of `WIDTH` bytes, a multiple of 8.
#[inline(always)]
pub(crate) unsafe fn pair_distance<const WIDTH: usize>(a: *const u8, b: *const u8) -> u64 {
    let mut distance = 0;
    for k in 0..WIDTH / 8 {
        distance += popcount8(a.add(8 * k), load8(b.add(8 * k)));
    }
    distance
}

#[target_feature(enable = "avx2", enable = "popcnt")]
pub(crate) unsafe fn pairwise_avx2_fixed<const WIDTH: usize>(a: &[u8], b: &[u8], out: &mut [u8]) {
    let count = a.len() / WIDTH;
    let mut index = 0usize;
    while index + 8 <= count {
        for lane in 0..8 {
            let i = index + lane;
            let d = pair_distance::<WIDTH>(a.as_ptr().add(i * WIDTH), b.as_ptr().add(i * WIDTH));
            out.as_mut_ptr()
                .add(i * 8)
                .cast::<u64>()
                .write_unaligned(d.to_le());
        }
        index += 8;
    }
    while index < count {
        let d =
            pair_distance::<WIDTH>(a.as_ptr().add(index * WIDTH), b.as_ptr().add(index * WIDTH));
        out.as_mut_ptr()
            .add(index * 8)
            .cast::<u64>()
            .write_unaligned(d.to_le());
        index += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block::tests::{check_scanner, distance, pseudo_random, widths};
    use crate::ALGO_AVX2;

    fn has_avx2() -> bool {
        is_x86_feature_detected!("avx2") && is_x86_feature_detected!("popcnt")
    }

    fn has_avx512() -> bool {
        is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512vpopcntdq")
            && is_x86_feature_detected!("popcnt")
    }

    #[test]
    fn avx2_scanners_match_oracle() {
        if has_avx2() {
            for width in widths() {
                check_scanner(width, unsafe { scanner(ALGO_AVX2, width) });
            }
        }
    }

    #[test]
    fn avx512_scanners_match_oracle() {
        if has_avx512() {
            for width in widths().filter(|&width| has_avx512_scanner(width)) {
                check_scanner(width, unsafe { scanner(ALGO_AVX512, width) });
            }
        }
    }

    #[test]
    fn avx2_pairwise_matches_oracle() {
        fn check<const WIDTH: usize>() {
            for count in [0usize, 1, 7, 8, 9, 31] {
                let a = pseudo_random(WIDTH * count, WIDTH as u64);
                let b = pseudo_random(WIDTH * count, count as u64);
                let mut out = vec![0u8; count * 8];
                unsafe { pairwise_avx2_fixed::<WIDTH>(&a, &b, &mut out) };
                for (i, got) in out.chunks_exact(8).enumerate() {
                    let at = i * WIDTH..(i + 1) * WIDTH;
                    assert_eq!(
                        u64::from_le_bytes(got.try_into().unwrap()),
                        distance(&a[at.clone()], &b[at]),
                        "width={WIDTH} count={count} index={i}"
                    );
                }
            }
        }
        if has_avx2() {
            check::<8>();
            check::<16>();
            check::<32>();
            check::<64>();
        }
    }
}
