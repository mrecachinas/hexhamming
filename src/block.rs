//! The scan loop shared by the NEON, AVX2 and AVX-512 catalog scanners.
//!
//! A [`Block`] knows how to compare one query with a few adjacent records at
//! once. Everything else about a scan is here: which records are tried in
//! which order, how the limit tightens, and when to stop.

use crate::api::NEAR_LIMIT;

/// Records checked at a time by [`Block::visit_near`].
const GROUP: usize = 16;

/// Compares a query with blocks of adjacent records of its width.
///
/// Both `visit` methods call `f(distance, lane)` for the records whose distance
/// is within `limit`, in order, and return what the last `f` did, or `limit`.
/// `f` returns the limit for the next block, or `None` to stop.
pub(crate) trait Block: Copy {
    /// Records per block.
    const RECORDS: usize;
    /// Whether records are longer than 16 bytes and `visit_near` is implemented.
    const HAS_NEAR: bool = false;

    /// SAFETY: this type handles records of `query.len()` bytes on this CPU,
    /// and `query` outlives the result.
    unsafe fn new(query: &[u8]) -> Self;

    fn width(&self) -> usize;

    /// Bytes that `visit` may read past the end of the block.
    #[inline(always)]
    fn overread(&self) -> usize {
        0
    }

    unsafe fn distance(&self, record: *const u8) -> u64;

    /// Visits the `RECORDS` records at `records`. Unless `TIGHTENS`, all of them may
    /// well be within the limit, and `f` never returns another one.
    unsafe fn visit<const TIGHTENS: bool>(
        &self,
        records: *const u8,
        limit: u64,
        f: impl FnMut(u64, usize) -> Option<u64>,
    ) -> Option<u64>;

    /// Visits the 16 records at `records`, passing over those whose first 16
    /// bytes alone exceed the limit and counting the others in `near`.
    unsafe fn visit_near(
        &self,
        _records: *const u8,
        _limit: u64,
        _near: &mut usize,
        _f: impl FnMut(u64, usize) -> Option<u64>,
    ) -> Option<u64> {
        unreachable!("HAS_NEAR is false")
    }
}

/// Calls `f(distance, index)` as described at [`Block`], for all records. Unless
/// `TIGHTENS`, `f` never returns another limit.
///
/// SAFETY: as for [`Block::new`].
#[inline(always)]
unsafe fn scan<B: Block, const TIGHTENS: bool>(
    records: &[u8],
    query: &[u8],
    max_dist: i64,
    mut f: impl FnMut(u64, usize) -> Option<u64>,
) {
    let block = B::new(query);
    let width = block.width();
    let mut limit = limit_for(width, max_dist);
    // The next record, and its index. Dividing by the width instead of counting
    // takes as long as scanning quite a few records.
    let mut record = records.as_ptr();
    let mut index = 0;
    let end = record.add(records.len());

    // Related records can start alike. Give up on their first bytes once that
    // costs more than it saves.
    let mut try_near = B::HAS_NEAR;
    let (mut groups, mut near) = (0usize, 0usize);

    'limit: loop {
        if try_near && limit <= NEAR_LIMIT && bytes_between(record, end) >= GROUP * width {
            let next = block.visit_near(record, limit, &mut near, |d, lane| f(d, index + lane));
            let Some(next) = next else { return };
            if TIGHTENS {
                limit = next;
            }
            groups += 1;
            try_near = near <= 64 + groups / 2;
            index += GROUP;
            record = record.add(GROUP * width);
            continue;
        }
        // The limit is constant in this loop, so that vectors made from it stay in
        // registers, and only blocks with a record within it have to check for a
        // new one. They must end early enough not to read past the last record.
        while bytes_between(record, end) >= B::RECORDS * width + block.overread() {
            let next = block.visit::<TIGHTENS>(record, limit, |d, lane| f(d, index + lane));
            let Some(next) = next else { return };
            // First, so that the compiler sees that this can't be if none matched.
            if TIGHTENS && next != limit {
                index += B::RECORDS;
                record = record.add(B::RECORDS * width);
                limit = next;
                continue 'limit;
            }
            index += B::RECORDS;
            record = record.add(B::RECORDS * width);
        }
        break;
    }
    while bytes_between(record, end) >= width {
        let distance = block.distance(record);
        if distance <= limit {
            let Some(next) = f(distance, index) else {
                return;
            };
            if TIGHTENS {
                limit = next;
            }
        }
        index += 1;
        record = record.add(width);
    }
}

#[inline(always)]
fn bytes_between(from: *const u8, to: *const u8) -> usize {
    to as usize - from as usize
}

/// `max_dist` in the range of possible distances; negative means unlimited.
#[inline(always)]
fn limit_for(width: usize, max_dist: i64) -> u64 {
    let bits = width as u64 * 8;
    u64::try_from(max_dist).map_or(bits, |max_dist| max_dist.min(bits))
}

/// The lowest index within `max_dist`.
///
/// SAFETY: as for [`Block::new`].
#[inline(always)]
pub(crate) unsafe fn first<B: Block>(records: &[u8], query: &[u8], max_dist: i64) -> Option<usize> {
    let mut first = None;
    scan::<B, false>(records, query, max_dist, |_, index| {
        first = Some(index);
        None
    });
    first
}

/// The smallest distance within `max_dist`, and the lowest index that has it.
///
/// SAFETY: as for [`Block::new`].
#[inline(always)]
pub(crate) unsafe fn best<B: Block>(
    records: &[u8],
    query: &[u8],
    max_dist: i64,
) -> Option<(u64, usize)> {
    let mut best = None;
    let mut limit = limit_for(query.len(), max_dist);
    scan::<B, true>(records, query, max_dist, |distance, index| {
        if distance <= limit {
            best = Some((distance, index));
            // Ties go to the lowest index, so later records must be closer.
            limit = distance.checked_sub(1)?;
        }
        Some(limit)
    });
    best
}

/// Calls `f(k, distance, index)` for every record within `max_dist`, in order.
/// `k` counts these and `index` all records, both from `from`. Returns `f` and the
/// next `k`.
///
/// `f` could count for itself, and refer to what its caller owns. But all of that
/// would be in memory, which `f` might write to, for all the compiler knows. What
/// is passed in and out can stay in registers.
///
/// SAFETY: as for [`Block::new`].
#[inline(always)]
pub(crate) unsafe fn visit<B: Block, F: FnMut(usize, u64, usize)>(
    records: &[u8],
    query: &[u8],
    max_dist: i64,
    from: (usize, usize),
    mut f: F,
) -> (F, usize) {
    let limit = limit_for(query.len(), max_dist);
    let (mut k, base) = from;
    scan::<B, false>(records, query, max_dist, |distance, index| {
        f(k, distance, base + index);
        k += 1;
        Some(limit)
    });
    (f, k)
}

/// Every `(distance, index)` within `max_dist`, in index order.
///
/// SAFETY: as for [`Block::new`].
#[inline(always)]
pub(crate) unsafe fn all<B: Block>(
    records: &[u8],
    query: &[u8],
    max_dist: i64,
) -> Vec<(u64, usize)> {
    let mut out: Vec<(u64, usize)> = Vec::new();
    // Where matches go and for how many there is room, which is quicker to look up
    // in here than in `vec`.
    let vec = &mut out;
    let (mut to, mut room) = (vec.as_mut_ptr(), vec.capacity());
    let put = move |k, distance, index| {
        if k == room {
            crate::batch::grow(vec, k);
            (to, room) = (vec.as_mut_ptr(), vec.capacity());
        }
        to.add(k).write((distance, index));
    };
    let (_, count) = visit::<B, _>(records, query, max_dist, (0, 0), put);
    out.set_len(count);
    out
}

/// Evaluates `$body` with `$B` as the [`Block`] listed for `$key`.
macro_rules! with_block {
    ($key:expr, $B:ident => $body:expr, { $($keys:pat => $block:ty,)+ }) => {
        match $key {
            $($keys => {
                type $B = $block;
                $body
            })+
            _ => unreachable!("no scanner for this width"),
        }
    };
}
pub(crate) use with_block;

/// The `n` bytes at `p`, of which there are 1 to 8, as a little-endian word.
/// Reads nothing else.
#[inline(always)]
pub(crate) unsafe fn load_partial(p: *const u8, n: usize) -> u64 {
    debug_assert!((1..=8).contains(&n));
    if n >= 4 {
        let low = u32::from_le_bytes(p.cast::<[u8; 4]>().read());
        let high = u32::from_le_bytes(p.add(n - 4).cast::<[u8; 4]>().read());
        u64::from(low) | u64::from(high) << (8 * (n - 4))
    } else {
        // The first, middle and last of up to three bytes are all of them.
        let byte = |i: usize| u64::from(*p.add(i)) << (8 * i);
        byte(0) | byte(n / 2) | byte(n - 1)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::api::ArrayScanner;
    use crate::guard_pages::guarded;

    pub(crate) fn pseudo_random(len: usize, seed: u64) -> Vec<u8> {
        let mut state = seed;
        (0..len)
            .map(|_| {
                state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut v = state;
                v = (v ^ (v >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                v = (v ^ (v >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                ((v ^ (v >> 31)) >> 56) as u8
            })
            .collect()
    }

    pub(crate) fn distance(a: &[u8], b: &[u8]) -> u64 {
        a.iter()
            .zip(b)
            .map(|(&x, &y)| (x ^ y).count_ones() as u64)
            .sum()
    }

    /// Compares the scanners for records of `width` bytes with a plain loop.
    pub(crate) fn check_scanner(width: usize, scanner: &ArrayScanner) {
        let query = pseudo_random(width, width as u64);

        // Unrelated records, among them equal, opposite and similar ones.
        // Enough to tell apart every way of splitting them into blocks.
        for count in [0usize, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 33, 100] {
            let mut records = pseudo_random(count * width, (count * width) as u64 + 1);
            for (i, record) in records.chunks_exact_mut(width).enumerate() {
                match (i + count) % 7 {
                    0 => record.copy_from_slice(&query),
                    1 => record.iter_mut().zip(&query).for_each(|(r, q)| *r = !q),
                    2 | 3 => {
                        record.copy_from_slice(&query);
                        record[i % width] ^= 0b1011 >> (i % 3);
                    }
                    _ => {}
                }
            }
            check(&records, &query, scanner, &format!("mixed count={count}"));
        }

        // Every record starts like the query, so that first bytes rule out none.
        let mut records = pseudo_random(200 * width, 2);
        for record in records.chunks_exact_mut(width) {
            let start = width.min(16);
            record[..start].copy_from_slice(&query[..start]);
        }
        check(&records, &query, scanner, "alike at the start");

        // One bit apart, in a different byte each: all bytes count, once.
        let mut records = query.repeat(width);
        for (i, record) in records.chunks_exact_mut(width).enumerate() {
            record[i] ^= 1 << (i % 8);
        }
        check(&records, &query, scanner, "one bit apart");
    }

    fn check(records: &[u8], query: &[u8], scanner: &ArrayScanner, what: &str) {
        let width = query.len();
        let distances: Vec<u64> = records
            .chunks_exact(width)
            .map(|record| distance(record, query))
            .collect();
        let (records, query) = (guarded(records), guarded(query));
        let bits = width as i64 * 8;
        let near = NEAR_LIMIT as i64;
        for max_dist in [
            -1,
            0,
            1,
            3,
            near,
            near + 1,
            bits / 4,
            bits / 2,
            bits - 1,
            bits,
            bits + 1,
            i64::MAX,
        ] {
            let all: Vec<(u64, usize)> = distances
                .iter()
                .enumerate()
                .filter(|&(_, &d)| max_dist < 0 || d <= max_dist as u64)
                .map(|(i, &d)| (d, i))
                .collect();
            let context = format!("width={width} max_dist={max_dist}, {what}");
            for (records, query) in records.iter().zip(&query) {
                // SAFETY: the callers checked that the CPU supports these.
                let (first, best, got) = unsafe {
                    (
                        (scanner.first)(records, query, max_dist),
                        (scanner.best)(records, query, max_dist),
                        (scanner.all)(records, query, max_dist),
                    )
                };
                assert_eq!(first, all.first().map(|&(_, i)| i), "first {context}");
                assert_eq!(best, all.iter().copied().min(), "best {context}");
                assert_eq!(got, all, "all {context}");
            }
        }
    }

    /// Every width up to twice the longest vector, and some long ones.
    pub(crate) fn widths() -> impl Iterator<Item = usize> {
        (1..=130).chain([255, 256, 257, 511, 640, 1000])
    }

    #[test]
    fn load_partial_reads_exactly_n_bytes() {
        let bytes = [1u8, 2, 3, 4, 5, 6, 7, 8];
        for n in 1..=8 {
            let mut want = [0u8; 8];
            want[..n].copy_from_slice(&bytes[..n]);
            for exact in guarded(&bytes[..n]) {
                assert_eq!(
                    unsafe { load_partial(exact.as_ptr(), n) },
                    u64::from_le_bytes(want)
                );
            }
        }
    }
}
