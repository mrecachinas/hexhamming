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

    /// Visits the `RECORDS` records at `records`.
    unsafe fn visit(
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

/// Calls `f(distance, index)` as described at [`Block`].
///
/// SAFETY: as for [`Block::new`].
#[inline(always)]
unsafe fn scan<B: Block>(
    records: &[u8],
    query: &[u8],
    max_dist: i64,
    mut f: impl FnMut(u64, usize) -> Option<u64>,
) -> Option<u64> {
    let block = B::new(query);
    let width = block.width();
    let count = records.len() / width;
    // Blocks must end early enough not to read past the last record.
    let readable = records.len().saturating_sub(block.overread()) / width;
    let mut limit = limit_for(width, max_dist);
    let mut index = 0;

    // Related records can start alike. Give up on their first bytes once that
    // costs more than it saves.
    let mut try_near = B::HAS_NEAR;
    let (mut groups, mut near) = (0usize, 0usize);

    loop {
        if try_near && limit <= NEAR_LIMIT && index + GROUP <= count {
            let base = records.as_ptr().add(index * width);
            limit = block.visit_near(base, limit, &mut near, |d, lane| f(d, index + lane))?;
            groups += 1;
            try_near = near <= 64 + groups / 2;
            index += GROUP;
            continue;
        }
        // While the limit holds, so that vectors made from it stay in registers.
        let current = limit;
        while limit == current && index + B::RECORDS <= readable {
            let base = records.as_ptr().add(index * width);
            limit = block.visit(base, current, |d, lane| f(d, index + lane))?;
            index += B::RECORDS;
        }
        if limit == current {
            break;
        }
    }
    while index < count {
        let distance = block.distance(records.as_ptr().add(index * width));
        if distance <= limit {
            limit = f(distance, index)?;
        }
        index += 1;
    }
    Some(limit)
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
    scan::<B>(records, query, max_dist, |_, index| {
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
    scan::<B>(records, query, max_dist, |distance, index| {
        // Ties go to the lowest index, so later records must be closer.
        let least = match best {
            Some((least, _)) if least <= distance => least,
            _ => {
                best = Some((distance, index));
                distance
            }
        };
        least.checked_sub(1)
    });
    best
}

/// Calls `f(distance, index)` for every record within `max_dist`, in order.
///
/// SAFETY: as for [`Block::new`].
#[inline(always)]
pub(crate) unsafe fn visit<B: Block>(
    records: &[u8],
    query: &[u8],
    max_dist: i64,
    mut f: impl FnMut(u64, usize),
) {
    let limit = limit_for(query.len(), max_dist);
    scan::<B>(records, query, max_dist, |distance, index| {
        f(distance, index);
        Some(limit)
    });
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
    let mut out = Vec::new();
    visit::<B>(records, query, max_dist, |distance, index| {
        out.push((distance, index))
    });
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
    pub(crate) fn check_scanner(width: usize, scanner: ArrayScanner) {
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

    fn check(records: &[u8], query: &[u8], scanner: ArrayScanner, what: &str) {
        let width = query.len();
        let distances: Vec<u64> = records
            .chunks_exact(width)
            .map(|record| distance(record, query))
            .collect();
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
            assert_eq!(
                (scanner.first)(records, query, max_dist),
                all.first().map(|&(_, i)| i),
                "first {context}"
            );
            assert_eq!(
                (scanner.best)(records, query, max_dist),
                all.iter().copied().min(),
                "best {context}"
            );
            assert_eq!(
                (scanner.all)(records, query, max_dist),
                all,
                "all {context}"
            );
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
            let exact = bytes[..n].to_vec();
            assert_eq!(
                unsafe { load_partial(exact.as_ptr(), n) },
                u64::from_le_bytes(want)
            );
        }
    }
}
