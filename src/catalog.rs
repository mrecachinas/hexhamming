//! Persistent catalogs and optional multi-index hashing (MIH).
//!
//! `Catalog` holds on to a fixed-width byte catalog and serves repeated queries
//! without reacquiring or revalidating its buffer. `Catalog::with_index`
//! additionally builds a Multi-Index Hashing index: records are split into `m`
//! substrings, and a table per substring lists the records in each bucket, one
//! for every value the substring can take. Records close to a query share a
//! substring with it, or nearly do, so few buckets have to be looked at.
//!
//! Substrings have about `log2(N) + 2` bits for `N` records, at most 22, which
//! leaves most buckets empty. A table takes 16 bytes per 64 buckets, 4 per
//! non-empty bucket, and another 4 for each record that shares its bucket.
//! Widths that would require more than the supported number of tables simply
//! keep a linear catalog.

use crate::api::{scan_cost, Scan, BLOCK_PAR_THRESHOLD_BYTES, NEAR_LIMIT};
use crate::par;
use crate::{
    bytes_array_all_many_within_dist, bytes_array_all_within_dist,
    bytes_array_best_many_within_dist, bytes_array_best_within_dist,
    bytes_array_first_many_within_dist, bytes_array_first_within_dist,
    select_bytes_kernel_for_width,
};
use std::hint::black_box;
use std::mem::{size_of, MaybeUninit};
use std::ops::ControlFlow::{self, Break, Continue};
use std::time::Instant;

const MAX_M: usize = 64;
const MAX_SUB_BITS: usize = 22;
const MAX_INDEX_BYTES: usize = 256 << 20;
/// What sorting records into buckets may take while building an index.
const MAX_SCRATCH_BYTES: usize = 64 << 20;
// Allow roughly one random candidate check per three ns of linear scan
// time. The probe cost alone cannot predict highly skewed buckets.
const VERIFY_NS: f64 = 3.0;
/// Largest per-substring probe radius `neighbors_at` supports.
const MAX_PROBE_RADIUS: usize = 4;

// Cost model for deciding whether an index is worth building, in nanoseconds
// per query (Apple M4 Max). Once built, queries are timed instead. A bucket
// probe costs more as the tables outgrow the caches and the TLB. A linear scan
// split across threads runs about 1.4x faster at 512 KiB, 2.5x at 1 MiB and
// 4-6x from 2 MiB (modelled as up to 4x). Slower linear scans elsewhere only
// make an index less likely.
const QUERY_OVERHEAD_NS: f64 = 50.0;
const PROBE_BASE_NS: f64 = 1.5;
const PROBE_CACHE_MISS_NS: f64 = 4.0;
const PROBE_MISS_SATURATION_BYTES: f64 = (128u64 << 20) as f64;
const SCAN_NS_PER_BYTE: f64 = 0.0133;
const PARALLEL_SPEEDUP_BYTES: f64 = (400u64 << 10) as f64;
const MAX_PARALLEL_SPEEDUP: f64 = 4.0;

/// Estimated cost of scanning `n` records of `width` bytes linearly.
fn linear_scan_ns(n: usize, width: usize, max_dist: i64) -> f64 {
    let bytes = n.saturating_mul(scan_cost(width, max_dist));
    let serial = bytes as f64 * SCAN_NS_PER_BYTE;
    if bytes >= BLOCK_PAR_THRESHOLD_BYTES {
        serial / (bytes as f64 / PARALLEL_SPEEDUP_BYTES).clamp(1.0, MAX_PARALLEL_SPEEDUP)
    } else {
        serial
    }
}

/// Number of keys exactly `r` bits away from an `s`-bit key.
fn keys_at(s: u8, r: u64) -> f64 {
    let s = u64::from(s);
    (0..r).fold(1.0, |keys, i| {
        keys * s.saturating_sub(i) as f64 / (i + 1) as f64
    })
}

#[derive(Clone, Copy, Debug)]
struct MihParams {
    m: usize,
    s_bits: [u8; MAX_M],
    s_off: [u16; MAX_M],
}

impl MihParams {
    fn plan(bits: usize, n: usize) -> Option<Self> {
        if bits == 0 || bits > (u16::MAX as usize) || bits > MAX_M * MAX_SUB_BITS {
            return None;
        }
        let log2n = ((n as f64).max(2.0)).log2().ceil() as usize;
        let target = (log2n + 2).clamp(4, MAX_SUB_BITS);
        let m = bits.div_ceil(target);
        Self::with_m(bits, m)
    }

    fn with_m(bits: usize, m: usize) -> Option<Self> {
        if m == 0 || m > MAX_M || bits.div_ceil(m) > MAX_SUB_BITS {
            return None;
        }
        let mut s_bits = [0u8; MAX_M];
        let mut s_off = [0u16; MAX_M];
        let base = bits / m;
        let extra = bits % m;
        let mut off = 0u16;
        for j in 0..m {
            let w = base + usize::from(j < extra);
            s_bits[j] = w as u8;
            s_off[j] = off;
            off += w as u16;
        }
        Some(Self { m, s_bits, s_off })
    }

    /// The most that the tables can take for `n` records, if that is allowed.
    fn max_bytes(&self, n: usize) -> Option<usize> {
        self.s_bits[..self.m]
            .iter()
            .try_fold(0usize, |total, &s| {
                total.checked_add(BucketTable::max_bytes(n, s)?)
            })
            .filter(|&bytes| bytes <= MAX_INDEX_BYTES)
    }

    /// In how many tables, from the first, to probe the buckets `r` bits away
    /// from the query's own, so that no record within `bits` is missed.
    ///
    /// Say `bits` is `t * m + a`. A record would be missed if it differed by
    /// more than `t` bits in each of the first `a + 1` substrings and by `t` or
    /// more in all others, but that adds up to more than `bits`.
    fn tables_at(&self, r: u64, bits: u64) -> usize {
        let m = self.m as u64;
        (bits + 1).saturating_sub(r * m).min(m) as usize
    }

    /// Buckets to probe so that no record within `bits` is missed.
    fn probes(&self, bits: u64) -> f64 {
        (0..=bits / self.m as u64)
            .flat_map(|r| {
                let tables = &self.s_bits[..self.tables_at(r, bits)];
                tables.iter().map(move |&s| keys_at(s, r))
            })
            .sum()
    }
}

/// Some consecutive bits of a record, at most [`MAX_SUB_BITS`], as a number.
#[derive(Clone, Copy)]
struct Substring {
    /// The four bytes from here on contain them.
    at: usize,
    shift: u32,
    mask: u32,
}

impl Substring {
    fn new(width: usize, bit_off: u16, bits: u8) -> Self {
        let at = usize::from(bit_off / 8).min(width.saturating_sub(4));
        Self {
            at,
            shift: 32 - (u32::from(bit_off) - 8 * at as u32) - u32::from(bits),
            mask: (1 << bits) - 1,
        }
    }

    #[inline(always)]
    fn of(&self, record: &[u8]) -> u32 {
        let bytes = match record.get(self.at..self.at + 4) {
            Some(bytes) => bytes.try_into().unwrap(),
            None => {
                let mut padded = [0; 4];
                padded[..record.len()].copy_from_slice(record);
                padded
            }
        };
        u32::from_be_bytes(bytes) >> self.shift & self.mask
    }
}

/// 64 consecutive buckets: which are non-empty, and how many non-empty ones
/// come before them.
#[derive(Clone, Copy, Default)]
struct Group {
    occupied: u64,
    rank: u32,
}

/// Marks an entry for several records instead of being the id of one. The bits
/// below are their number, or 0 if that does not fit, and where in `lists` they
/// are.
const MANY: u32 = 1 << 31;
/// Bits for a position in `lists`, which [`MAX_INDEX_BYTES`] limits.
const LIST_BITS: u32 = 26;
const MAX_COUNT: u32 = (1 << (31 - LIST_BITS)) - 1;
const _: () = assert!(MAX_INDEX_BYTES / size_of::<u32>() <= 1 << LIST_BITS);

/// The buckets of one substring table. Most probes hit empty buckets, which the
/// bitmap answers without touching anything else.
struct BucketTable {
    groups: Vec<Group>,
    /// One per non-empty bucket, in key order: its record id, or see [`MANY`].
    entries: Vec<u32>,
    /// Ascending ids for each bucket with several records, after their number
    /// if that is more than [`MAX_COUNT`].
    lists: Vec<u32>,
    substring: Substring,
}

/// The buckets of a table that are filled together.
struct Partition {
    /// How many records each has.
    counts: Vec<u32>,
    /// The last of them, then where in `lists` the next one goes. Where there is
    /// only one, that is the first element, which is otherwise unused.
    slots: Vec<u32>,
    occupied: Vec<u64>,
}

impl BucketTable {
    /// Bits of a key to tell apart the buckets that are filled together.
    const PARTITION_BITS: usize = 13;

    /// The most a table of `n` records can take. Entries are fewest per record
    /// where one stands for two, and there are no more than buckets.
    fn max_bytes(n: usize, s_bits: u8) -> Option<usize> {
        let buckets = 1usize << s_bits;
        let counts = n / MAX_COUNT as usize;
        let numbers = n
            .checked_add((n / 2).min(buckets))?
            .checked_add(counts + 1)?;
        numbers
            .checked_mul(size_of::<u32>())?
            .checked_add(buckets.div_ceil(64) * size_of::<Group>())
    }

    /// Copies the keys of at most `max_scratch` records at once to sort them.
    fn build(records: &[u8], width: usize, s_bits: u8, bit_off: u16, max_scratch: usize) -> Self {
        let n = records.len() / width;
        let s = usize::from(s_bits);
        let substring = Substring::new(width, bit_off, s_bits);
        // Sort by the high key bits first, so that the rest can work on buckets
        // that fit in the caches. Whether a bucket is empty or shared is
        // unpredictable, so none of the loops branch on that.
        let low = s.min(Self::PARTITION_BITS);
        let low_mask = (1u32 << low) - 1;
        let partitions = 1usize << (s - low);
        let mut starts = vec![0usize; partitions + 1];
        if partitions == 1 {
            starts[1] = n;
        } else {
            for record in records.chunks_exact(width) {
                starts[(substring.of(record) >> low) as usize + 1] += 1;
            }
            for i in 1..starts.len() {
                starts[i] += starts[i - 1];
            }
        }
        let mut cursors = starts.clone();

        // What random records would need, to not reserve much more than that.
        let load = n as f64 / (1u64 << s) as f64;
        let filled = 1.0 - (-load).exp();
        let entries = n.min((1.05 * filled * (1u64 << s) as f64) as usize + 64);
        let shared = (1.05 * filled * n as f64) as usize + 64;
        let mut table = Self {
            groups: Vec::with_capacity((1usize << s).div_ceil(64)),
            entries: Vec::with_capacity(entries),
            lists: Vec::with_capacity(shared),
            substring,
        };
        table.lists.push(0);
        let mut buckets = Partition {
            counts: vec![0; 1 << low],
            slots: vec![0; 1 << low],
            occupied: vec![0; (1usize << low).div_ceil(64)],
        };

        let pair = |key: u32, id: usize| u64::from(key & low_mask) << 32 | id as u64;
        let mut pairs: Vec<u64> = Vec::with_capacity(n.min(max_scratch) + 1);
        let mut from = 0;
        while from < partitions {
            // As many partitions as there is room for.
            let base = starts[from];
            let to = starts.partition_point(|&start| start <= base + max_scratch) - 1;
            if to == from {
                // Not even this one fits, as too many records are alike. Pick
                // them out of all records instead, twice.
                let all = records.chunks_exact(width).enumerate();
                table.fill(
                    &mut buckets,
                    all.filter_map(|(id, record)| {
                        let key = substring.of(record);
                        ((key >> low) as usize == from).then(|| pair(key, id))
                    }),
                );
                from += 1;
                continue;
            }
            let len = starts[to] - base;
            // Records of other partitions go to the extra one at the end.
            pairs.resize(len + 1, 0);
            for (id, record) in records.chunks_exact(width).enumerate() {
                let key = substring.of(record);
                let partition = (key >> low) as usize;
                let cursor = &mut cursors[partition];
                let inside = (from..to).contains(&partition);
                let at = if inside { *cursor - base } else { len };
                pairs[at] = pair(key, id);
                *cursor += usize::from(inside);
            }
            for partition in from..to {
                let part = &pairs[starts[partition] - base..starts[partition + 1] - base];
                table.fill(&mut buckets, part.iter().copied());
            }
            from = to;
        }
        table.entries.shrink_to_fit();
        table.lists.shrink_to_fit();
        table
    }

    /// Adds the next partition, given the low key bits and the id of each of its
    /// records. `buckets` is empty before and after.
    #[inline(always)]
    fn fill(&mut self, buckets: &mut Partition, pairs: impl Iterator<Item = u64> + Clone) {
        let (entries, lists) = (&mut self.entries, &mut self.lists);
        let (counts, slots) = (&mut buckets.counts[..], &mut buckets.slots[..]);
        let occupied = &mut buckets.occupied[..];
        for pair in pairs.clone() {
            let k = (pair >> 32) as usize;
            counts[k] += 1;
            slots[k] = pair as u32;
            occupied[k / 64] |= 1 << (k % 64);
        }
        let mut end = lists.len() as u32;
        for (w, word) in occupied.iter_mut().enumerate() {
            self.groups.push(Group {
                occupied: *word,
                rank: entries.len() as u32,
            });
            while *word != 0 {
                let k = w * 64 + word.trailing_zeros() as usize;
                *word &= *word - 1;
                let count = std::mem::take(&mut counts[k]);
                if count > MAX_COUNT {
                    entries.push(MANY | end);
                    lists.resize(end as usize, 0);
                    lists.push(count);
                    end += 1;
                    slots[k] = end;
                    end += count;
                    continue;
                }
                let many = MANY | count << LIST_BITS | end;
                entries.push(if count == 1 { slots[k] } else { many });
                slots[k] = if count == 1 { 0 } else { end };
                end += if count == 1 { 0 } else { count };
            }
        }
        lists.resize(end as usize, 0);
        let lists = &mut lists[..];
        for pair in pairs {
            let slot = &mut slots[(pair >> 32) as usize];
            lists[*slot as usize] = pair as u32;
            *slot += 1;
        }
    }

    fn bytes(&self) -> usize {
        self.groups.len() * size_of::<Group>()
            + (self.entries.len() + self.lists.len()) * size_of::<u32>()
    }

    #[inline(always)]
    fn is_occupied(&self, key: u32) -> bool {
        self.groups[(key / 64) as usize].occupied >> (key % 64) & 1 != 0
    }

    /// The entry of a non-empty bucket.
    #[inline(always)]
    fn entry(&self, key: u32) -> u32 {
        let group = self.groups[(key / 64) as usize];
        let before = group.occupied & ((1u64 << (key % 64)) - 1);
        self.entries[(group.rank + before.count_ones()) as usize]
    }

    /// The record ids behind an entry.
    #[inline(always)]
    fn ids<'a>(&'a self, entry: &'a u32) -> &'a [u32] {
        if entry & MANY == 0 {
            return std::slice::from_ref(entry);
        }
        let mut at = (entry & ((1 << LIST_BITS) - 1)) as usize;
        let mut count = entry >> LIST_BITS & MAX_COUNT;
        if count == 0 {
            count = self.lists[at];
            at += 1;
        }
        &self.lists[at..at + count as usize]
    }
}

struct MihIndex {
    params: MihParams,
    tables: Vec<BucketTable>,
    candidate_budget: usize,
    bytes: usize,
    planner: Planner,
}

enum Stop {
    Settled,
    Scan,
}

impl MihIndex {
    fn build(records: &[u8], width: usize) -> Option<Self> {
        let n = records.len() / width;
        if n == 0 || n > MANY as usize {
            return None;
        }
        let params = MihParams::plan(width.checked_mul(8)?, n)?;
        let max_bytes = params.max_bytes(n)?;
        let miss_share = (max_bytes as f64 / PROBE_MISS_SATURATION_BYTES).min(1.0);
        let probe_ns = PROBE_BASE_NS + PROBE_CACHE_MISS_NS * miss_share;
        let scan_ns = linear_scan_ns(n, width, 0);
        if QUERY_OVERHEAD_NS + params.m as f64 * probe_ns >= scan_ns {
            return None;
        }
        let at_once = params.m.min(par::threads());
        let max_scratch = MAX_SCRATCH_BYTES / size_of::<u64>() / at_once;
        let tables = par::map_chunks(params.m, |j| {
            let (s_bits, s_off) = (params.s_bits[j], params.s_off[j]);
            BucketTable::build(records, width, s_bits, s_off, max_scratch)
        });
        Some(Self {
            params,
            candidate_budget: (scan_ns / VERIFY_NS) as usize,
            bytes: tables.iter().map(BucketTable::bytes).sum(),
            tables,
            planner: Planner::default(),
        })
    }

    /// Calls `f` with every record that may be within `bits` of the query, in
    /// no particular order and possibly repeated. Now and then it asks
    /// `settled` whether the search can end, given that every record within a
    /// number of bits has been seen.
    #[inline]
    fn for_each_candidate<S>(
        &self,
        query: &[u8],
        bits: u64,
        state: &mut S,
        mut f: impl FnMut(&mut S, u32) -> ControlFlow<Stop>,
        settled: impl Fn(&S, u64) -> bool,
    ) -> ControlFlow<Stop> {
        let mut remaining = self.candidate_budget;
        let mut visit = |state: &mut S, ids: &[u32]| {
            // Correlated substrings can make one bucket as big as the catalog.
            if ids.len() > remaining {
                return Break(Stop::Scan);
            }
            remaining -= ids.len();
            ids.iter().try_for_each(|&id| f(state, id))
        };

        // Radius 0 takes one probe per table.
        let tables = &self.tables[..self.params.tables_at(0, bits)];
        if tables.len() <= 4 {
            for (j, table) in tables.iter().enumerate() {
                let key = table.substring.of(query);
                if table.is_occupied(key) {
                    visit(state, table.ids(&table.entry(key)))?;
                }
                if settled(state, j as u64) {
                    return Break(Stop::Settled);
                }
            }
        } else {
            let mut found = Found::new();
            for (j, table) in tables.iter().enumerate() {
                found.push_if_occupied(j, table, table.substring.of(query));
            }
            found.visit(&self.tables, state, &mut visit)?;
            if settled(state, tables.len() as u64 - 1) {
                return Break(Stop::Settled);
            }
        }

        let m = self.params.m as u64;
        for r in 1..=bits / m {
            let tables = &self.tables[..self.params.tables_at(r, bits)];
            for (j, table) in tables.iter().enumerate() {
                let key = table.substring.of(query);
                let mut found = Found::new();
                neighbors_at(key, self.params.s_bits[j].into(), r as u32, &mut |key| {
                    found.push_if_occupied(j, table, key);
                    if found.len == PROBE_BATCH {
                        found.visit(&self.tables, state, &mut visit)?;
                    }
                    Continue(())
                })?;
                found.visit(&self.tables, state, &mut visit)?;
                if settled(state, r * m + j as u64) {
                    return Break(Stop::Settled);
                }
            }
        }
        Continue(())
    }
}

/// Buckets to look at together, as table and key.
///
/// Whether a bucket is empty is unpredictable, and a branch on it would wait
/// for the bucket's cache line before the next probe could start. Collecting
/// the non-empty ones without branching lets those misses overlap, and so does
/// loading their entries before visiting the records. For very few probes, that
/// costs more than it saves.
struct Found {
    /// The first `len` are initialized.
    buckets: [MaybeUninit<(u32, u32)>; PROBE_BATCH],
    len: usize,
}

const PROBE_BATCH: usize = 64;
const _: () = assert!(MAX_M <= PROBE_BATCH);

impl Found {
    #[inline(always)]
    fn new() -> Self {
        Self {
            buckets: [const { MaybeUninit::uninit() }; PROBE_BATCH],
            len: 0,
        }
    }

    #[inline(always)]
    fn push_if_occupied(&mut self, j: usize, table: &BucketTable, key: u32) {
        self.buckets[self.len].write((j as u32, key));
        self.len += usize::from(table.is_occupied(key));
    }

    /// Calls `visit` with the records in each bucket, and empties `self`.
    #[inline(always)]
    fn visit<S>(
        &mut self,
        tables: &[BucketTable],
        state: &mut S,
        visit: &mut impl FnMut(&mut S, &[u32]) -> ControlFlow<Stop>,
    ) -> ControlFlow<Stop> {
        let len = std::mem::take(&mut self.len);
        let mut entries = [const { MaybeUninit::<(u32, u32)>::uninit() }; PROBE_BATCH];
        for (entry, bucket) in entries[..len].iter_mut().zip(&self.buckets[..len]) {
            // SAFETY: the first `len` are initialized.
            let (j, key) = unsafe { bucket.assume_init() };
            entry.write((j, tables[j as usize].entry(key)));
        }
        for entry in &entries[..len] {
            // SAFETY: the loop above initialized as many.
            let (j, entry) = unsafe { entry.assume_init() };
            visit(state, tables[j as usize].ids(&entry))?;
        }
        Continue(())
    }
}

/// Calls `f` with every key exactly `r` bits away from `key`.
#[inline(always)]
fn neighbors_at<F: FnMut(u32) -> ControlFlow<Stop>>(
    key: u32,
    width: u32,
    r: u32,
    f: &mut F,
) -> ControlFlow<Stop> {
    match r {
        0 => f(key)?,
        1 => {
            for i in 0..width {
                f(key ^ (1 << i))?;
            }
        }
        2 => {
            for i in 1..width {
                for j in 0..i {
                    f(key ^ (1 << i) ^ (1 << j))?;
                }
            }
        }
        3 => {
            for i in 2..width {
                for j in 1..i {
                    for k in 0..j {
                        f(key ^ (1 << i) ^ (1 << j) ^ (1 << k))?;
                    }
                }
            }
        }
        4 => {
            for i in 3..width {
                for j in 2..i {
                    for k in 1..j {
                        for l in 0..k {
                            f(key ^ (1 << i) ^ (1 << j) ^ (1 << k) ^ (1 << l))?;
                        }
                    }
                }
            }
        }
        _ => unreachable!("probe radius is at most MAX_PROBE_RADIUS"),
    }
    Continue(())
}

/// Query costs in nanoseconds, timed on the catalog and machine at hand, to
/// choose between the index and a linear scan.
#[derive(Default)]
struct Planner {
    /// For every limit the index can serve.
    index_ns: Vec<f64>,
    /// For a scan that uses every core, or in a batch that keeps them busy with
    /// one query each; `near` if the limit is tight, else `far`.
    near_scan: ScanNs,
    far_scan: ScanNs,
}

#[derive(Clone, Copy, Default)]
struct ScanNs {
    alone: f64,
    in_batch: f64,
}

/// Largest share of a linear scan to spend on finding a close match first.
const TRY_SHARE: f64 = 1.0 / 16.0;

impl ScanNs {
    fn min(self, other: Self) -> Self {
        Self {
            alone: self.alone.min(other.alone),
            in_batch: self.in_batch.min(other.in_batch),
        }
    }
}

impl Planner {
    /// The least of each cost.
    fn min(self, other: Self) -> Self {
        let index_ns = self.index_ns.iter().zip(&other.index_ns);
        Self {
            index_ns: index_ns.map(|(a, b)| a.min(*b)).collect(),
            near_scan: self.near_scan.min(other.near_scan),
            far_scan: self.far_scan.min(other.far_scan),
        }
    }

    fn scan_ns(&self, max_dist: i64, batch: bool) -> f64 {
        let scan = if (0..=NEAR_LIMIT as i64).contains(&max_dist) {
            self.near_scan
        } else {
            self.far_scan
        };
        if batch {
            scan.in_batch
        } else {
            scan.alone
        }
    }

    /// Cost of a query within `max_dist` with the index, if that is faster.
    fn faster_with_index(&self, max_dist: i64, batch: bool) -> Option<f64> {
        let ns = *self.index_ns.get(usize::try_from(max_dist).ok()?)?;
        (ns < self.scan_ns(max_dist, batch)).then_some(ns)
    }

    /// How many bits around the query to search with the index for the best
    /// match within `max_dist`. If that is less than `max_dist` and finds none
    /// it can be sure of, a linear scan has to follow.
    fn bits_for_best(&self, max_dist: i64, batch: bool) -> Option<u64> {
        if self.faster_with_index(max_dist, batch).is_some() {
            return Some(max_dist as u64);
        }
        let budget = TRY_SHARE * self.scan_ns(max_dist, batch);
        let bits = self.index_ns.partition_point(|&ns| ns <= budget);
        Some((bits as u64).checked_sub(1)?.min(max_dist as u64))
    }
}

/// Nanoseconds per call of `f`, over `calls` of them.
fn time_ns(calls: usize, mut f: impl FnMut()) -> f64 {
    let start = Instant::now();
    (0..calls).for_each(|_| f());
    start.elapsed().as_nanos() as f64 / calls as f64
}

/// The bytes of a catalog.
enum Records {
    Owned(Vec<u8>),
    /// Someone else's, which stay valid and unchanged as long as `_owner` lives.
    #[cfg(feature = "python")]
    Shared {
        bytes: &'static [u8],
        _owner: Box<dyn std::any::Any + Send + Sync>,
    },
}

impl std::ops::Deref for Records {
    type Target = [u8];

    #[inline(always)]
    fn deref(&self) -> &[u8] {
        match self {
            Records::Owned(bytes) => bytes,
            #[cfg(feature = "python")]
            Records::Shared { bytes, .. } => bytes,
        }
    }
}

/// Fixed-width byte catalog with an optional MIH index.
pub struct Catalog {
    records: Records,
    width: usize,
    index: Option<MihIndex>,
}

impl Catalog {
    /// Copy `records` into a reusable fixed-width catalog without an index.
    pub fn new(records: &[u8], width: usize) -> Result<Catalog, &'static str> {
        validate_records(records, width)?;
        Ok(Self::build(Records::Owned(records.to_vec()), width, false))
    }

    /// Copy `records` and build an MIH index when the planner can bound memory.
    pub fn with_index(records: &[u8], width: usize) -> Result<Catalog, &'static str> {
        validate_records(records, width)?;
        Ok(Self::build(Records::Owned(records.to_vec()), width, true))
    }

    fn build(records: Records, width: usize, indexed: bool) -> Self {
        let index = if indexed {
            MihIndex::build(&records, width)
        } else {
            None
        };
        let mut catalog = Self {
            records,
            width,
            index,
        };
        if let Some(planner) = catalog.time_queries() {
            catalog.index.as_mut().unwrap().planner = planner;
        }
        catalog
    }

    #[cfg(feature = "python")]
    pub(crate) fn try_from_owned(
        records: Vec<u8>,
        width: usize,
        indexed: bool,
    ) -> Result<Self, &'static str> {
        validate_records(&records, width)?;
        Ok(Self::build(Records::Owned(records), width, indexed))
    }

    /// A catalog that reads `records` where they are instead of a copy.
    ///
    /// SAFETY: they stay valid and unchanged as long as `owner` lives.
    #[cfg(feature = "python")]
    pub(crate) unsafe fn try_from_shared(
        records: &[u8],
        owner: Box<dyn std::any::Any + Send + Sync>,
        width: usize,
        indexed: bool,
    ) -> Result<Self, &'static str> {
        validate_records(records, width)?;
        let shared = Records::Shared {
            bytes: std::slice::from_raw_parts(records.as_ptr(), records.len()),
            _owner: owner,
        };
        Ok(Self::build(shared, width, indexed))
    }

    /// Time linear scans and indexed queries, for the planner to compare.
    fn time_queries(&self) -> Option<Planner> {
        /// Read by timed scans in a batch: more than fits a core's caches.
        const BATCH_SAMPLE_BYTES: usize = 4 << 20;
        /// Read before looking at the clock, whose ticks can be 40 ns apart.
        const MIN_TIMED_BYTES: usize = 64 << 10;

        let index = self.index.as_ref()?;
        let params = &index.params;

        // Unlike any record, so that scans find nothing worth mentioning.
        let query: Vec<u8> = (1..=self.width as u32)
            .map(|i| (i.wrapping_mul(0x9E37_79B9) >> 24) as u8)
            .collect();
        let sample = self.len().min(BATCH_SAMPLE_BYTES / self.width).max(1);
        let sample = &self.records[..sample * self.width];
        let calls = MIN_TIMED_BYTES.div_ceil(sample.len());
        let scan_ns = |max_dist: i64| {
            let scan = Scan::new(&query, max_dist);
            let sample_ns = time_ns(calls, || {
                black_box(scan.all(sample));
            });
            let alone = time_ns(calls, || {
                black_box(scan.all_parallel(&self.records));
            });
            let in_batch = sample_ns / sample.len() as f64 * self.records.len() as f64;
            ScanNs { alone, in_batch }
        };

        // Queries close to records meet buckets as crowded as real ones do. One
        // bit in each substring is different, or every table would find the
        // record itself. Each is used about once, or its buckets would be in the
        // caches.
        let mut queries = Vec::new();
        for i in 0..512 {
            let start = queries.len();
            queries.extend_from_slice(self.record((i * self.len() / 512) as u32));
            for (&s_off, &s_bits) in params.s_off.iter().zip(&params.s_bits[..params.m]) {
                let bit = usize::from(s_off) + i % usize::from(s_bits);
                queries[start + bit / 8] ^= 0x80 >> (bit % 8);
            }
        }
        let mut queries = queries.chunks_exact(self.width).cycle();
        let kernel = select_bytes_kernel_for_width(self.width);
        let mut query = |bits: usize| {
            let query = queries.next().expect("endless");
            let check = |sum: &mut u64, id| {
                *sum ^= kernel(self.record(id), query, bits as i64);
                Continue(())
            };
            let mut sum = 0;
            let outcome =
                index.for_each_candidate(query, bits as u64, &mut sum, check, |_, _| false);
            if matches!(outcome, Break(Stop::Scan)) {
                sum += Scan::new(query, 0).all_parallel(&self.records).len() as u64;
            }
            black_box(sum);
        };
        // Much less than building takes, but in the course of the rounds enough to
        // bring what fits into the caches, as a stream of queries does.
        let run_ns = (self.records.len() as f64 / 64.0).clamp(5_000.0, 500_000.0);
        let mut query_ns = |bits: usize| {
            // The first queries find neither the caches nor the branch
            // predictors prepared.
            let calls = (run_ns / time_ns(8, || query(bits))).clamp(8.0, 1000.0);
            time_ns(calls as usize, || query(bits))
        };

        // Whatever else keeps the machine busy may slow down some of the rounds,
        // but hopefully not all.
        let mut best = Planner::default();
        for round in 0..3 {
            let near_scan = scan_ns(0);
            // The limit makes no difference for shorter records.
            let far_scan = if self.width > 16 {
                scan_ns(NEAR_LIMIT as i64 + 1)
            } else {
                near_scan
            };
            let exact_ns = query_ns(0);
            // For every further probe, and the records it finds. The more
            // probes, the better the estimate, but there is no need to know how
            // much slower than a scan an index can get.
            let mut probe_ns = 1.0;
            for t in 1..=3 {
                let bits = t * params.m - 1;
                let probes = params.probes(bits as u64) - 1.0;
                if probes > 0.0 && exact_ns + probes * probe_ns < far_scan.in_batch {
                    probe_ns = (query_ns(bits) - exact_ns).max(0.0) / probes;
                }
            }
            let index_ns = (0..(MAX_PROBE_RADIUS + 1) * params.m)
                .map(|bits| exact_ns + (params.probes(bits as u64) - 1.0) * probe_ns)
                .collect();
            let planner = Planner {
                index_ns,
                near_scan,
                far_scan,
            };
            best = if round == 0 {
                planner
            } else {
                best.min(planner)
            };
        }
        Some(best)
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.records.len() / self.width
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    #[inline]
    pub fn width(&self) -> usize {
        self.width
    }

    #[inline]
    pub fn has_index(&self) -> bool {
        self.index.is_some()
    }

    #[inline]
    pub fn records(&self) -> &[u8] {
        &self.records
    }

    /// Bytes used by the index, excluding the records.
    #[inline]
    pub fn index_memory_overhead_bytes(&self) -> usize {
        self.index.as_ref().map(|index| index.bytes).unwrap_or(0)
    }

    pub fn first_within(&self, query: &[u8], max_dist: i64) -> Result<Option<usize>, &'static str> {
        self.validate_query(query)?;
        if let Some((index, _)) = self.faster_index(max_dist, false) {
            return Ok(self.indexed_first(index, query, max_dist));
        }
        bytes_array_first_within_dist(&self.records, query, max_dist)
    }

    pub fn best_within(
        &self,
        query: &[u8],
        max_dist: i64,
    ) -> Result<Option<(u64, usize)>, &'static str> {
        self.validate_query(query)?;
        let Some((index, bits)) = self.index_for_best(max_dist, false) else {
            return bytes_array_best_within_dist(&self.records, query, max_dist);
        };
        Ok(match self.indexed_best(index, query, max_dist, bits) {
            Continue(best) => best,
            Break(limit) => Scan::new(query, limit).best_parallel(&self.records),
        })
    }

    pub fn all_within(
        &self,
        query: &[u8],
        max_dist: i64,
    ) -> Result<Vec<(u64, usize)>, &'static str> {
        self.validate_query(query)?;
        if let Some((index, _)) = self.faster_index(max_dist, false) {
            return Ok(self.indexed_all(index, query, max_dist));
        }
        bytes_array_all_within_dist(&self.records, query, max_dist)
    }

    pub fn first_many_within(
        &self,
        queries: &[u8],
        max_dist: i64,
    ) -> Result<Vec<Option<usize>>, &'static str> {
        self.validate_queries(queries)?;
        let Some((index, ns)) = self.faster_index(max_dist, self.fills_cores(queries)) else {
            return bytes_array_first_many_within_dist(
                &self.records,
                queries,
                self.width,
                max_dist,
            );
        };
        Ok(self.map_indexed_queries(queries, ns, |query| {
            self.indexed_first(index, query, max_dist)
        }))
    }

    pub fn best_many_within(
        &self,
        queries: &[u8],
        max_dist: i64,
    ) -> Result<Vec<Option<(u64, usize)>>, &'static str> {
        self.validate_queries(queries)?;
        let Some((index, bits)) = self.index_for_best(max_dist, self.fills_cores(queries)) else {
            return bytes_array_best_many_within_dist(&self.records, queries, self.width, max_dist);
        };
        let ns = index.planner.index_ns[bits as usize];
        let found = self.map_indexed_queries(queries, ns, |query| {
            self.indexed_best(index, query, max_dist, bits)
        });
        // Scan for the rest in one batch.
        let unsettled: Vec<u8> = found
            .iter()
            .zip(queries.chunks_exact(self.width))
            .filter(|(found, _)| found.is_break())
            .flat_map(|(_, query)| query)
            .copied()
            .collect();
        let mut scanned =
            bytes_array_best_many_within_dist(&self.records, &unsettled, self.width, max_dist)?
                .into_iter();
        Ok(found
            .into_iter()
            .map(|found| match found {
                Continue(best) => best,
                Break(_) => scanned.next().expect("one result per query"),
            })
            .collect())
    }

    pub fn all_many_within(
        &self,
        queries: &[u8],
        max_dist: i64,
    ) -> Result<Vec<Vec<(u64, usize)>>, &'static str> {
        self.validate_queries(queries)?;
        let Some((index, ns)) = self.faster_index(max_dist, self.fills_cores(queries)) else {
            return bytes_array_all_many_within_dist(&self.records, queries, self.width, max_dist);
        };
        Ok(self.map_indexed_queries(queries, ns, |query| {
            self.indexed_all(index, query, max_dist)
        }))
    }

    /// Run `f` for every query in order, spreading queries across threads when
    /// their estimated total cost matches a linear scan worth splitting.
    fn map_indexed_queries<R, F>(&self, queries: &[u8], query_ns: f64, f: F) -> Vec<R>
    where
        R: Send,
        F: Fn(&[u8]) -> R + Sync,
    {
        let count = queries.len() / self.width;
        let query = |q: usize| &queries[q * self.width..(q + 1) * self.width];
        let bytes_equivalent = (query_ns / SCAN_NS_PER_BYTE) as usize;
        let threshold = BLOCK_PAR_THRESHOLD_BYTES;
        let Some(plan) = par::plan_items(count, bytes_equivalent, threshold) else {
            return (0..count).map(|q| f(query(q))).collect();
        };
        par::map_chunks(plan.chunks, |chunk| {
            let (start, end) = plan.range(chunk, count);
            (start..end).map(|q| f(query(q))).collect::<Vec<_>>()
        })
        .into_iter()
        .flatten()
        .collect()
    }

    /// Estimated nanoseconds for one query at `max_dist`, before inspecting
    /// the query's buckets for skew.
    pub fn estimated_query_ns(&self, max_dist: i64) -> f64 {
        match &self.index {
            Some(MihIndex { planner, .. }) => planner
                .faster_with_index(max_dist, false)
                .unwrap_or_else(|| planner.scan_ns(max_dist, false)),
            None => linear_scan_ns(self.len(), self.width, max_dist),
        }
    }

    #[inline]
    fn validate_query(&self, query: &[u8]) -> Result<(), &'static str> {
        if query.len() != self.width {
            return Err("query size must equal catalog width");
        }
        Ok(())
    }

    #[inline]
    fn validate_queries(&self, queries: &[u8]) -> Result<(), &'static str> {
        if queries.len() % self.width != 0 {
            return Err("queries size must be multiplier of catalog width");
        }
        Ok(())
    }

    /// Whether linear scans for a batch would run side by side.
    fn fills_cores(&self, queries: &[u8]) -> bool {
        queries.len() / self.width >= par::threads()
    }

    /// The index and what a query costs with it, if that beats a linear scan.
    #[inline]
    fn faster_index(&self, max_dist: i64, batch: bool) -> Option<(&MihIndex, f64)> {
        let index = self.index.as_ref()?;
        Some((index, index.planner.faster_with_index(max_dist, batch)?))
    }

    /// The index and how many bits to search with it, if that is worthwhile.
    #[inline]
    fn index_for_best(&self, max_dist: i64, batch: bool) -> Option<(&MihIndex, u64)> {
        let index = self.index.as_ref()?;
        Some((index, index.planner.bits_for_best(max_dist, batch)?))
    }

    #[inline]
    fn record(&self, record_id: u32) -> &[u8] {
        let start = record_id as usize * self.width;
        &self.records[start..start + self.width]
    }

    // Candidates arrive unordered and possibly repeated, so ties are broken
    // by record index explicitly instead of sorting the candidate list.

    #[inline]
    fn indexed_first(&self, index: &MihIndex, query: &[u8], max_dist: i64) -> Option<usize> {
        let kernel = select_bytes_kernel_for_width(self.width);
        let mut first: Option<u32> = None;
        let outcome = index.for_each_candidate(
            query,
            max_dist as u64,
            &mut first,
            |first, id| {
                if first.is_none_or(|found| id < found)
                    && kernel(self.record(id), query, max_dist) != u64::MAX
                {
                    *first = Some(id);
                }
                Continue(())
            },
            |first, _| *first == Some(0),
        );
        if matches!(outcome, Break(Stop::Scan)) {
            return Scan::new(query, max_dist).first_parallel(&self.records);
        }
        first.map(|id| id as usize)
    }

    /// The best match within `max_dist`, or if it could be further away than
    /// `bits`, a limit for finding it with a linear scan.
    #[inline]
    fn indexed_best(
        &self,
        index: &MihIndex,
        query: &[u8],
        max_dist: i64,
        bits: u64,
    ) -> ControlFlow<i64, Option<(u64, usize)>> {
        let kernel = select_bytes_kernel_for_width(self.width);
        let mut best: Option<(u64, u32)> = None;
        let outcome = index.for_each_candidate(
            query,
            bits,
            &mut best,
            |best, id| {
                // Admit ties so a lower index at the same distance can win.
                let limit = best.map_or(max_dist, |(distance, _)| distance as i64);
                let distance = kernel(self.record(id), query, limit);
                if distance != u64::MAX && best.is_none_or(|best| (distance, id) < best) {
                    *best = Some((distance, id));
                }
                Continue(())
            },
            |best, seen| best.is_some_and(|(distance, _)| distance <= seen),
        );
        let settled = match outcome {
            Break(Stop::Settled) => true,
            Break(Stop::Scan) => false,
            Continue(()) => max_dist >= 0 && bits >= max_dist as u64,
        };
        if settled {
            Continue(best.map(|(distance, id)| (distance, id as usize)))
        } else {
            Break(best.map_or(max_dist, |(distance, _)| distance as i64))
        }
    }

    #[inline]
    fn indexed_all(&self, index: &MihIndex, query: &[u8], max_dist: i64) -> Vec<(u64, usize)> {
        let kernel = select_bytes_kernel_for_width(self.width);
        let mut matches: Vec<(u32, u64)> = Vec::new();
        let outcome = index.for_each_candidate(
            query,
            max_dist as u64,
            &mut matches,
            |matches, id| {
                let distance = kernel(self.record(id), query, max_dist);
                if distance != u64::MAX {
                    matches.push((id, distance));
                }
                Continue(())
            },
            |_, _| false,
        );
        if matches!(outcome, Break(Stop::Scan)) {
            return Scan::new(query, max_dist).all_parallel(&self.records);
        }
        // Records turn up once for every substring they share with the query.
        matches.sort_unstable();
        matches.dedup();
        matches
            .into_iter()
            .map(|(id, distance)| (distance, id as usize))
            .collect()
    }
}

fn validate_records(records: &[u8], width: usize) -> Result<(), &'static str> {
    if width == 0 {
        return Err("width must be >0");
    }
    if records.len() % width != 0 {
        return Err("records size must be multiplier of width");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{Break, Catalog, Continue};
    use crate::{
        bytes_array_all_many_within_dist, bytes_array_all_within_dist,
        bytes_array_best_many_within_dist, bytes_array_best_within_dist,
        bytes_array_first_many_within_dist, bytes_array_first_within_dist,
    };

    fn make_records(width: usize, count: usize, seed: u64) -> Vec<u8> {
        let mut state = seed;
        let mut out = vec![0u8; width * count];
        for byte in &mut out {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *byte = (state >> 32) as u8;
        }
        out
    }

    fn flip_bits(buf: &mut [u8], count: usize, seed: u64) {
        let mut state = seed;
        for _ in 0..count {
            state = state
                .wrapping_mul(2862933555777941757)
                .wrapping_add(3037000493);
            let bit = (state as usize) % (buf.len() * 8);
            buf[bit / 8] ^= 1 << (bit & 7);
        }
    }

    /// `cat`'s index, set to never give way to a linear scan.
    fn patient_index(cat: &mut Catalog) -> &super::MihIndex {
        let index = cat.index.as_mut().expect("indexable");
        index.candidate_budget = usize::MAX;
        index
    }

    // The planner only probes when it expects a win, which small test catalogs
    // rarely trigger at larger radii. Drive the indexed paths directly, and
    // compare them with linear scans.
    fn check_indexed_paths(cat: &Catalog, query: &[u8], max_dist: i64, context: &str) {
        let index = cat.index.as_ref().unwrap();
        let records = cat.records();
        let label = format!("width={} max_dist={max_dist} {context}", cat.width());
        assert_eq!(
            cat.indexed_first(index, query, max_dist),
            bytes_array_first_within_dist(records, query, max_dist).unwrap(),
            "first {label}"
        );
        assert_eq!(
            cat.indexed_best(index, query, max_dist, max_dist as u64),
            Continue(bytes_array_best_within_dist(records, query, max_dist).unwrap()),
            "best {label}"
        );
        assert_eq!(
            cat.indexed_all(index, query, max_dist),
            bytes_array_all_within_dist(records, query, max_dist).unwrap(),
            "all {label}"
        );
    }

    #[test]
    fn indexed_paths_match_linear_at_every_probe_radius() {
        for width in [2usize, 3, 8, 16, 32] {
            let count = 1024;
            let mut records = make_records(width, count, 0x5EED ^ width as u64);
            let query = records[7 * width..8 * width].to_vec();
            // Duplicate records and near neighbours, so ties and repeated
            // candidates occur.
            for (k, target) in [3usize, 40, 41, 150, count - 1].into_iter().enumerate() {
                let mut near = query.clone();
                flip_bits(&mut near, k, 0xB17 + k as u64);
                records[target * width..(target + 1) * width].copy_from_slice(&near);
            }
            let mut cat = Catalog::with_index(&records, width).unwrap();
            let m = patient_index(&mut cat).params.m as i64;
            for t in 0..=super::MAX_PROBE_RADIUS as i64 {
                for max_dist in [t * m, t * m + m / 2, (t + 1) * m - 1] {
                    check_indexed_paths(&cat, &query, max_dist, "");
                }
            }
        }
    }

    // For every limit, records at exactly that distance, each of which only one
    // substring gives away. The one that turns up last has the lowest index.
    #[test]
    fn index_finds_differences_however_they_are_spread() {
        let (width, count) = (8, 1024);
        let query = make_records(width, 1, 0xDEED);
        let params = super::MihParams::plan(width * 8, count).unwrap();
        let m = params.m;
        for bits in 0..3 * m {
            let (t, a) = (bits / m, bits % m);
            let mut records = make_records(width, count, bits as u64);
            let giveaways = (0..m).filter(|&j| t > 0 || j <= a);
            for (slot, giveaway) in giveaways.rev().enumerate() {
                let mut record = query.clone();
                let mut distance = 0;
                for j in 0..m {
                    // As different as possible without giving it away.
                    let differing = t + usize::from(j <= a) - usize::from(j == giveaway);
                    for i in 0..differing {
                        let bit = params.s_off[j] as usize + i;
                        record[bit / 8] ^= 0x80 >> (bit % 8);
                    }
                    distance += differing;
                }
                assert_eq!(distance, bits);
                records[slot * width..(slot + 1) * width].copy_from_slice(&record);
            }
            let mut cat = Catalog::with_index(&records, width).unwrap();
            patient_index(&mut cat);
            check_indexed_paths(&cat, &query, bits as i64, "at the limit");
            check_indexed_paths(&cat, &query, bits as i64 + 2, "below the limit");
        }
    }

    #[test]
    fn index_budget_bounds_all_tables_before_allocation() {
        let params = |width: usize, n| super::MihParams::plan(width * 8, n).unwrap();
        for (width, n) in [(8, 18_000_000), (16, 6_000_000), (32, 2_000_000)] {
            assert!(params(width, n).max_bytes(n).is_some(), "{n} x {width}");
        }
        assert!(params(128, 1_000_000).max_bytes(1_000_000).is_none());
        assert!(params(8, 1).max_bytes(usize::MAX).is_none());
    }

    // Buckets with one record, a few and very many, sorted in one go, in a few
    // rounds that leave out the largest partition, and without any copies.
    #[test]
    fn tables_list_every_record_once() {
        let (width, count, s_bits) = (4, 3000, 16);
        assert!(usize::from(s_bits) > super::BucketTable::PARTITION_BITS);
        let mut records = make_records(width, count, 77);
        for (i, record) in records.chunks_exact_mut(width).enumerate().skip(2000) {
            // One bucket gets 800 records, and 42 share 200.
            let key: u16 = if i < 2800 {
                0x1230
            } else {
                0x4560 + i as u16 % 42
            };
            record[..2].copy_from_slice(&key.to_be_bytes());
        }
        let mut want = vec![Vec::new(); 1 << s_bits];
        for (id, record) in records.chunks_exact(width).enumerate() {
            want[usize::from(u16::from_be_bytes([record[0], record[1]]))].push(id as u32);
        }
        for max_scratch in [usize::MAX / 2, 700, 0] {
            let table = super::BucketTable::build(&records, width, s_bits, 0, max_scratch);
            assert!(table.bytes() <= super::BucketTable::max_bytes(count, s_bits).unwrap());
            for (bucket, want) in (0..).zip(&want) {
                assert_eq!(table.is_occupied(bucket), !want.is_empty());
                if !want.is_empty() {
                    assert_eq!(table.ids(&table.entry(bucket)), want, "bucket {bucket:#x}");
                }
            }
        }
    }

    #[test]
    fn planner_compares_costs_and_tries_close_matches_first() {
        let scan = |alone, in_batch| super::ScanNs { alone, in_batch };
        let planner = super::Planner {
            index_ns: vec![10.0, 50.0, 90.0, 800.0, 3000.0],
            near_scan: scan(1000.0, 5000.0),
            far_scan: scan(2000.0, 8000.0),
        };
        assert_eq!(planner.faster_with_index(3, false), Some(800.0));
        assert_eq!(planner.faster_with_index(4, false), None);
        assert_eq!(planner.faster_with_index(4, true), Some(3000.0));
        assert_eq!(planner.faster_with_index(5, true), None);
        assert_eq!(planner.faster_with_index(-1, true), None);
        // The whole limit where that beats a scan, else what a small share of
        // the scan pays for.
        assert_eq!(planner.bits_for_best(3, false), Some(3));
        assert_eq!(planner.bits_for_best(4, false), Some(1));
        assert_eq!(planner.bits_for_best(-1, false), Some(2));
        let slow = super::Planner {
            index_ns: vec![10_000.0],
            ..planner
        };
        assert_eq!(slow.bits_for_best(0, false), None);
    }

    // Whether an indexed search was enough is up to each query.
    #[test]
    fn best_scans_only_for_queries_the_index_cannot_settle() {
        let (width, count) = (8, 4096);
        let records = make_records(width, count, 0xF00D);
        let mut queries = make_records(width, 40, 0xBEEF);
        for (q, query) in queries.chunks_exact_mut(width).enumerate().step_by(3) {
            query.copy_from_slice(&records[q * 7 * width..(q * 7 + 1) * width]);
            query[q % width] ^= 1;
        }
        let mut cat = Catalog::with_index(&records, width).unwrap();
        let planner = &mut cat.index.as_mut().expect("indexable").planner;
        // Room for a few bits, and nowhere near enough for a whole search.
        planner.index_ns = (0..30).map(f64::from).collect();
        for scan in [&mut planner.near_scan, &mut planner.far_scan] {
            (scan.alone, scan.in_batch) = (3.5 / super::TRY_SHARE, 3.5 / super::TRY_SHARE);
        }
        for max_dist in [-1, 0, 2, 64, 100] {
            let want =
                bytes_array_best_many_within_dist(&records, &queries, width, max_dist).unwrap();
            assert_eq!(cat.best_many_within(&queries, max_dist).unwrap(), want);
            for (query, want) in queries.chunks_exact(width).zip(want) {
                assert_eq!(cat.best_within(query, max_dist).unwrap(), want);
            }
        }
    }

    #[test]
    fn catalog_validation_and_accessors() {
        assert!(Catalog::new(b"abc", 0).is_err());
        assert!(Catalog::new(b"abc", 2).is_err());
        let cat = Catalog::new(b"abcd", 2).unwrap();
        assert_eq!(cat.len(), 2);
        assert!(!cat.is_empty());
        assert_eq!(cat.width(), 2);
        assert_eq!(cat.records(), b"abcd");
        assert!(!cat.has_index());
        for width in [8, 136, 176] {
            let record = vec![0; width];
            let cat = Catalog::with_index(&record, width).unwrap();
            assert!(!cat.has_index());
            assert_eq!(cat.index_memory_overhead_bytes(), 0);
            assert_eq!(cat.best_within(&record, 0).unwrap(), Some((0, 0)));
        }
    }

    #[test]
    fn crowded_buckets_abandon_partial_results() {
        let width = 32;
        let query = vec![0; width];
        let mut records = make_records(width, 4096, 194);
        // A selective first substring, then a constant suffix. The index
        // finds matches before hitting the candidate budget.
        for record in records.chunks_exact_mut(width) {
            record[8..].fill(0);
        }
        for i in [7, 49, 4095] {
            records[i * width..(i + 1) * width].fill(0);
        }
        let cat = Catalog::with_index(&records, width).unwrap();
        let index = cat.index.as_ref().expect("indexable");
        let mut visits = 0;
        let result = index.for_each_candidate(
            &query,
            index.params.m as u64 - 1,
            &mut visits,
            |visits, _| {
                *visits += 1;
                Continue(())
            },
            |_, _| false,
        );
        assert!(matches!(result, Break(super::Stop::Scan)));
        assert!(visits > 0 && visits < cat.len());
        let limit = index.params.m as i64 - 1;
        assert_eq!(cat.indexed_first(index, &query, limit), Some(7));
        assert_eq!(
            cat.indexed_all(index, &query, 0),
            [(0, 7), (0, 49), (0, 4095)]
        );
        assert_eq!(cat.first_within(&query, 0).unwrap(), Some(7));
        assert_eq!(cat.best_within(&query, 0).unwrap(), Some((0, 7)));
        assert_eq!(
            cat.all_within(&query, 0).unwrap(),
            [(0, 7), (0, 49), (0, 4095)]
        );
    }

    #[test]
    fn catalog_tie_breaks_match_linear() {
        let width = 8;
        let mut records = vec![0xFF; width * 8];
        records[3 * width..4 * width].fill(0);
        records[6 * width..7 * width].fill(0);
        let query = vec![0; width];
        let cat = Catalog::with_index(&records, width).unwrap();
        assert_eq!(cat.first_within(&query, 0).unwrap(), Some(3));
        assert_eq!(cat.best_within(&query, 0).unwrap(), Some((0, 3)));
        assert_eq!(cat.all_within(&query, 0).unwrap(), vec![(0, 3), (0, 6)]);
    }

    #[test]
    fn catalog_differential_widths_and_radii() {
        for &width in &[1usize, 2, 3, 7, 8, 16, 32, 33, 64] {
            let count = if width <= 8 { 2048 } else { 768 };
            let mut records = make_records(width, count, width as u64 * 17 + 3);
            let planted = count / 3;
            let query_index = count / 2;
            let mut query = records[query_index * width..(query_index + 1) * width].to_vec();
            flip_bits(&mut query, (width * 8 / 16).max(1), 99 + width as u64);
            records[planted * width..(planted + 1) * width].copy_from_slice(&query);

            let cat_index = Catalog::with_index(&records, width).unwrap();
            let cat_linear = Catalog::new(&records, width).unwrap();
            let bits = (width * 8) as i64;
            for radius in [0, 1, 2, 4, 8, bits / 4, bits, bits + 100, -1] {
                let radius = radius.max(-1);
                let expected_first =
                    bytes_array_first_within_dist(&records, &query, radius).unwrap();
                let expected_best = bytes_array_best_within_dist(&records, &query, radius).unwrap();
                let expected_all = bytes_array_all_within_dist(&records, &query, radius).unwrap();
                assert_eq!(
                    cat_index.first_within(&query, radius).unwrap(),
                    expected_first,
                    "first width={width} r={radius}"
                );
                assert_eq!(
                    cat_index.best_within(&query, radius).unwrap(),
                    expected_best,
                    "best width={width} r={radius}"
                );
                assert_eq!(
                    cat_index.all_within(&query, radius).unwrap(),
                    expected_all,
                    "all width={width} r={radius}"
                );
                assert_eq!(
                    cat_linear.first_within(&query, radius).unwrap(),
                    expected_first
                );
                assert_eq!(
                    cat_linear.best_within(&query, radius).unwrap(),
                    expected_best
                );
                assert_eq!(cat_linear.all_within(&query, radius).unwrap(), expected_all);
            }
        }
    }

    #[test]
    fn catalog_many_variants_match_free_functions() {
        let width = 8;
        let records = make_records(width, 2048, 123);
        let mut queries = Vec::new();
        queries.extend_from_slice(&records[10 * width..11 * width]);
        let mut near = records[99 * width..100 * width].to_vec();
        flip_bits(&mut near, 2, 77);
        queries.extend_from_slice(&near);
        queries.extend_from_slice(&make_records(width, 1, 456));
        let cat = Catalog::with_index(&records, width).unwrap();
        for radius in [0, 2, 8, 64, -1] {
            assert_eq!(
                cat.first_many_within(&queries, radius).unwrap(),
                bytes_array_first_many_within_dist(&records, &queries, width, radius).unwrap()
            );
            assert_eq!(
                cat.best_many_within(&queries, radius).unwrap(),
                bytes_array_best_many_within_dist(&records, &queries, width, radius).unwrap()
            );
            assert_eq!(
                cat.all_many_within(&queries, radius).unwrap(),
                bytes_array_all_many_within_dist(&records, &queries, width, radius).unwrap()
            );
        }
    }
}
