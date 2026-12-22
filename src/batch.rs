//! Batch APIs that amortize the Python↔Rust boundary across many distance
//! calculations.
//!
//! Callers pay a single validation + dispatch resolution once per batch, then
//! run a tight loop that reuses the already-resolved kernel or fixed-width
//! scanner. These APIs preserve the semantics of repeated single-call use:
//!
//! * Ordering of results matches the caller's element order.
//! * Ties in `best_*` break on lowest index, exact matches short-circuit.
//! * Threshold semantics for `max_dist` are unchanged (see `api.rs`).
//! * `set_algo` still controls the backend at call time; resolution happens
//!   once per batch call.

use crate::api::{Kernel, Scan};
use crate::par;
use crate::select_bytes_kernel_for_width;

pub(crate) fn pair_count(a: &[u8], b: &[u8], element_size: usize) -> Result<usize, &'static str> {
    if element_size == 0 {
        return Err("`element_size` must be >0");
    }
    if a.len() != b.len() {
        return Err("bytes are NOT the same length");
    }
    if a.len() % element_size != 0 {
        return Err("length must be a multiple of `element_size`");
    }
    Ok(a.len() / element_size)
}

/// Compute Hamming distances between corresponding fixed-width records in two
/// contiguous buffers. Returns one `u64` per record in original order.
///
/// # Errors
/// * `element_size` is zero.
/// * `a.len() != b.len()`.
/// * Buffer length is not a multiple of `element_size`.
pub fn bytes_pairwise_distances(
    a: &[u8],
    b: &[u8],
    element_size: usize,
) -> Result<Vec<u64>, &'static str> {
    let count = pair_count(a, b, element_size)?;
    if count == 0 {
        return Ok(Vec::new());
    }
    #[cfg(target_arch = "aarch64")]
    if neon_pairwise_enabled(element_size) {
        return Ok(crate::neon_block::pairwise_distances(a, b, element_size));
    }
    #[cfg(target_arch = "x86_64")]
    if x86_pairwise_avx2_enabled() && matches!(element_size, 8 | 16 | 32 | 64) {
        let mut out = vec![0u64; count];
        // x86_64 is little-endian, so each u64's little-endian byte image is
        // its native representation and the kernel can write in place.
        let bytes =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), count * 8) };
        write_pairwise_avx2(a, b, element_size, bytes);
        return Ok(out);
    }
    let kernel = select_bytes_kernel_for_width(element_size);
    Ok(a.chunks_exact(element_size)
        .zip(b.chunks_exact(element_size))
        .map(|(a_chunk, b_chunk)| kernel(a_chunk, b_chunk, -1))
        .collect())
}

/// Compute Hamming distances and write them as little-endian `u64` values into
/// `out`. `out` must be exactly `count * 8` bytes, where `count = a.len() /
/// element_size`.
///
/// Returns the number of distances written.
///
/// # Errors
/// * Same input validation as [`bytes_pairwise_distances`].
/// * `out.len() != count * 8`.
pub fn bytes_pairwise_distances_into(
    a: &[u8],
    b: &[u8],
    element_size: usize,
    out: &mut [u8],
) -> Result<usize, &'static str> {
    let count = pair_count(a, b, element_size)?;
    let expected = count.checked_mul(8).ok_or("output capacity overflows")?;
    if out.len() != expected {
        return Err("`out` must be exactly count*8 bytes");
    }
    if count == 0 {
        return Ok(0);
    }
    #[cfg(target_arch = "aarch64")]
    if neon_pairwise_enabled(element_size) {
        crate::neon_block::pairwise_distances_into(a, b, element_size, out);
        return Ok(count);
    }
    #[cfg(target_arch = "x86_64")]
    if x86_pairwise_avx2_enabled() && matches!(element_size, 8 | 16 | 32 | 64) {
        write_pairwise_avx2(a, b, element_size, out);
        return Ok(count);
    }
    let kernel = select_bytes_kernel_for_width(element_size);
    for ((a_chunk, b_chunk), out_chunk) in a
        .chunks_exact(element_size)
        .zip(b.chunks_exact(element_size))
        .zip(out.chunks_exact_mut(8))
    {
        out_chunk.copy_from_slice(&kernel(a_chunk, b_chunk, -1).to_le_bytes());
    }
    Ok(count)
}

/// Fixed-width NEON pairwise kernels replace the per-record kernel call for
/// common widths when the active algorithm would use NEON anyway.
#[cfg(target_arch = "aarch64")]
#[inline]
fn neon_pairwise_enabled(element_size: usize) -> bool {
    use crate::{ALGO_NATIVE, ALGO_NEON};
    let algo = crate::current_algo();
    (algo == ALGO_NATIVE || algo == ALGO_NEON)
        && crate::neon_block::has_pairwise_kernel(element_size)
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn x86_pairwise_avx2_enabled() -> bool {
    let algo = crate::current_algo();
    matches!(
        algo,
        crate::ALGO_NATIVE | crate::ALGO_AVX2 | crate::ALGO_AVX512
    ) && is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("popcnt")
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn write_pairwise_avx2(a: &[u8], b: &[u8], element_size: usize, out: &mut [u8]) {
    unsafe {
        match element_size {
            8 => crate::x86_block::pairwise_avx2_fixed::<8>(a, b, out),
            16 => crate::x86_block::pairwise_avx2_fixed::<16>(a, b, out),
            32 => crate::x86_block::pairwise_avx2_fixed::<32>(a, b, out),
            64 => crate::x86_block::pairwise_avx2_fixed::<64>(a, b, out),
            _ => unreachable!(),
        }
    }
}

/// Validate the buffers and select the kernel once per batch.
#[inline]
fn resolve_multi_scan<'a>(
    catalog: &'a [u8],
    queries: &'a [u8],
    query_width: usize,
) -> Result<(usize, Kernel), &'static str> {
    if query_width == 0 {
        return Err("`query_width` must be >0");
    }
    if catalog.len() % query_width != 0 {
        return Err("catalog length must be a multiple of `query_width`");
    }
    if queries.len() % query_width != 0 {
        return Err("queries length must be a multiple of `query_width`");
    }
    Ok((queries.len() / query_width, Kernel::for_width(query_width)))
}

/// Share of the parallel threshold that a batch of early-exit scans reads
/// serially before judging, from the queries answered so far, whether the
/// rest is worth spreading across threads. See [`map_queries_with`].
const EARLY_EXIT_PREFIX_SHARE: usize = 32;

/// Records a scan read before it stopped early, or `None` if it read every
/// record it was given.
type StoppedEarly<R> = fn(&R) -> Option<usize>;

/// `first` stops at its match.
fn first_stopped(found: &Option<usize>) -> Option<usize> {
    found.map(|index| index + 1)
}

/// `best` stops at an exact match.
fn best_stopped(best: &Option<(u64, usize)>) -> Option<usize> {
    match *best {
        Some((0, index)) => Some(index + 1),
        _ => None,
    }
}

/// Run one scan per query against `catalog`, in query order.
///
/// Large batches spread whole queries across threads, each scanned serially,
/// which parallelizes better than splitting every catalog scan. With fewer
/// queries than threads over a catalog big enough to split on its own, each
/// query's scan is parallelized instead. `stopped` marks scans that can stop
/// early, whose batches first run a serial prefix.
fn map_queries<R, S, P>(
    catalog: &[u8],
    queries: &[u8],
    query_width: usize,
    max_dist: i64,
    stopped: Option<StoppedEarly<R>>,
    serial: S,
    parallel: P,
) -> Result<Vec<R>, &'static str>
where
    R: Send,
    S: Fn(&Scan<'_>, &[u8]) -> R + Sync,
    P: Fn(&Scan<'_>, &[u8]) -> R,
{
    map_queries_with(
        catalog,
        queries,
        query_width,
        max_dist,
        None,
        stopped,
        serial,
        parallel,
    )
}

/// `map_queries` with an explicit minimum total work, in bytes scanned, for
/// spreading queries across threads, and an explicit serial prefix: a budget
/// in bytes read, and how a scan's result shows it stopped early.
///
/// The threshold is checked against full scans, but `first` (and `best`, on
/// an exact match) can stop far short of one, so a batch that clears it may
/// still be cheap. The prefix answers queries serially, each within what is
/// left of the budget, until the budget is spent or a query needs more; that
/// query and the rest are then planned as usual. Past the budget it carries
/// on while the batch, extrapolated from the queries answered so far, would
/// stay below the threshold, but never reads more than the threshold in all.
/// A batch that turns out cheap never wakes the pool; one that doesn't
/// spends at most the budget serially (the threshold if its cheap queries
/// come first), including the window of the query that is scanned again.
#[allow(clippy::too_many_arguments)]
fn map_queries_with<R, S, P>(
    catalog: &[u8],
    queries: &[u8],
    query_width: usize,
    max_dist: i64,
    tuning: Option<(usize, usize)>,
    stopped: Option<StoppedEarly<R>>,
    serial: S,
    parallel: P,
) -> Result<Vec<R>, &'static str>
where
    R: Send,
    S: Fn(&Scan<'_>, &[u8]) -> R + Sync,
    P: Fn(&Scan<'_>, &[u8]) -> R,
{
    let (query_count, kernel) = resolve_multi_scan(catalog, queries, query_width)?;
    let (threshold, budget) = tuning.unwrap_or_else(|| {
        let threshold = crate::api::parallel_threshold(query_width, max_dist, kernel.is_scanner());
        (threshold, threshold / EARLY_EXIT_PREFIX_SHARE)
    });
    let prefix = stopped.map(|stop| (budget, stop));
    let scan = |q: usize| {
        Scan::with_kernel(
            &queries[q * query_width..(q + 1) * query_width],
            max_dist,
            kernel,
        )
    };
    let each_query_splits = catalog.len() >= threshold;
    if each_query_splits && query_count < par::threads() {
        return Ok((0..query_count)
            .map(|q| parallel(&scan(q), catalog))
            .collect());
    }
    let mut results = match prefix {
        Some(prefix) => serial_prefix(
            catalog,
            queries,
            query_width,
            max_dist,
            kernel,
            prefix,
            threshold,
            &serial,
        ),
        None => Vec::with_capacity(query_count),
    };
    let done = results.len();
    let rest = query_count - done;
    match par::plan_items(rest, catalog.len(), threshold) {
        Some(plan) => {
            let per_chunk = par::map_chunks(plan.chunks, |chunk| {
                let (start, end) = plan.range(chunk, rest);
                (done + start..done + end)
                    .map(|q| serial(&scan(q), catalog))
                    .collect::<Vec<R>>()
            });
            results.extend(per_chunk.into_iter().flatten());
        }
        None if each_query_splits => {
            results.extend((done..query_count).map(|q| parallel(&scan(q), catalog)))
        }
        None => results.extend((done..query_count).map(|q| serial(&scan(q), catalog))),
    }
    Ok(results)
}

/// The serial prefix of [`map_queries_with`]: results for the queries it
/// answers, from the first. Out of line, so its loop has the registers to
/// itself and costs no more per query than a plain serial loop; the budget
/// and threshold are counted in records for the same reason.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn serial_prefix<R, S>(
    catalog: &[u8],
    queries: &[u8],
    query_width: usize,
    max_dist: i64,
    kernel: Kernel,
    (budget, stopped): (usize, StoppedEarly<R>),
    threshold: usize,
    serial: &S,
) -> Vec<R>
where
    S: Fn(&Scan<'_>, &[u8]) -> R,
{
    let query_count = queries.len() / query_width;
    let records = catalog.len() / query_width;
    let budget = budget / query_width;
    let limit = threshold / query_width;
    let mut results = Vec::with_capacity(query_count);
    let mut read = 0usize;
    for query in queries.chunks_exact(query_width) {
        let answered = results.len();
        let cap = if read < budget {
            budget
        } else if read.saturating_mul(query_count) < limit.saturating_mul(answered) {
            limit
        } else {
            break;
        };
        let window = records.min(cap - read);
        let scan = Scan::with_kernel(query, max_dist, kernel);
        let result = serial(&scan, &catalog[..window * query_width]);
        read += match stopped(&result) {
            Some(stopped_after) => stopped_after,
            None if window == records => window,
            None => break,
        };
        results.push(result);
    }
    results
}

/// Multi-query variant of [`bytes_array_first_within_dist`]:
/// runs the same scan for every fixed-width slice of `queries` against the
/// same `catalog`, returning one `Option<usize>` per query in query order.
pub fn bytes_array_first_many_within_dist(
    catalog: &[u8],
    queries: &[u8],
    query_width: usize,
    max_dist: i64,
) -> Result<Vec<Option<usize>>, &'static str> {
    map_queries(
        catalog,
        queries,
        query_width,
        max_dist,
        Some(first_stopped),
        |scan, catalog| scan.first(catalog),
        |scan, catalog| scan.first_parallel(catalog),
    )
}

/// Multi-query variant of [`bytes_array_best_within_dist`].
pub fn bytes_array_best_many_within_dist(
    catalog: &[u8],
    queries: &[u8],
    query_width: usize,
    max_dist: i64,
) -> Result<Vec<Option<(u64, usize)>>, &'static str> {
    map_queries(
        catalog,
        queries,
        query_width,
        max_dist,
        Some(best_stopped),
        |scan, catalog| scan.best(catalog),
        |scan, catalog| scan.best_parallel(catalog),
    )
}

/// Multi-query variant of [`bytes_array_all_within_dist`].
pub fn bytes_array_all_many_within_dist(
    catalog: &[u8],
    queries: &[u8],
    query_width: usize,
    max_dist: i64,
) -> Result<Vec<Vec<(u64, usize)>>, &'static str> {
    map_queries(
        catalog,
        queries,
        query_width,
        max_dist,
        None,
        |scan, catalog| scan.all(catalog),
        |scan, catalog| scan.all_parallel(catalog),
    )
}

pub(crate) fn compact_count(records: &[u8], query: &[u8]) -> Result<usize, &'static str> {
    let width = query.len();
    if width == 0 {
        return Err("`elem_to_compare` size must be >0");
    }
    if records.len() % width != 0 {
        return Err("`array_of_elems` size must be multiplier of `elem_to_compare`");
    }
    if width > u16::MAX as usize / 8 {
        return Err("element width too large for u16 packed distances");
    }
    let count = records.len() / width;
    if count > u32::MAX as usize {
        return Err("catalog record count exceeds u32::MAX");
    }
    Ok(count)
}

/// [`crate::block::visit`] with the best kernel for the query's width.
fn visit_matches<F: FnMut(usize, u64, usize)>(
    records: &[u8],
    query: &[u8],
    max_dist: i64,
    backend: Option<u8>,
    from: (usize, usize),
    mut emit: F,
) -> (F, usize) {
    #[cfg(target_arch = "aarch64")]
    if backend == Some(crate::ALGO_NEON) {
        return crate::neon_block::visit_matches(records, query, max_dist, from, emit);
    }
    #[cfg(target_arch = "x86_64")]
    if let Some(algo) = backend {
        // SAFETY: `block_backend` checked the CPU features and the width.
        return unsafe {
            crate::x86_block::visit_matches(algo, records, query, max_dist, from, emit)
        };
    }
    let kernel = select_bytes_kernel_for_width(query.len());
    let (mut k, base) = from;
    for (i, record) in records.chunks_exact(query.len()).enumerate() {
        let d = kernel(record, query, max_dist);
        if d != u64::MAX {
            emit(k, d, base + i);
            k += 1;
        }
    }
    (emit, k)
}

/// After compact_count has validated both dimensions, call
/// `emit(k, distance, index)` for match `k`, in catalog order. Returns how many
/// there are.
///
/// Dense output is bandwidth-bound: write it directly without chunk vectors.
/// Sparse scans still benefit from splitting a large catalog across cores.
pub(crate) fn compact_matches(
    records: &[u8],
    query: &[u8],
    max_dist: i64,
    emit: impl FnMut(usize, u64, usize),
) -> usize {
    let width = query.len();
    let backend = crate::api::block_backend(width);
    let all = max_dist < 0 || max_dist >= (width * 8) as i64;
    if all || records.len() < crate::api::MIN_PAR_THRESHOLD_BYTES {
        return visit_matches(records, query, max_dist, backend, (0, 0), emit).1;
    }
    let threshold = crate::api::parallel_threshold(width, max_dist, backend.is_some());
    if records.len() < threshold {
        return visit_matches(records, query, max_dist, backend, (0, 0), emit).1;
    }
    let count = records.len() / width;
    let prefix = (4096 / width).max(1).min(count);
    let (head, rest) = records.split_at(prefix * width);
    let (mut emit, mut written) = visit_matches(head, query, max_dist, backend, (0, 0), emit);
    if written * 16 <= prefix {
        if let Some(plan) = par::split(count - prefix, width, threshold) {
            let chunks = par::map_chunks(plan.chunks, |chunk| {
                let (start, end) = plan.range(chunk, count - prefix);
                let records = &rest[start * width..end * width];
                let mut matches = Vec::new();
                let from = (0, prefix + start);
                let put = |_, d, i| matches.push((d as u16, i as u32));
                let _ = visit_matches(records, query, max_dist, backend, from, put);
                matches
            });
            for (d, i) in chunks.into_iter().flatten() {
                emit(written, u64::from(d), i as usize);
                written += 1;
            }
            return written;
        }
    }
    visit_matches(rest, query, max_dist, backend, (written, prefix), emit).1
}

/// Makes room in `out` for another item after the first `k`.
///
/// This is what `push` does when it has to, but marked as unlikely. Otherwise the
/// scan saves its vectors for a call that might come after every block.
///
/// SAFETY: the first `k` items are initialized.
#[cold]
#[inline(never)]
pub(crate) unsafe fn grow<T>(out: &mut Vec<T>, k: usize) {
    out.set_len(k);
    out.reserve(1);
}

/// Dense-transport variant of [`bytes_array_all_within_dist`]: returns matched
/// distances as `Vec<u16>` and matched indices as `Vec<u32>` in ascending
/// index order.
///
/// # Errors
/// * `small_array` is empty.
/// * `big_array.len() % small_array.len() != 0`.
/// * Element width would allow distances exceeding `u16::MAX` bits.
/// * Catalog would produce indices exceeding `u32::MAX`.
pub fn bytes_array_all_within_dist_packed(
    big_array: &[u8],
    small_array: &[u8],
    max_dist: i64,
) -> Result<(Vec<u16>, Vec<u32>), &'static str> {
    let count = compact_count(big_array, small_array)?;
    let (mut distances, mut indices) = (Vec::<u16>::new(), Vec::<u32>::new());
    if max_dist < 0 || max_dist >= (small_array.len() * 8) as i64 {
        distances.reserve_exact(count);
        indices.reserve_exact(count);
    }
    // Pushing would update both lengths in memory for every match, and take up to
    // twice as long.
    let (d_vec, i_vec) = (&mut distances, &mut indices);
    let mut room = d_vec.capacity().min(i_vec.capacity());
    let (mut d_out, mut i_out) = (d_vec.as_mut_ptr(), i_vec.as_mut_ptr());
    let written = compact_matches(big_array, small_array, max_dist, move |k, d, i| {
        // SAFETY: the first `k` matches are initialized, and `d_out` and `i_out`
        // have room for `room`.
        unsafe {
            if k == room {
                grow(d_vec, k);
                grow(i_vec, k);
                room = d_vec.capacity().min(i_vec.capacity());
                (d_out, i_out) = (d_vec.as_mut_ptr(), i_vec.as_mut_ptr());
            }
            d_out.add(k).write(d as u16);
            i_out.add(k).write(i as u32);
        }
    });
    // SAFETY: as above.
    unsafe {
        distances.set_len(written);
        indices.set_len(written);
    }
    Ok((distances, indices))
}

/// Write `all_within_dist` results into caller-provided u16 distance and u32
/// index buffers. Returns the number of matches written.
///
/// The buffers must be able to hold the worst case (all records match); the
/// caller is responsible for sizing them appropriately.
///
/// # Errors
/// * Same as [`bytes_array_all_within_dist_packed`].
/// * `out_distances_u16.len() < num_records`.
/// * `out_indices_u32.len() < num_records`.
pub fn bytes_array_all_within_dist_into(
    big_array: &[u8],
    small_array: &[u8],
    max_dist: i64,
    out_distances_u16: &mut [u16],
    out_indices_u32: &mut [u32],
) -> Result<usize, &'static str> {
    let num_records = compact_count(big_array, small_array)?;
    if out_distances_u16.len() < num_records || out_indices_u32.len() < num_records {
        return Err("output buffers must have capacity for at least num_records entries");
    }
    let d_out = out_distances_u16.as_mut_ptr();
    let i_out = out_indices_u32.as_mut_ptr();
    let written = compact_matches(big_array, small_array, max_dist, move |k, d, i| {
        // SAFETY: there are at most as many matches as records, for all of which
        // there is room.
        unsafe {
            d_out.add(k).write(d as u16);
            i_out.add(k).write(i as u32);
        }
    });
    Ok(written)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_records(width: usize, count: usize, seed: u64) -> Vec<u8> {
        let mut state = seed;
        let mut out = Vec::with_capacity(width * count);
        for _ in 0..(width * count) {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            out.push((state >> 33) as u8);
        }
        out
    }

    fn oracle_distance(a: &[u8], b: &[u8]) -> u64 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| (x ^ y).count_ones() as u64)
            .sum()
    }

    // Force the parallel-over-queries path on a small batch and compare with
    // independent per-query scans; queries copied from the catalog make exact
    // matches (and therefore early exits) common. Serial prefix budgets range
    // from none, through windows that end before, inside or after the first
    // match, to one covering the whole batch.
    #[test]
    fn many_query_split_matches_per_query_scans() {
        for &width in &[8usize, 16, 20] {
            let catalog = make_records(width, 3000, 0xCA7 + width as u64);
            let mut queries = make_records(width, 37, 0x9E7 + width as u64);
            for (q, at) in [(0usize, 7usize), (5, 1500), (36, 2999)] {
                queries[q * width..(q + 1) * width]
                    .copy_from_slice(&catalog[at * width..(at + 1) * width]);
            }
            let budgets = [
                None,
                Some(0),
                Some(3 * width),
                Some(700 * width + 5),
                Some(catalog.len()),
                Some(5 * catalog.len()),
                Some(usize::MAX / 2),
            ];
            // A zero threshold stops the prefix at its budget; four catalogs let
            // it carry on while the batch projects below that.
            let thresholds = [0, 4 * catalog.len()];
            for &max_dist in &[-1i64, 0, 4, width as i64 * 3, width as i64 * 8] {
                for (threshold, budget) in thresholds
                    .iter()
                    .flat_map(|&t| budgets.iter().map(move |&b| (t, b)))
                {
                    let first = map_queries_with(
                        &catalog,
                        &queries,
                        width,
                        max_dist,
                        Some((threshold, budget.unwrap_or(0))),
                        budget.map(|_| first_stopped as StoppedEarly<_>),
                        |s, c| s.first(c),
                        |s, c| s.first_parallel(c),
                    )
                    .unwrap();
                    let best = map_queries_with(
                        &catalog,
                        &queries,
                        width,
                        max_dist,
                        Some((threshold, budget.unwrap_or(0))),
                        budget.map(|_| best_stopped as StoppedEarly<_>),
                        |s, c| s.best(c),
                        |s, c| s.best_parallel(c),
                    )
                    .unwrap();
                    let all = map_queries_with(
                        &catalog,
                        &queries,
                        width,
                        max_dist,
                        Some((threshold, budget.unwrap_or(0))),
                        budget.map(|_| (|_| None) as StoppedEarly<_>),
                        |s, c| s.all(c),
                        |s, c| s.all_parallel(c),
                    )
                    .unwrap();
                    for (q, query) in queries.chunks_exact(width).enumerate() {
                        let label = format!(
                            "width={width} max_dist={max_dist} budget={budget:?} query={q}"
                        );
                        assert_eq!(
                            first[q],
                            crate::api::Scan::new(query, max_dist).first(&catalog),
                            "first {label}"
                        );
                        assert_eq!(
                            best[q],
                            crate::api::Scan::new(query, max_dist).best(&catalog),
                            "best {label}"
                        );
                        assert_eq!(
                            all[q],
                            crate::api::Scan::new(query, max_dist).all(&catalog),
                            "all {label}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn pairwise_matches_oracle_various_widths() {
        for &width in &[1usize, 16, 24, 32, 33] {
            let count = 41;
            let a = make_records(width, count, 0xDEAD_BEEF);
            let b = make_records(width, count, 0xCAFE_F00D);
            let expected: Vec<u64> = (0..count)
                .map(|i| {
                    oracle_distance(
                        &a[i * width..(i + 1) * width],
                        &b[i * width..(i + 1) * width],
                    )
                })
                .collect();
            let got = bytes_pairwise_distances(&a, &b, width).unwrap();
            assert_eq!(got, expected, "mismatch at width {width}");
        }
    }

    #[test]
    fn pairwise_empty_batch() {
        let got = bytes_pairwise_distances(&[], &[], 16).unwrap();
        assert!(got.is_empty());
    }

    #[test]
    fn pairwise_error_shapes() {
        assert!(bytes_pairwise_distances(b"aa", b"bb", 0).is_err());
        assert!(bytes_pairwise_distances(b"aaa", b"bbb", 2).is_err());
        assert!(bytes_pairwise_distances(b"aa", b"bbb", 1).is_err());
    }

    #[test]
    fn pairwise_into_writes_le_and_returns_count() {
        let width = 16;
        let count = 5;
        let a = make_records(width, count, 1);
        let b = make_records(width, count, 2);
        let mut out = vec![0u8; count * 8];
        let n = bytes_pairwise_distances_into(&a, &b, width, &mut out).unwrap();
        assert_eq!(n, count);
        let list = bytes_pairwise_distances(&a, &b, width).unwrap();
        for (i, d) in list.iter().enumerate() {
            let bytes: [u8; 8] = out[i * 8..(i + 1) * 8].try_into().unwrap();
            assert_eq!(u64::from_le_bytes(bytes), *d);
        }
    }

    #[test]
    fn pairwise_into_rejects_wrong_size() {
        let width = 16;
        let count = 5;
        let a = make_records(width, count, 1);
        let b = make_records(width, count, 2);
        let mut ok = vec![0u8; count * 8];
        assert!(bytes_pairwise_distances_into(&a, &b, width, &mut ok).is_ok());
        let mut short = vec![0u8; count * 8 - 1];
        assert!(bytes_pairwise_distances_into(&a, &b, width, &mut short).is_err());
        let mut long = vec![0u8; count * 8 + 1];
        assert!(bytes_pairwise_distances_into(&a, &b, width, &mut long).is_err());
    }

    #[test]
    fn multi_query_first_matches_repeated_calls() {
        let width = 16;
        let catalog = make_records(width, 100, 11);
        let queries = make_records(width, 7, 12);
        let batch = bytes_array_first_many_within_dist(&catalog, &queries, width, 8).unwrap();
        assert_eq!(batch.len(), 7);
        for (q_index, want) in batch.iter().enumerate() {
            let query = &queries[q_index * width..(q_index + 1) * width];
            let got = crate::bytes_array_first_within_dist(&catalog, query, 8).unwrap();
            assert_eq!(*want, got, "query {q_index}");
        }
    }

    #[test]
    fn multi_query_best_matches_repeated_calls() {
        let width = 16;
        let catalog = make_records(width, 200, 21);
        let queries = make_records(width, 5, 22);
        let batch = bytes_array_best_many_within_dist(&catalog, &queries, width, 64).unwrap();
        for (q_index, want) in batch.iter().enumerate() {
            let query = &queries[q_index * width..(q_index + 1) * width];
            let got = crate::bytes_array_best_within_dist(&catalog, query, 64).unwrap();
            assert_eq!(*want, got, "query {q_index}");
        }
    }

    #[test]
    fn multi_query_all_matches_repeated_calls() {
        let width = 16;
        let catalog = make_records(width, 40, 31);
        let queries = make_records(width, 3, 32);
        let batch = bytes_array_all_many_within_dist(&catalog, &queries, width, 62).unwrap();
        for (q_index, want) in batch.iter().enumerate() {
            let query = &queries[q_index * width..(q_index + 1) * width];
            let got = crate::bytes_array_all_within_dist(&catalog, query, 62).unwrap();
            assert_eq!(*want, got, "query {q_index}");
        }
    }

    #[test]
    fn multi_query_empty_queries() {
        let catalog = make_records(16, 5, 1);
        let queries: Vec<u8> = Vec::new();
        assert!(
            bytes_array_first_many_within_dist(&catalog, &queries, 16, 4)
                .unwrap()
                .is_empty()
        );
        assert!(bytes_array_best_many_within_dist(&catalog, &queries, 16, 4)
            .unwrap()
            .is_empty());
        assert!(bytes_array_all_many_within_dist(&catalog, &queries, 16, 4)
            .unwrap()
            .is_empty());
    }

    #[test]
    fn packed_all_matches_list_and_dense_case() {
        let width = 16;
        let catalog = make_records(width, 128, 41);
        let query = &catalog[3 * width..4 * width]; // dense: at least one exact match
        let list = crate::bytes_array_all_within_dist(&catalog, query, 128).unwrap();
        let (dists, idxs) = bytes_array_all_within_dist_packed(&catalog, query, 128).unwrap();
        assert_eq!(dists.len(), list.len());
        assert_eq!(idxs.len(), list.len());
        for (i, (d, idx)) in list.iter().enumerate() {
            assert_eq!(dists[i] as u64, *d);
            assert_eq!(idxs[i] as usize, *idx);
        }
        // include an exact match at least once
        assert!(list.iter().any(|(d, _)| *d == 0));
    }

    #[test]
    fn packed_all_sparse_case() {
        let width = 16;
        let catalog = make_records(width, 200, 51);
        let query = &catalog[10 * width..11 * width];
        // Very tight max_dist: only exact matches.
        let (dists, idxs) = bytes_array_all_within_dist_packed(&catalog, query, 0).unwrap();
        assert!(!dists.is_empty());
        for (i, &d) in dists.iter().enumerate() {
            assert_eq!(d, 0);
            let idx = idxs[i] as usize;
            assert_eq!(&catalog[idx * width..(idx + 1) * width], query);
        }
    }

    #[test]
    fn packed_into_matches_packed() {
        let width = 16;
        let catalog = make_records(width, 128, 61);
        let query = &catalog[5 * width..6 * width];
        let num_records = catalog.len() / width;
        let (dists, idxs) = bytes_array_all_within_dist_packed(&catalog, query, 128).unwrap();
        let mut out_d = vec![0u16; num_records];
        let mut out_i = vec![0u32; num_records];
        let n =
            bytes_array_all_within_dist_into(&catalog, query, 128, &mut out_d, &mut out_i).unwrap();
        assert_eq!(n, dists.len());
        assert_eq!(&out_d[..n], &dists[..]);
        assert_eq!(&out_i[..n], &idxs[..]);
    }

    #[test]
    fn packed_into_rejects_short_buffers() {
        let width = 16;
        let catalog = make_records(width, 8, 71);
        let query = &catalog[0..width];
        let mut short_d = vec![0u16; 4];
        let mut ok_i = vec![0u32; 8];
        assert!(
            bytes_array_all_within_dist_into(&catalog, query, 128, &mut short_d, &mut ok_i,)
                .is_err()
        );
        let mut ok_d = vec![0u16; 8];
        let mut short_i = vec![0u32; 4];
        assert!(
            bytes_array_all_within_dist_into(&catalog, query, 128, &mut ok_d, &mut short_i,)
                .is_err()
        );
    }

    #[test]
    fn algorithm_invariance_pairwise() {
        let width = 16;
        let a = make_records(width, 50, 81);
        let b = make_records(width, 50, 82);
        let baseline = bytes_pairwise_distances(&a, &b, width).unwrap();
        for algo in ["classic", "native"] {
            crate::api::set_algorithm(algo).unwrap();
            let got = bytes_pairwise_distances(&a, &b, width).unwrap();
            assert_eq!(got, baseline, "mismatch under algo {algo}");
        }
        crate::api::set_algorithm("native").unwrap();
    }

    #[test]
    fn best_many_tiebreak_lowest_index() {
        let width = 16;
        let mut catalog = vec![0xFFu8; width * 20];
        // Two exact-match entries at indices 4 and 9.
        for &idx in &[4usize, 9] {
            for byte in &mut catalog[idx * width..(idx + 1) * width] {
                *byte = 0;
            }
        }
        let query = vec![0u8; width];
        let batch = bytes_array_best_many_within_dist(&catalog, &query, width, 128).unwrap();
        assert_eq!(batch, vec![Some((0u64, 4usize))]);
    }

    #[test]
    fn all_many_ordering_preserved() {
        let width = 16;
        let mut catalog = vec![0xFFu8; width * 12];
        for &idx in &[1usize, 5, 8, 11] {
            for byte in &mut catalog[idx * width..(idx + 1) * width] {
                *byte = 0;
            }
        }
        let query = vec![0u8; width];
        // 0xFF vs 0 distance = 128 bits over 16 bytes; use max_dist 4 so only
        // the exact matches survive.
        let batch = bytes_array_all_many_within_dist(&catalog, &query, width, 4).unwrap();
        assert_eq!(batch.len(), 1);
        let matches: Vec<usize> = batch[0].iter().map(|&(_, i)| i).collect();
        assert_eq!(matches, vec![1, 5, 8, 11]);
    }
}
