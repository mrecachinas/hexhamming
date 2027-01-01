//! Fast Hamming distance calculation for hexadecimal strings and byte arrays.
//!
//! This module provides blazingly fast bitwise Hamming distance calculation
//! using SIMD intrinsics where available.
//!
//! # Optimizations
//! - Branchless hex parsing with 256-byte lookup table
//! - SIMD vectorized processing (AVX2/SSE4.1/NEON)
//! - Batched horizontal summation to minimize lane reductions
//! - Unsafe bounds elimination in hot loops
//! - Algorithm selection based on input size thresholds
//!
//! This file is the central routing layer: public Rust APIs live in `api`,
//! optional PyO3 bindings live in `python`, and the hot loops are delegated to
//! scalar or architecture-specific modules after lightweight runtime checks.

use std::sync::atomic::{AtomicU8, Ordering};

// `api` exposes the Rust API re-exported below. When the `python` feature is
// enabled, `python` registers the PyO3 module and maps Python errors/GIL policy
// onto the same dispatch functions used by Rust callers.
mod api;
mod batch;
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
mod block;
mod catalog;
mod classic;
#[cfg(all(test, any(target_arch = "aarch64", target_arch = "x86_64")))]
mod guard_pages;
mod hex;
mod native;
#[cfg(target_arch = "aarch64")]
mod neon_block;
#[cfg(target_arch = "aarch64")]
mod neon_simd;
mod par;
#[cfg(feature = "python")]
mod python;
// Raw METH_FASTCALL bindings rely on CPython's tuple macros and object
// layouts and the GIL. Free-threaded builds use the PyO3 snapshot path.
#[cfg(feature = "python")]
#[cfg(not(any(PyPy, GraalPy, RustPython, Py_GIL_DISABLED)))]
mod raw_python;
#[cfg(test)]
mod tests;
#[cfg(target_arch = "x86_64")]
mod x86_block;
#[cfg(target_arch = "x86_64")]
mod x86_simd;

pub use api::*;
pub use batch::{
    bytes_array_all_many_within_dist, bytes_array_all_within_dist_into,
    bytes_array_all_within_dist_packed, bytes_array_best_many_within_dist,
    bytes_array_first_many_within_dist, bytes_pairwise_distances, bytes_pairwise_distances_into,
};
pub use catalog::Catalog;

/// Lookup table for popcount of 4-bit values (0-15).
/// Hex string distance is computed one nibble at a time, so this avoids a
/// wider popcount for the scalar tail and fallback paths.
pub(crate) const LOOKUP: [u8; 16] = [0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4];

/// Branchless ASCII hex character to nibble lookup table.
/// Invalid characters map to 0xFF, letting hot loops OR several parsed nibbles
/// together and test the high bits once instead of branching per character.
pub(crate) const HEX_LOOKUP: [u8; 256] = {
    let mut table = [0xFFu8; 256];
    let mut i = 0u8;
    loop {
        table[i as usize] = match i {
            b'0'..=b'9' => i - b'0',
            b'A'..=b'F' => i - b'A' + 10,
            b'a'..=b'f' => i - b'a' + 10,
            _ => 0xFF,
        };
        if i == 255 {
            break;
        }
        i += 1;
    }
    table
};

/// Algorithm selection constants stored in `CURRENT_ALGO`.
/// Not every value exists on every target; `cfg` keeps unsupported SIMD code
/// out of the build and each dispatcher still verifies runtime CPU features.
/// `ALGO_AUTO` stands for a choice not made yet and is never returned by
/// [`current_algo`].
pub(crate) const ALGO_AUTO: u8 = u8::MAX;
pub(crate) const ALGO_CLASSIC: u8 = 0;
pub(crate) const ALGO_NATIVE: u8 = 1;
#[cfg(target_arch = "x86_64")]
pub(crate) const ALGO_SSE41: u8 = 2;
#[cfg(target_arch = "x86_64")]
pub(crate) const ALGO_AVX2: u8 = 3;
#[cfg(target_arch = "x86_64")]
pub(crate) const ALGO_AVX512: u8 = 5;
#[cfg(target_arch = "aarch64")]
pub(crate) const ALGO_NEON: u8 = 4;

/// Thresholds for algorithm selection (tuned for typical CPU cache behavior).
/// Very short inputs stay scalar because SIMD setup and horizontal reduction
/// can cost more than the distance calculation itself.
#[allow(dead_code)]
pub(crate) const SCALAR_THRESHOLD: usize = 16; // Below this, scalar may beat SIMD
#[allow(dead_code)]
pub(crate) const SSE_THRESHOLD: usize = 64; // Use SSE for medium strings

/// Current algorithm selection shared by Rust and Python entry points; read it
/// with [`current_algo`]. Relaxed ordering is enough: this is a best-effort
/// performance knob, and all implementations produce identical results.
pub(crate) static CURRENT_ALGO: AtomicU8 = AtomicU8::new(ALGO_AUTO);

/// The selected algorithm. Unless `set_algorithm` was called, the first use
/// picks the best one for this CPU.
#[inline(always)]
pub(crate) fn current_algo() -> u8 {
    match CURRENT_ALGO.load(Ordering::Relaxed) {
        ALGO_AUTO => resolve_auto(),
        algo => algo,
    }
}

#[cold]
#[inline(never)]
fn resolve_auto() -> u8 {
    let best = best_algo();
    // Keep a choice `set_algorithm` made in the meantime.
    CURRENT_ALGO
        .compare_exchange(ALGO_AUTO, best, Ordering::Relaxed, Ordering::Relaxed)
        .map_or_else(|chosen| chosen, |_| best)
}

/// The fastest algorithm this CPU supports.
pub(crate) fn best_algo() -> u8 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_bitalg() {
            return ALGO_AVX512;
        }
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("popcnt") {
            return ALGO_AVX2;
        }
        if is_x86_feature_detected!("sse4.1") && is_x86_feature_detected!("popcnt") {
            return ALGO_SSE41;
        }
    }
    #[cfg(target_arch = "aarch64")]
    return ALGO_NEON;
    #[cfg(not(target_arch = "aarch64"))]
    ALGO_NATIVE
}

pub(crate) type BytesKernel = fn(&[u8], &[u8], i64) -> u64;

#[inline]
fn hamming_distance_bytes_native_16(a: &[u8], b: &[u8], max_dist: i64) -> u64 {
    native::hamming_distance_bytes_native_16(a, b, max_dist)
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx512_bitalg() -> bool {
    is_x86_feature_detected!("avx512bw")
        && is_x86_feature_detected!("avx512bitalg")
        && is_x86_feature_detected!("popcnt")
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn hamming_distance_bytes_avx512(a: &[u8], b: &[u8], max_dist: i64) -> u64 {
    unsafe { x86_simd::hamming_distance_bytes_avx512(a, b, max_dist) }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn hamming_distance_bytes_avx2(a: &[u8], b: &[u8], max_dist: i64) -> u64 {
    unsafe { x86_simd::hamming_distance_bytes_avx2(a, b, max_dist) }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn hamming_distance_bytes_sse(a: &[u8], b: &[u8], max_dist: i64) -> u64 {
    unsafe { x86_simd::hamming_distance_bytes_sse(a, b, max_dist) }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn hamming_distance_bytes_neon(a: &[u8], b: &[u8], max_dist: i64) -> u64 {
    // LLVM vectorizes the native loop, which is at least as good for a few
    // vectors.
    if a.len() <= 64 {
        native::hamming_distance_bytes_native(a, b, max_dist)
    } else {
        neon_block::long_distance(a, b, max_dist)
    }
}

/// Resolve the byte-distance backend once for callers that perform many
/// comparisons with the same algorithm selection.
#[inline]
fn select_bytes_kernel_for_algo(algo: u8) -> BytesKernel {
    match algo {
        ALGO_CLASSIC => classic::hamming_distance_bytes_classic,

        #[cfg(target_arch = "x86_64")]
        ALGO_AVX512 => {
            if has_avx512_bitalg() {
                hamming_distance_bytes_avx512
            } else if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("popcnt") {
                hamming_distance_bytes_avx2
            } else {
                native::hamming_distance_bytes_native
            }
        }

        #[cfg(target_arch = "x86_64")]
        ALGO_AVX2 => {
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("popcnt") {
                hamming_distance_bytes_avx2
            } else {
                native::hamming_distance_bytes_native
            }
        }

        #[cfg(target_arch = "x86_64")]
        ALGO_SSE41 => {
            if is_x86_feature_detected!("sse4.1") && is_x86_feature_detected!("popcnt") {
                hamming_distance_bytes_sse
            } else {
                native::hamming_distance_bytes_native
            }
        }

        #[cfg(target_arch = "aarch64")]
        ALGO_NEON => hamming_distance_bytes_neon,

        _ => native::hamming_distance_bytes_native,
    }
}

#[inline]
pub(crate) fn select_bytes_kernel_for_width(width: usize) -> BytesKernel {
    let algo = current_algo();
    #[cfg(target_arch = "aarch64")]
    let native = matches!(algo, ALGO_NATIVE | ALGO_NEON);
    #[cfg(not(target_arch = "aarch64"))]
    let native = algo == ALGO_NATIVE;
    if native && width == 16 {
        return hamming_distance_bytes_native_16;
    }
    select_bytes_kernel_for_algo(algo)
}

/// Dispatch to the byte distance implementation selected by `CURRENT_ALGO`.
///
/// Callers validate equal lengths before reaching this layer. `max_dist < 0`
/// means "compute the full distance"; otherwise implementations may return the
/// `u64::MAX` sentinel as soon as they know the distance exceeds the cutoff.
#[inline(always)]
pub(crate) fn hamming_distance_bytes_dispatch(a: &[u8], b: &[u8], max_dist: i64) -> u64 {
    let algo = current_algo();

    match algo {
        ALGO_CLASSIC => classic::hamming_distance_bytes_classic(a, b, max_dist),

        #[cfg(target_arch = "x86_64")]
        ALGO_AVX512 => {
            // A requested SIMD path is only used when the running CPU supports
            // it. Fallbacks preserve behavior on wheels built for many CPUs.
            if has_avx512_bitalg() {
                unsafe { x86_simd::hamming_distance_bytes_avx512(a, b, max_dist) }
            } else if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("popcnt") {
                unsafe { x86_simd::hamming_distance_bytes_avx2(a, b, max_dist) }
            } else {
                native::hamming_distance_bytes_native(a, b, max_dist)
            }
        }

        #[cfg(target_arch = "x86_64")]
        ALGO_AVX2 => {
            // AVX2 byte distance uses a nibble popcount shuffle table; if AVX2
            // is unavailable, native scalar popcount is the safe fallback.
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("popcnt") {
                unsafe { x86_simd::hamming_distance_bytes_avx2(a, b, max_dist) }
            } else {
                native::hamming_distance_bytes_native(a, b, max_dist)
            }
        }

        #[cfg(target_arch = "x86_64")]
        ALGO_SSE41 => {
            // SSE path also requires POPCNT for its reduction helpers.
            if is_x86_feature_detected!("sse4.1") && is_x86_feature_detected!("popcnt") {
                unsafe { x86_simd::hamming_distance_bytes_sse(a, b, max_dist) }
            } else {
                native::hamming_distance_bytes_native(a, b, max_dist)
            }
        }

        #[cfg(target_arch = "aarch64")]
        ALGO_NEON => hamming_distance_bytes_neon(a, b, max_dist),

        _ => native::hamming_distance_bytes_native(a, b, max_dist),
    }
}

/// Dispatch to the hex-string distance implementation selected by
/// `CURRENT_ALGO`.
///
/// The public APIs check length and empty inputs first. SIMD string paths parse
/// ASCII hex and count nibble differences in vector batches; scalar fallback
/// uses `HEX_LOOKUP` + `LOOKUP` and reports invalid hex characters.
#[inline(always)]
pub(crate) fn hamming_distance_string_dispatch(a: &[u8], b: &[u8]) -> Result<u64, &'static str> {
    #[cfg(target_arch = "x86_64")]
    {
        let algo = current_algo();
        // Try widest vectors first. `ALGO_NATIVE` acts as auto-dispatch for
        // hex strings because vectorized parsing is usually the main win.
        if (algo == ALGO_AVX512 || algo == ALGO_NATIVE) && has_avx512_bitalg() {
            if is_x86_feature_detected!("avx512vbmi") {
                return unsafe { x86_simd::hamming_distance_string_avx512_vbmi(a, b) };
            }
            return unsafe { x86_simd::hamming_distance_string_avx512(a, b) };
        }
        if (algo == ALGO_AVX512 || algo == ALGO_AVX2 || algo == ALGO_NATIVE)
            && is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("popcnt")
        {
            return unsafe { x86_simd::hamming_distance_string_avx2(a, b) };
        }
        if (algo == ALGO_AVX512 || algo == ALGO_AVX2 || algo == ALGO_SSE41 || algo == ALGO_NATIVE)
            && is_x86_feature_detected!("sse4.1")
            && is_x86_feature_detected!("popcnt")
        {
            return unsafe { x86_simd::hamming_distance_string_sse(a, b) };
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        let algo = current_algo();
        // NEON parses 16 hex chars per table lookup and counts the nibble XOR
        // directly, validating once per call.
        if algo == ALGO_NEON || algo == ALGO_NATIVE {
            return unsafe { neon_simd::hamming_distance_string_neon_lut(a, b) };
        }
    }

    classic::hamming_distance_string_classic(a, b)
}

/// Validate the entire input even if the prefix already exceeds `max_dist`.
///
/// Returns `Ok(u64::MAX)` when the distance exceeds the cutoff. That sentinel
/// is internal: public "within distance" APIs translate it into `false`.
#[inline(always)]
#[cfg(any(feature = "python", test))]
pub(crate) fn hamming_distance_string_dispatch_with_max(
    a: &[u8],
    b: &[u8],
    max_dist: u64,
) -> Result<u64, &'static str> {
    let distance = if a.len() >= 128 && max_dist < 128 && hex::has_fast_validator() {
        // A tight limit usually fails within the first 64 digits. The rest
        // still needs validation, but not XOR, popcount or reduction.
        let prefix = hamming_distance_string_dispatch(&a[..64], &b[..64])?;
        if prefix > max_dist {
            hex::validate_pair(&a[64..], &b[64..])?;
            return Ok(u64::MAX);
        }
        prefix + hamming_distance_string_dispatch(&a[64..], &b[64..])?
    } else {
        hamming_distance_string_dispatch(a, b)?
    };
    Ok(if distance > max_dist {
        u64::MAX
    } else {
        distance
    })
}
