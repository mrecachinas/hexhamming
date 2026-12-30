//! Test inputs next to unreadable memory.
//!
//! Kernels mask off the bytes they read beyond a record, so reading outside of the
//! input gives the right result all the same. With an unreadable page there, it ends
//! the test process with SIGSEGV or SIGBUS. To see in which test, run
//! `cargo test --no-default-features -- --test-threads=1`.

use crate::block::tests::{distance, pseudo_random};
use crate::classic::hamming_distance_string_classic;
use crate::{select_bytes_kernel_for_algo, ALGO_CLASSIC, ALGO_NATIVE};

/// Two copies of `bytes`: one right after an unreadable page, and one right before.
#[cfg(all(unix, not(miri)))]
pub(crate) fn guarded(bytes: &[u8]) -> [mapped::Guarded; 2] {
    [false, true].map(|at_end| mapped::Guarded::new(bytes, at_end))
}

/// A copy of `bytes`. Miri finds reads outside of it by itself, and Windows runs the
/// same kernels as other systems.
#[cfg(any(not(unix), miri))]
pub(crate) fn guarded(bytes: &[u8]) -> [Vec<u8>; 1] {
    [bytes.to_vec()]
}

#[cfg(all(unix, not(miri)))]
mod mapped {
    use std::ops::Deref;
    use std::ptr;

    /// Bytes at one end of their own pages, which are between two unreadable ones.
    pub(crate) struct Guarded {
        bytes: *const [u8],
        mapping: *mut libc::c_void,
        size: usize,
    }

    impl Guarded {
        pub(super) fn new(bytes: &[u8], at_end: bool) -> Self {
            // SAFETY: the copy goes to the pages between the first and the last,
            // which are writable and have room for it.
            unsafe {
                let page = libc::sysconf(libc::_SC_PAGESIZE) as usize;
                let room = bytes.len().next_multiple_of(page).max(page);
                let size = page + room + page;
                let flags = libc::MAP_PRIVATE | libc::MAP_ANON;
                let mapping = libc::mmap(ptr::null_mut(), size, libc::PROT_NONE, flags, -1, 0);
                assert_ne!(mapping, libc::MAP_FAILED);
                let usable = mapping.byte_add(page);
                let access = libc::PROT_READ | libc::PROT_WRITE;
                assert_eq!(libc::mprotect(usable, room, access), 0);

                let offset = if at_end { room - bytes.len() } else { 0 };
                let copy = usable.cast::<u8>().add(offset);
                copy.copy_from_nonoverlapping(bytes.as_ptr(), bytes.len());
                Self {
                    bytes: ptr::slice_from_raw_parts(copy, bytes.len()),
                    mapping,
                    size,
                }
            }
        }
    }

    impl Deref for Guarded {
        type Target = [u8];

        fn deref(&self) -> &[u8] {
            // SAFETY: they are initialized, and stay mapped until `drop`.
            unsafe { &*self.bytes }
        }
    }

    impl Drop for Guarded {
        fn drop(&mut self) {
            // SAFETY: nothing borrows from the mapping any more.
            unsafe { libc::munmap(self.mapping, self.size) };
        }
    }
}

/// Up to the longest batch of any kernel (2,048), and then every tail.
const LENGTHS: std::ops::RangeInclusive<usize> = 0..=2112;

#[test]
fn byte_kernels_stay_in_bounds() {
    // Where the CPU lacks one of these, another takes its place.
    let kernels = [
        ALGO_CLASSIC,
        ALGO_NATIVE,
        #[cfg(target_arch = "aarch64")]
        crate::ALGO_NEON,
        #[cfg(target_arch = "x86_64")]
        crate::ALGO_SSE41,
        #[cfg(target_arch = "x86_64")]
        crate::ALGO_AVX2,
        #[cfg(target_arch = "x86_64")]
        crate::ALGO_AVX512,
    ]
    .map(|algo| (algo, select_bytes_kernel_for_algo(algo)));

    for len in LENGTHS {
        let (a, b) = (pseudo_random(len, 1), pseudo_random(len, 2));
        let want = distance(&a, &b);
        for (a, b) in guarded(&a).iter().zip(&guarded(&b)) {
            for (algo, kernel) in kernels {
                for max_dist in [-1, 0, want as i64 - 1, want as i64] {
                    let within = max_dist < 0 || want <= max_dist as u64;
                    assert_eq!(
                        kernel(a, b, max_dist),
                        if within { want } else { u64::MAX },
                        "algo={algo} len={len} max_dist={max_dist}"
                    );
                }
            }
        }
    }
}

#[test]
fn hex_kernels_stay_in_bounds() {
    type Kernel = unsafe fn(&[u8], &[u8]) -> Result<u64, &'static str>;
    let mut kernels: Vec<(&str, Kernel)> = vec![("classic", hamming_distance_string_classic)];
    let has_validator;
    #[cfg(target_arch = "aarch64")]
    {
        use crate::neon_simd::*;
        kernels.push(("neon", hamming_distance_string_neon));
        kernels.push(("neon_pack", hamming_distance_string_neon_pack));
        kernels.push(("neon_lut", hamming_distance_string_neon_lut));
        has_validator = true;
    }
    #[cfg(target_arch = "x86_64")]
    {
        use crate::x86_simd::*;
        let has_popcnt = is_x86_feature_detected!("popcnt");
        if has_popcnt && is_x86_feature_detected!("sse4.1") {
            kernels.push(("sse4.1", hamming_distance_string_sse));
        }
        if has_popcnt && is_x86_feature_detected!("avx2") {
            kernels.push(("avx2", hamming_distance_string_avx2));
        }
        if crate::has_avx512_bitalg() {
            kernels.push(("avx512", hamming_distance_string_avx512));
            if is_x86_feature_detected!("avx512vbmi") {
                kernels.push(("avx512_vbmi", hamming_distance_string_avx512_vbmi));
            }
        }
        has_validator = is_x86_feature_detected!("avx2");
    }

    let digits = |len, seed| -> Vec<u8> {
        let digit = |byte| b"0123456789abcdefABCDEF"[usize::from(byte) % 22];
        pseudo_random(len, seed).into_iter().map(digit).collect()
    };
    let value = |digit: &u8| char::from(*digit).to_digit(16).unwrap();
    for len in LENGTHS {
        let (a, b) = (digits(len, 1), digits(len, 2));
        let bits = |(x, y)| u64::from((value(x) ^ value(y)).count_ones());
        let want = a.iter().zip(&b).map(bits).sum();
        for (a, b) in guarded(&a).iter().zip(&guarded(&b)) {
            for (name, kernel) in &kernels {
                // SAFETY: the CPU supports those in the list.
                assert_eq!(unsafe { kernel(a, b) }, Ok(want), "{name} len={len}");
            }
            if has_validator && len >= 32 {
                assert_eq!(crate::hex::validate_pair(a, b), Ok(()), "len={len}");
            }
        }
    }
}
