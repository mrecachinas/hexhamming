use crate::HEX_LOOKUP;

/// Whether [`validate_pair`] is faster than computing the distance, which
/// validates as well. Only NEON and AVX2 are: the AVX-512 distance kernel
/// outruns an AVX2 validator, and SSE and scalar hosts have none.
#[cfg(any(feature = "python", test))]
#[inline]
pub(crate) fn has_fast_validator() -> bool {
    match crate::current_algo() {
        #[cfg(target_arch = "aarch64")]
        crate::ALGO_NATIVE | crate::ALGO_NEON => true,
        #[cfg(target_arch = "x86_64")]
        crate::ALGO_AVX2 => is_x86_feature_detected!("avx2"),
        #[cfg(target_arch = "x86_64")]
        crate::ALGO_NATIVE => is_x86_feature_detected!("avx2") && !crate::has_avx512_bitalg(),
        _ => false,
    }
}

/// Check that both strings, of equal length and at least 32 characters, are
/// valid hex. Call only if [`has_fast_validator`].
#[cfg(any(feature = "python", test))]
#[inline]
pub(crate) fn validate_pair(a: &[u8], b: &[u8]) -> Result<(), &'static str> {
    assert!(a.len() == b.len() && a.len() >= 32);
    #[cfg(target_arch = "aarch64")]
    let valid = unsafe { crate::neon_simd::is_valid_pair(a, b) };
    // SAFETY: AVX2 support is detected by the first operand.
    #[cfg(target_arch = "x86_64")]
    let valid =
        is_x86_feature_detected!("avx2") && unsafe { crate::x86_simd::is_valid_pair_avx2(a, b) };
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let valid = a.iter().chain(b).all(u8::is_ascii_hexdigit);
    if valid {
        Ok(())
    } else {
        Err("hex string contains invalid char")
    }
}

/// Branchless hex character to nibble conversion using lookup table
/// Returns 0xFF for invalid characters
#[inline(always)]
pub(crate) fn hex_char_to_nibble(c: u8) -> u8 {
    // SAFETY: c is u8, so always in bounds of 256-element table
    unsafe { *HEX_LOOKUP.get_unchecked(c as usize) }
}

/// Convert a hex character to its numeric value (0-15)
/// Returns None if the character is not a valid hex digit
#[inline(always)]
#[allow(dead_code)]
pub(crate) fn hex_char_to_val(c: u8) -> Option<u8> {
    let val = hex_char_to_nibble(c);
    if val == 0xFF {
        None
    } else {
        Some(val)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nibble_digits() {
        for (i, c) in b"0123456789".iter().enumerate() {
            assert_eq!(hex_char_to_nibble(*c), i as u8);
        }
    }

    #[test]
    fn nibble_upper() {
        for (i, c) in b"ABCDEF".iter().enumerate() {
            assert_eq!(hex_char_to_nibble(*c), 10 + i as u8);
        }
    }

    #[test]
    fn nibble_lower() {
        for (i, c) in b"abcdef".iter().enumerate() {
            assert_eq!(hex_char_to_nibble(*c), 10 + i as u8);
        }
    }

    #[test]
    fn nibble_invalid() {
        assert_eq!(hex_char_to_nibble(b'g'), 0xFF);
        assert_eq!(hex_char_to_nibble(b'z'), 0xFF);
        assert_eq!(hex_char_to_nibble(b'@'), 0xFF);
        assert_eq!(hex_char_to_nibble(b' '), 0xFF);
        assert_eq!(hex_char_to_nibble(b'/'), 0xFF);
        assert_eq!(hex_char_to_nibble(b':'), 0xFF); // just past '9'
        assert_eq!(hex_char_to_nibble(b'G'), 0xFF); // just past 'F'
    }

    #[test]
    fn hex_val_valid() {
        assert_eq!(hex_char_to_val(b'0'), Some(0));
        assert_eq!(hex_char_to_val(b'f'), Some(15));
        assert_eq!(hex_char_to_val(b'A'), Some(10));
    }

    #[test]
    fn hex_val_invalid() {
        assert_eq!(hex_char_to_val(b'z'), None);
        assert_eq!(hex_char_to_val(b' '), None);
    }
}
