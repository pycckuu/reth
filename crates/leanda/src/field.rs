//! Arithmetic in the base field `K = GF(2^64)` and its cubic extension.

use crate::SYMBOL_BYTES;
use core::ops::{Add, Mul};

#[cfg(all(target_arch = "aarch64", target_endian = "little", target_feature = "aes"))]
use core::arch::aarch64::vmull_p64;

#[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq"))]
use core::arch::x86_64::{
    _mm_clmulepi64_si128, _mm_cvtsi128_si64, _mm_cvtsi64_si128, _mm_unpackhi_epi64,
};

/// Element `c0 + c1 * Y + c2 * Y^2` of the extension field `K[Y]/(Y^3 + Y + 1)` over
/// `K = GF(2^64)`.
///
/// Every triple of limbs, and so every 24-byte string, is a valid element.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FieldElement {
    /// Constant coefficient.
    pub c0: u64,
    /// Coefficient of `Y`.
    pub c1: u64,
    /// Coefficient of `Y^2`.
    pub c2: u64,
}

impl FieldElement {
    /// Returns the base field element `i` embedded in the extension, with `c1 = c2 = 0`.
    pub const fn from_index(i: u64) -> Self {
        Self { c0: i, c1: 0, c2: 0 }
    }

    /// Decodes a symbol: `c0`, `c1`, then `c2`, each 8 bytes little-endian.
    pub const fn from_bytes(bytes: [u8; SYMBOL_BYTES]) -> Self {
        let (limbs, _) = bytes.as_chunks::<8>();
        Self {
            c0: u64::from_le_bytes(limbs[0]),
            c1: u64::from_le_bytes(limbs[1]),
            c2: u64::from_le_bytes(limbs[2]),
        }
    }

    /// Encodes the element as a symbol, the inverse of [`Self::from_bytes`].
    pub const fn to_bytes(self) -> [u8; SYMBOL_BYTES] {
        let mut bytes = [0; SYMBOL_BYTES];
        let (limbs, _) = bytes.as_chunks_mut::<8>();
        limbs[0] = self.c0.to_le_bytes();
        limbs[1] = self.c1.to_le_bytes();
        limbs[2] = self.c2.to_le_bytes();
        bytes
    }

    /// Multiplies all limbs by the base field element `k`.
    pub fn scale(self, k: u64) -> Self {
        Self { c0: k_mul(self.c0, k), c1: k_mul(self.c1, k), c2: k_mul(self.c2, k) }
    }

    /// Returns `self * self`.
    pub fn square(self) -> Self {
        // In characteristic 2, the square is `c0^2 + c1^2 * Y^2 + c2^2 * Y^4`, and
        // `Y^4 = Y^2 + Y`.
        let c2_squared = k_mul(self.c2, self.c2);
        Self {
            c0: k_mul(self.c0, self.c0),
            c1: c2_squared,
            c2: k_mul(self.c1, self.c1) ^ c2_squared,
        }
    }
}

impl Add for FieldElement {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        Self { c0: self.c0 ^ rhs.c0, c1: self.c1 ^ rhs.c1, c2: self.c2 ^ rhs.c2 }
    }
}

impl Mul for FieldElement {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self {
        // `d1`, `d2` and `d3` are the coefficients of `Y`, `Y^2` and `Y^3` in the product before
        // reduction. Those of `1` and `Y^4` are `m0` and `m2`.
        let m0 = k_mul(self.c0, rhs.c0);
        let m1 = k_mul(self.c1, rhs.c1);
        let m2 = k_mul(self.c2, rhs.c2);
        let d1 = k_mul(self.c0 ^ self.c1, rhs.c0 ^ rhs.c1) ^ m0 ^ m1;
        let d2 = k_mul(self.c0 ^ self.c2, rhs.c0 ^ rhs.c2) ^ m0 ^ m1 ^ m2;
        let d3 = k_mul(self.c1 ^ self.c2, rhs.c1 ^ rhs.c2) ^ m1 ^ m2;
        // `Y^3 = Y + 1` and `Y^4 = Y^2 + Y`.
        Self { c0: m0 ^ d3, c1: d1 ^ d3 ^ m2, c2: d2 ^ m2 }
    }
}

/// Multiplies `a` and `b` in `K = GF(2)[t]/(t^64 + t^4 + t^3 + t + 1)`, where bit `i` of an
/// element is the coefficient of `t^i`.
#[inline]
pub fn k_mul(a: u64, b: u64) -> u64 {
    let (low, high) = clmul(a, b);
    reduce(low, high)
}

/// Returns the inverse of `a` in `K`, computed as `a^(2^64 - 2)`, or `None` when `a` is zero.
pub fn k_inv(a: u64) -> Option<u64> {
    if a == 0 {
        return None;
    }
    // `2^64 - 2 = 2 + 4 + ... + 2^63`, so the inverse is `a^2 * a^4 * ... * a^(2^63)`.
    let mut power = a;
    let mut inverse = 1;
    for _ in 1..64 {
        power = k_mul(power, power);
        inverse = k_mul(inverse, power);
    }
    Some(inverse)
}

/// Reduces `low + high * t^64`, with `t^64 = t^4 + t^3 + t + 1`.
const fn reduce(low: u64, high: u64) -> u64 {
    // The shifts below push up to 4 bits of `high` past bit 63. They fold back the same way.
    let high = high ^ (high >> 63) ^ (high >> 61) ^ (high >> 60);
    low ^ high ^ (high << 1) ^ (high << 3) ^ (high << 4)
}

/// Returns the `(low, high)` halves of the carry-less product of `a` and `b`.
#[inline]
fn clmul(a: u64, b: u64) -> (u64, u64) {
    cfg_select! {
        // On big-endian targets, `vmull_p64` returns the product with its bytes reversed.
        all(target_arch = "aarch64", target_endian = "little", target_feature = "aes") => {
            // SAFETY: the `aes` cfg of this arm enables this intrinsic.
            let product = unsafe { vmull_p64(a, b) };
            (product as u64, (product >> 64) as u64)
        }
        all(target_arch = "x86_64", target_feature = "pclmulqdq") => {
            // SAFETY: the `pclmulqdq` cfg of this arm implies SSE2.
            let a = unsafe { _mm_cvtsi64_si128(a.cast_signed()) };
            // SAFETY: the `pclmulqdq` cfg of this arm implies SSE2.
            let b = unsafe { _mm_cvtsi64_si128(b.cast_signed()) };
            // SAFETY: the `pclmulqdq` cfg of this arm enables this intrinsic.
            let product = unsafe { _mm_clmulepi64_si128::<0>(a, b) };
            // SAFETY: the `pclmulqdq` cfg of this arm implies SSE2.
            let upper = unsafe { _mm_unpackhi_epi64(product, product) };
            // SAFETY: the `pclmulqdq` cfg of this arm implies SSE2.
            let low = unsafe { _mm_cvtsi128_si64(product) };
            // SAFETY: the `pclmulqdq` cfg of this arm implies SSE2.
            let high = unsafe { _mm_cvtsi128_si64(upper) };
            (low.cast_unsigned(), high.cast_unsigned())
        }
        _ => clmul_portable(a, b),
    }
}

/// [`clmul`] computed with integer multiplications.
#[cfg(any(
    test,
    not(any(
        all(target_arch = "aarch64", target_endian = "little", target_feature = "aes"),
        all(target_arch = "x86_64", target_feature = "pclmulqdq")
    ))
))]
#[inline]
fn clmul_portable(a: u64, b: u64) -> (u64, u64) {
    const MASK: u64 = 0x1111_1111_1111_1111;

    let clmul_low = |a: u64, b: u64| {
        let mut low = 0;
        for class in 0..4 {
            // The bits of a masked operand are 4 apart, so each column of a product, also 4 apart,
            // sums at most 16 ones. A sum of up to 15 stays below the next column. Only the columns
            // at bits 60 to 63 can reach 16, and that carry leaves the word.
            let mut sum = 0;
            for i in 0..4 {
                sum ^= (a & (MASK << i)).wrapping_mul(b & (MASK << ((class + 4 - i) % 4)));
            }
            low |= sum & (MASK << class);
        }
        low
    };
    // Reversing both operands reverses the 127-bit product, so its top bits come out at the bottom.
    let high = clmul_low(a.reverse_bits(), b.reverse_bits()).reverse_bits() >> 1;
    (clmul_low(a, b), high)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloy_primitives::hex;
    use serde_json::Value;

    /// The modulus `t^64 + t^4 + t^3 + t + 1` of the base field.
    const MODULUS: u128 = (1 << 64) | 0x1B;

    /// The extension generator `Y`.
    const Y: FieldElement = FieldElement { c0: 0, c1: 1, c2: 0 };

    fn vectors(key: &str) -> Value {
        let mut all =
            serde_json::from_str::<Value>(include_str!("../testdata/field.json")).unwrap();
        all[key].take()
    }

    fn base(value: &Value) -> u64 {
        value.as_str().unwrap().parse().unwrap()
    }

    fn element(value: &Value) -> FieldElement {
        FieldElement::from_bytes(hex::decode_to_array(value.as_str().unwrap()).unwrap())
    }

    /// Multiplies in `K` one bit at a time.
    fn k_mul_reference(a: u64, b: u64) -> u64 {
        let mut product = 0u128;
        for i in 0..64 {
            if (b >> i) & 1 == 1 {
                product ^= u128::from(a) << i;
            }
        }
        // Clear the high bits from the top down, since `t^64 = t^4 + t^3 + t + 1`.
        for i in (64..128).rev() {
            if (product >> i) & 1 == 1 {
                product ^= MODULUS << (i - 64);
            }
        }
        // Bits 64 and up are clear, so the cast keeps every bit.
        product as u64
    }

    fn assert_matches_reference(a: u64, b: u64) {
        let expected = k_mul_reference(a, b);
        assert_eq!(k_mul(a, b), expected, "{a:#x} {b:#x}");
        let (low, high) = clmul_portable(a, b);
        assert_eq!(reduce(low, high), expected, "{a:#x} {b:#x}");
        assert_eq!(clmul(a, b), (low, high), "{a:#x} {b:#x}");
    }

    #[test]
    fn base_mul_vectors() {
        let rows = vectors("base_mul");
        let rows = rows.as_array().unwrap();
        assert_eq!(rows.len(), 100);
        for row in rows {
            assert_eq!(k_mul(base(&row[0]), base(&row[1])), base(&row[2]), "{row}");
        }
    }

    #[test]
    fn base_inv_vectors() {
        let rows = vectors("base_inv");
        let rows = rows.as_array().unwrap();
        assert_eq!(rows.len(), 36);
        for row in rows {
            let (a, inverse) = (base(&row[0]), base(&row[1]));
            assert_eq!(k_inv(a), Some(inverse), "{row}");
            assert_eq!(k_mul(a, inverse), 1, "{row}");
        }
    }

    #[test]
    fn inverse_times_value_is_one() {
        assert_eq!(k_inv(0), None);
        let rows = vectors("base_mul");
        let operands =
            rows.as_array().unwrap().iter().flat_map(|row| [base(&row[0]), base(&row[1])]);
        for a in operands.chain([1, 2, 0x1B, 1 << 63, u64::MAX]).filter(|&a| a != 0) {
            assert_eq!(k_mul(a, k_inv(a).unwrap()), 1, "{a}");
        }
    }

    #[test]
    fn ext_mul_vectors() {
        let rows = vectors("ext_mul");
        let rows = rows.as_array().unwrap();
        assert_eq!(rows.len(), 100);
        for row in rows {
            let product = element(&row[0]) * element(&row[1]);
            assert_eq!(product, element(&row[2]), "{row}");
            let expected = hex::decode_to_array(row[2].as_str().unwrap()).unwrap();
            assert_eq!(product.to_bytes(), expected, "{row}");
        }
    }

    #[test]
    fn add_is_limbwise_xor() {
        let x = FieldElement { c0: 0b1100, c1: 0b1010, c2: 0b0011 };
        let y = FieldElement { c0: 0b1010, c1: 0b0110, c2: 0b1001 };
        assert_eq!(x + y, FieldElement { c0: 0b0110, c1: 0b1100, c2: 0b1010 });
    }

    #[test]
    fn bytes_are_little_endian_limbs() {
        let bytes = core::array::from_fn(|i| i as u8 + 1);
        let element = FieldElement::from_bytes(bytes);
        let expected = FieldElement {
            c0: 0x0807_0605_0403_0201,
            c1: 0x100f_0e0d_0c0b_0a09,
            c2: 0x1817_1615_1413_1211,
        };
        assert_eq!(element, expected);
        assert_eq!(element.to_bytes(), bytes);
    }

    #[test]
    fn y_cubed() {
        assert_eq!(Y * Y * Y, Y + FieldElement::from_index(1));
    }

    #[test]
    fn square_matches_mul() {
        let rows = vectors("ext_mul");
        for row in rows.as_array().unwrap() {
            let x = element(&row[0]);
            assert_eq!(x.square(), x * x, "{row}");
        }
    }

    #[test]
    fn distributivity() {
        let rows = vectors("base_mul");
        for pair in rows.as_array().unwrap().windows(2) {
            let (a, b, c) = (base(&pair[0][0]), base(&pair[0][1]), base(&pair[1][1]));
            assert_eq!(k_mul(a, b ^ c), k_mul(a, b) ^ k_mul(a, c), "{a} {b} {c}");
        }
        let rows = vectors("ext_mul");
        for pair in rows.as_array().unwrap().windows(2) {
            let (x, y, z) = (element(&pair[0][0]), element(&pair[0][1]), element(&pair[1][1]));
            assert_eq!(x * (y + z), x * y + x * z, "{x:?} {y:?} {z:?}");
        }
    }

    #[test]
    fn scale_matches_from_index() {
        let rows = vectors("ext_mul");
        for row in rows.as_array().unwrap() {
            let (x, k) = (element(&row[0]), element(&row[1]).c0);
            assert_eq!(x.scale(k), x * FieldElement::from_index(k), "{row}");
        }
    }

    #[test]
    fn k_mul_matches_reference_on_edges() {
        let edges = [0, 1, 0x1B, 1 << 60, 1 << 61, 1 << 62, 1 << 63, u64::MAX];
        for a in edges {
            for b in edges {
                assert_matches_reference(a, b);
            }
        }
    }

    #[test]
    fn k_mul_matches_reference_on_single_bits() {
        for i in 0..64 {
            for j in 0..64 {
                assert_matches_reference(1 << i, 1 << j);
            }
        }
    }

    #[test]
    fn k_mul_matches_reference_on_random_pairs() {
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for _ in 0..10_000 {
            assert_matches_reference(next(), next());
        }
    }

    /// `t^64` reduces to `0x1B`. A product has degree at most 126, so it never sets bit 63 of
    /// `high`, and only a direct call reaches that bit.
    #[test]
    fn reduce_matches_reference() {
        for i in 0..64 {
            assert_eq!(reduce(0, 1 << i), k_mul_reference(1 << i, 0x1B), "{i}");
        }
    }
}
