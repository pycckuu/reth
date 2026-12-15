//! Arithmetic in the base field `K = GF(2^64)` and its quadratic extension.

use crate::SYMBOL_BYTES;
use core::ops::{Add, Mul};

/// The modulus `t^64 + t^4 + t^3 + t + 1` of the base field.
const MODULUS: u128 = (1 << 64) | 0x1B;

/// The base field element `t`.
const T: u64 = 2;

/// Element `c0 + c1 * Y` of the extension field `K[Y]/(Y^2 + tY + 1)` over `K = GF(2^64)`.
///
/// Every pair of limbs, and so every 16-byte string, is a valid element.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FieldElement {
    /// Constant coefficient.
    pub c0: u64,
    /// Coefficient of `Y`.
    pub c1: u64,
}

impl FieldElement {
    /// Returns the base field element `i` embedded in the extension, with `c1 = 0`.
    pub const fn from_index(i: u64) -> Self {
        Self { c0: i, c1: 0 }
    }

    /// Decodes a symbol: `c0` little-endian in bytes `0..8`, then `c1` little-endian in `8..16`.
    pub const fn from_bytes(bytes: [u8; SYMBOL_BYTES]) -> Self {
        let (low, high) = bytes.split_at(8);
        let mut c0 = [0; 8];
        let mut c1 = [0; 8];
        c0.copy_from_slice(low);
        c1.copy_from_slice(high);
        Self { c0: u64::from_le_bytes(c0), c1: u64::from_le_bytes(c1) }
    }

    /// Encodes the element as a symbol, the inverse of [`Self::from_bytes`].
    pub const fn to_bytes(self) -> [u8; SYMBOL_BYTES] {
        let mut bytes = [0; SYMBOL_BYTES];
        let (low, high) = bytes.split_at_mut(8);
        low.copy_from_slice(&self.c0.to_le_bytes());
        high.copy_from_slice(&self.c1.to_le_bytes());
        bytes
    }

    /// Multiplies both limbs by the base field element `k`.
    pub fn scale(self, k: u64) -> Self {
        Self { c0: k_mul(self.c0, k), c1: k_mul(self.c1, k) }
    }

    /// Returns `self * self`.
    pub fn square(self) -> Self {
        // In characteristic 2, `(c0 + c1 * Y)^2 = c0^2 + c1^2 * (tY + 1)`.
        let c0_squared = k_mul(self.c0, self.c0);
        let c1_squared = k_mul(self.c1, self.c1);
        Self { c0: c0_squared ^ c1_squared, c1: k_mul(T, c1_squared) }
    }
}

impl Add for FieldElement {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        Self { c0: self.c0 ^ rhs.c0, c1: self.c1 ^ rhs.c1 }
    }
}

impl Mul for FieldElement {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self {
        let low = k_mul(self.c0, rhs.c0);
        let high = k_mul(self.c1, rhs.c1);
        let cross = k_mul(self.c0 ^ self.c1, rhs.c0 ^ rhs.c1);
        // `Y^2 = tY + 1`.
        Self { c0: low ^ high, c1: cross ^ low ^ high ^ k_mul(T, high) }
    }
}

/// Multiplies `a` and `b` in `K = GF(2)[t]/(t^64 + t^4 + t^3 + t + 1)`, where bit `i` of an
/// element is the coefficient of `t^i`.
pub fn k_mul(a: u64, b: u64) -> u64 {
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

#[cfg(test)]
mod tests {
    use super::*;
    use alloy_primitives::hex;
    use serde_json::Value;

    /// The extension generator `Y`.
    const Y: FieldElement = FieldElement { c0: 0, c1: 1 };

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
        assert_eq!(rows.len(), 65);
        for row in rows {
            let product = element(&row[0]) * element(&row[1]);
            assert_eq!(product, element(&row[2]), "{row}");
            let expected = hex::decode_to_array(row[2].as_str().unwrap()).unwrap();
            assert_eq!(product.to_bytes(), expected, "{row}");
        }
    }

    #[test]
    fn add_is_limbwise_xor() {
        let x = FieldElement { c0: 0b1100, c1: 0b1010 };
        let y = FieldElement { c0: 0b1010, c1: 0b0110 };
        assert_eq!(x + y, FieldElement { c0: 0b0110, c1: 0b1100 });
    }

    #[test]
    fn bytes_are_little_endian_limbs() {
        let bytes = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        let element = FieldElement::from_bytes(bytes);
        assert_eq!(element, FieldElement { c0: 0x0807_0605_0403_0201, c1: 0x100f_0e0d_0c0b_0a09 });
        assert_eq!(element.to_bytes(), bytes);
    }

    #[test]
    fn y_squared() {
        let expected = FieldElement { c0: 1, c1: 2 };
        assert_eq!(Y * Y, expected);
        assert_eq!(Y.square(), expected);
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
}
