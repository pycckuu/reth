//! Systematic rate-1/2 Reed-Solomon extension of a blob.
//!
//! Symbol `i` of an extended blob is the evaluation at `K(i)`, the base field element whose bits
//! are the bits of `i`, of the polynomial of degree below [`SYMBOLS_PER_BLOB`] that equals the
//! blob's symbols on `K(0..SYMBOLS_PER_BLOB)`. The transforms are the additive FFT of Lin, Chung
//! and Han in the novel polynomial basis. It is built from the subspace polynomials `s_0(x) = x`
//! and `s_{j+1}(x) = s_j(x) * (s_j(x) + c_j)`, where `c_j = s_j(K(2^j))`, normalized as
//! `shat_j = s_j / c_j`. Every twiddle lies in `K`, so it scales both limbs of a symbol.

use crate::{
    k_inv, k_mul, FieldElement, BYTES_PER_BLOB, BYTES_PER_EXTENDED_BLOB, SYMBOLS_PER_BLOB,
    SYMBOL_BYTES,
};
use alloc::{boxed::Box, vec::Vec};

/// Base-2 logarithm of [`SYMBOLS_PER_BLOB`], the most layers a transform runs.
const LOG_SYMBOLS_PER_BLOB: usize = SYMBOLS_PER_BLOB.ilog2() as usize;

/// Returns `blob` followed by its extension: symbol `i` of the result is the evaluation at `K(i)`
/// of the polynomial of degree below [`SYMBOLS_PER_BLOB`] that equals the symbols of `blob` on
/// `K(0..SYMBOLS_PER_BLOB)`.
///
/// The result is 256 KiB, so it is built on the heap.
pub fn extend_blob(blob: &[u8; BYTES_PER_BLOB]) -> Box<[u8; BYTES_PER_EXTENDED_BLOB]> {
    // `BYTES_PER_BLOB == SYMBOLS_PER_BLOB * SYMBOL_BYTES` is asserted in the crate root.
    let (symbols, _) = blob.as_chunks::<SYMBOL_BYTES>();
    let mut extension = symbols.iter().copied().map(FieldElement::from_bytes).collect::<Vec<_>>();
    ifft(&mut extension, 0);
    // `usize::BITS <= u64::BITS` is asserted in the crate root, so the cast keeps every bit.
    fft(&mut extension, SYMBOLS_PER_BLOB as u64);

    let mut extended = Vec::with_capacity(BYTES_PER_EXTENDED_BLOB);
    extended.extend_from_slice(blob);
    for symbol in extension {
        extended.extend_from_slice(&symbol.to_bytes());
    }
    let Ok(extended) = Box::try_from(extended) else {
        unreachable!(
            "`BYTES_PER_EXTENDED_BLOB == 2 * BYTES_PER_BLOB` is asserted in the crate root"
        )
    };
    extended
}

/// Turns the novel-basis coefficients in `data` into the evaluations at `K(base ^ i)`, in place.
///
/// `data.len()` must be a power of two no larger than [`SYMBOLS_PER_BLOB`], and `base` must have no
/// bits below `log2(data.len())`. This is the inverse of [`ifft`] with the same `base`.
pub(crate) fn fft(data: &mut [FieldElement], base: u64) {
    let layers = layers(data.len(), base);
    let (normalizers, inverses) = normalizers(layers);
    for j in (0..layers).rev() {
        layer(data, base, &normalizers[..j], inverses[j], |a, b, twiddle| {
            *a = *a + b.scale(twiddle);
            *b = *b + *a;
        });
    }
}

/// Turns the evaluations at `K(base ^ i)` in `data` into novel-basis coefficients, in place.
///
/// `data.len()` must be a power of two no larger than [`SYMBOLS_PER_BLOB`], and `base` must have no
/// bits below `log2(data.len())`. This is the inverse of [`fft`] with the same `base`.
pub(crate) fn ifft(data: &mut [FieldElement], base: u64) {
    let layers = layers(data.len(), base);
    let (normalizers, inverses) = normalizers(layers);
    for j in 0..layers {
        layer(data, base, &normalizers[..j], inverses[j], |a, b, twiddle| {
            *b = *b + *a;
            *a = *a + b.scale(twiddle);
        });
    }
}

/// Returns the number of layers of a transform of `len` symbols at `base`, `log2(len)`.
const fn layers(len: usize, base: u64) -> usize {
    // `usize::BITS <= u64::BITS` is asserted in the crate root, so the cast keeps every bit.
    debug_assert!(
        len.is_power_of_two() && len <= SYMBOLS_PER_BLOB && base.is_multiple_of(len as u64)
    );
    len.ilog2() as usize
}

/// Returns `c_j = s_j(K(2^j))` and its inverse for each `j < layers`.
fn normalizers(layers: usize) -> ([u64; LOG_SYMBOLS_PER_BLOB], [u64; LOG_SYMBOLS_PER_BLOB]) {
    let mut normalizers = [0; LOG_SYMBOLS_PER_BLOB];
    let mut inverses = [0; LOG_SYMBOLS_PER_BLOB];
    for j in 0..layers {
        let c = subspace(1 << j, &normalizers[..j]);
        // `s_j` vanishes exactly on `K(0..2^j)`, which does not contain `K(2^j)`.
        debug_assert_ne!(c, 0);
        normalizers[j] = c;
        inverses[j] = k_inv(c).unwrap_or_default();
    }
    (normalizers, inverses)
}

/// Returns `s_j(x)`, where `j = normalizers.len()` and `normalizers` holds `c_0, .., c_{j-1}`.
fn subspace(x: u64, normalizers: &[u64]) -> u64 {
    normalizers.iter().fold(x, |s, &c| k_mul(s, s ^ c))
}

/// Runs layer `j = normalizers.len()` of a transform at `base`, where `inverse` is `1 / c_j`: in
/// every block of `2^(j+1)` symbols at `offset`, applies `butterfly` with the twiddle
/// `shat_j(K(base ^ offset))` to the pairs `(data[offset + i], data[offset + 2^j + i])`.
fn layer(
    data: &mut [FieldElement],
    base: u64,
    normalizers: &[u64],
    inverse: u64,
    butterfly: impl Fn(&mut FieldElement, &mut FieldElement, u64),
) {
    let half = 1 << normalizers.len();
    for (index, block) in data.chunks_exact_mut(2 * half).enumerate() {
        // `usize::BITS <= u64::BITS` is asserted in the crate root, so the cast keeps every bit.
        let offset = (index * 2 * half) as u64;
        let twiddle = k_mul(subspace(base ^ offset, normalizers), inverse);
        let (low, high) = block.split_at_mut(half);
        for (a, b) in low.iter_mut().zip(high) {
            butterfly(a, b, twiddle);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{blob_commitment, HASH_BYTES};
    use alloc::vec;
    use alloy_primitives::{hex, keccak256, B256};
    use serde_json::Value;

    fn vectors(key: &str) -> Value {
        let mut all = serde_json::from_str::<Value>(include_str!("../testdata/rs.json")).unwrap();
        all[key].take()
    }

    fn b256(value: &Value) -> B256 {
        value.as_str().unwrap().parse().unwrap()
    }

    fn symbol(value: &Value) -> [u8; SYMBOL_BYTES] {
        hex::decode_to_array(value.as_str().unwrap()).unwrap()
    }

    fn seed(case: &Value) -> u8 {
        u8::try_from(case["seed"].as_u64().unwrap()).unwrap()
    }

    /// Returns the blob for `seed`: the concatenation over `i` of
    /// `keccak256(b"blob" || [seed] || (i as u32).to_le_bytes())`. It is built on the heap because
    /// it is 128 KiB.
    fn blob(seed: u8) -> Box<[u8; BYTES_PER_BLOB]> {
        let mut blob = Vec::with_capacity(BYTES_PER_BLOB);
        for i in 0..(BYTES_PER_BLOB / HASH_BYTES) as u32 {
            let [a, b, c, d] = i.to_le_bytes();
            blob.extend_from_slice(
                keccak256([b'b', b'l', b'o', b'b', seed, a, b, c, d]).as_slice(),
            );
        }
        Box::<[u8; BYTES_PER_BLOB]>::try_from(blob).unwrap()
    }

    fn zero_blob() -> Box<[u8; BYTES_PER_BLOB]> {
        Box::<[u8; BYTES_PER_BLOB]>::try_from(vec![0; BYTES_PER_BLOB]).unwrap()
    }

    fn symbols(blob: &[u8; BYTES_PER_BLOB]) -> Vec<FieldElement> {
        blob.as_chunks::<SYMBOL_BYTES>().0.iter().copied().map(FieldElement::from_bytes).collect()
    }

    /// Asserts the extension hash, the root and the sampled extension symbols of `vector`, whose
    /// symbol indices count from the start of the extension.
    fn assert_extension(extended: &[u8; BYTES_PER_EXTENDED_BLOB], vector: &Value) {
        assert_eq!(keccak256(&extended[BYTES_PER_BLOB..]), b256(&vector["extension_keccak"]));
        assert_eq!(blob_commitment(extended), b256(&vector["root"]));
        let (symbols, _) = extended.as_chunks::<SYMBOL_BYTES>();
        let expected = vector["extension_symbols"].as_object().unwrap();
        assert_eq!(expected.len(), 6);
        for (position, value) in expected {
            let position = position.parse::<usize>().unwrap();
            assert_eq!(symbols[SYMBOLS_PER_BLOB + position], symbol(value), "{position}");
        }
    }

    #[test]
    fn seed_vectors() {
        let cases = vectors("cases");
        let cases = cases.as_array().unwrap();
        assert_eq!(cases.len(), 3);
        for case in cases {
            let blob = blob(seed(case));
            assert_eq!(keccak256(blob.as_slice()), b256(&case["blob_keccak"]));
            let extended = extend_blob(&blob);
            assert!(extended[..BYTES_PER_BLOB] == blob[..]);
            assert_extension(&extended, case);
        }
    }

    /// At base 0 the sampled positions 0, 1, 2 and 8191 depend only on the butterfly order and the
    /// layer-0 twiddles; the deeper layers are checked by `seed_vectors` and
    /// `four_point_transform_at_high_base`.
    #[test]
    fn coefficient_vectors() {
        for case in vectors("cases").as_array().unwrap() {
            let mut coefficients = symbols(&blob(seed(case)));
            ifft(&mut coefficients, 0);
            let expected = case["coefficients"].as_object().unwrap();
            assert_eq!(expected.len(), 4);
            for (position, value) in expected {
                let position = position.parse::<usize>().unwrap();
                assert_eq!(coefficients[position].to_bytes(), symbol(value), "{position}");
            }
        }
    }

    #[test]
    fn zero_blob_extends_to_zero() {
        assert!(extend_blob(&zero_blob()).iter().all(|&byte| byte == 0));
    }

    #[test]
    fn constant_blob_extends_to_constant() {
        let symbol = symbol(&vectors("constant_blob")["symbol"]);
        let blob = Box::<[u8; BYTES_PER_BLOB]>::try_from(symbol.repeat(SYMBOLS_PER_BLOB)).unwrap();
        let extended = extend_blob(&blob);
        assert!(extended.as_chunks::<SYMBOL_BYTES>().0.iter().all(|s| *s == symbol));
    }

    #[test]
    fn delta_blob_vector() {
        let mut blob = zero_blob();
        blob[..SYMBOL_BYTES].copy_from_slice(&FieldElement::from_index(1).to_bytes());
        assert_extension(&extend_blob(&blob), &vectors("delta_blob"));
    }

    #[test]
    fn fft_inverts_ifft() {
        let symbols = symbols(&blob(0));
        let mut round_trip = symbols.clone();
        ifft(&mut round_trip, 0);
        assert!(round_trip != symbols);
        fft(&mut round_trip, 0);
        assert!(round_trip == symbols);
    }

    #[test]
    fn extension_is_linear() {
        let (mut a, b) = (blob(0), blob(1));
        let mut expected = extend_blob(&a);
        for (x, y) in expected.iter_mut().zip(extend_blob(&b).iter()) {
            *x ^= y;
        }
        for (x, y) in a.iter_mut().zip(b.iter()) {
            *x ^= y;
        }
        assert!(extend_blob(&a) == expected);
    }

    /// Coefficient `1` of a 4-symbol transform belongs to `shat_0(x) = x` and coefficient `2` to
    /// `shat_1(x) = x * (x + 1) / (t * (t + 1))`, so each transform is checked against those
    /// polynomials evaluated directly at `K(base ^ i)`. Bit 63 of the base catches a truncated
    /// `base ^ offset` in either layer.
    #[test]
    fn four_point_transform_at_high_base() {
        let base = (1 << 63) | 4;
        let t = 2;
        let shat_1_scale = k_inv(k_mul(t, t ^ 1)).unwrap();
        for position in [1, 2] {
            let mut coefficients = [FieldElement::from_index(0); 4];
            coefficients[position] = FieldElement::from_index(1);
            let evaluations = core::array::from_fn(|i| {
                let x = base ^ i as u64;
                let value = if position == 1 { x } else { k_mul(k_mul(x, x ^ 1), shat_1_scale) };
                FieldElement::from_index(value)
            });

            let mut data = coefficients;
            fft(&mut data, base);
            assert_eq!(data, evaluations, "{position}");

            let mut data = evaluations;
            ifft(&mut data, base);
            assert_eq!(data, coefficients, "{position}");
        }
    }
}
