//! Systematic rate-1/2 Reed-Solomon extension of a blob, and recovery of an extended blob from
//! 64 or more of its cells.
//!
//! Symbol `i` of an extended blob is the evaluation at `K(i)`, the base field element whose bits
//! are the bits of `i`, of the polynomial of degree below [`SYMBOLS_PER_BLOB`] that equals the
//! blob's symbols on `K(0..SYMBOLS_PER_BLOB)`. The transforms are the additive FFT of Lin, Chung
//! and Han in the novel polynomial basis. It is built from the subspace polynomials `s_0(x) = x`
//! and `s_{j+1}(x) = s_j(x) * (s_j(x) + c_j)`, where `c_j = s_j(K(2^j))`, normalized as
//! `shat_j = s_j / c_j`. Every twiddle lies in `K`, so it scales all limbs of a symbol.
//!
//! Recovery multiplies the given cells by a polynomial `Z` that vanishes on the missing cells, so
//! the product is known everywhere, then divides `Z` out on a shifted domain where it has no zeros.

use crate::{
    k_inv, k_mul, FieldElement, BYTES_PER_BLOB, BYTES_PER_EXTENDED_BLOB, CELL_BYTES,
    NUMBER_OF_COLUMNS, SYMBOLS_PER_BLOB, SYMBOLS_PER_CELL, SYMBOLS_PER_EXTENDED_BLOB, SYMBOL_BYTES,
};
use alloc::{boxed::Box, vec, vec::Vec};
use core::{array, mem};

/// Base-2 logarithm of [`SYMBOLS_PER_EXTENDED_BLOB`], the most layers a transform runs.
const LOG_SYMBOLS_PER_EXTENDED_BLOB: usize = SYMBOLS_PER_EXTENDED_BLOB.ilog2() as usize;

/// Base-2 logarithm of [`SYMBOLS_PER_CELL`].
const LOG_SYMBOLS_PER_CELL: usize = SYMBOLS_PER_CELL.ilog2() as usize;

/// Fewest cells that determine an extended blob: their symbols number [`SYMBOLS_PER_BLOB`], the
/// dimension of the code.
const MIN_RECOVERY_CELLS: usize = SYMBOLS_PER_BLOB / SYMBOLS_PER_CELL;

/// Returns `blob` followed by its extension: symbol `i` of the result is the evaluation at `K(i)`
/// of the polynomial of degree below [`SYMBOLS_PER_BLOB`] that equals the symbols of `blob` on
/// `K(0..SYMBOLS_PER_BLOB)`.
///
/// The result is 192 KiB, so it is built on the heap.
pub fn extend_blob(blob: &[u8; BYTES_PER_BLOB]) -> Box<[u8; BYTES_PER_EXTENDED_BLOB]> {
    // `BYTES_PER_BLOB == SYMBOLS_PER_BLOB * SYMBOL_BYTES` is asserted in the crate root.
    let (symbols, _) = blob.as_chunks::<SYMBOL_BYTES>();
    let mut extension = symbols.iter().copied().map(FieldElement::from_bytes).collect::<Vec<_>>();
    ifft(&mut extension, 0);
    // `usize::BITS <= u64::BITS` is asserted in the crate root, so the cast keeps every bit.
    fft(&mut extension, SYMBOLS_PER_BLOB as u64);
    extended_blob_bytes(blob, &extension)
}

/// Recovers an extended blob from 64 or more of its cells, given as `(column, cell)` pairs in any
/// order.
///
/// Any 64 cells in distinct valid columns, corrupted or not, fit exactly one extended blob, so they
/// always return `Ok`: only 65 or more cells can be [`RecoveryError::Inconsistent`]. The result is
/// in column order and holds every given cell, but may still be the wrong blob, so the caller must
/// compare its [`blob_commitment`](crate::blob_commitment) with the expected root before using it.
///
/// Recovery runs four transforms over the whole extended blob, so it is CPU-bound.
///
/// # Errors
///
/// Returns [`RecoveryError::TooFewCells`] when fewer than 64 cells are given. Otherwise the columns
/// are checked in the given order, and the first one that is out of range or was seen before is
/// returned as [`RecoveryError::ColumnOutOfRange`] or [`RecoveryError::DuplicateColumn`]. Returns
/// [`RecoveryError::Inconsistent`] when the cells are not all evaluations of one polynomial of
/// degree below [`SYMBOLS_PER_BLOB`].
pub fn recover_extended_blob(
    cells: &[(usize, &[u8; CELL_BYTES])],
) -> Result<Box<[u8; BYTES_PER_EXTENDED_BLOB]>, RecoveryError> {
    if cells.len() < MIN_RECOVERY_CELLS {
        return Err(RecoveryError::TooFewCells(cells.len()));
    }
    let mut missing = [true; NUMBER_OF_COLUMNS];
    for &(column, _) in cells {
        let Some(is_missing) = missing.get_mut(column) else {
            return Err(RecoveryError::ColumnOutOfRange(column));
        };
        if !mem::take(is_missing) {
            return Err(RecoveryError::DuplicateColumn(column));
        }
    }

    // `P * Z` is zero on the missing cells, so the given cells fix it on the whole domain.
    let zero = FieldElement::from_index(0);
    let mut symbols = vec![zero; SYMBOLS_PER_EXTENDED_BLOB];
    let erasures = erasure_values(&missing, 0);
    let (columns, _) = symbols.as_chunks_mut::<SYMBOLS_PER_CELL>();
    for &(column, cell) in cells {
        let (cell, _) = cell.as_chunks::<SYMBOL_BYTES>();
        for (symbol, &bytes) in columns[column].iter_mut().zip(cell) {
            *symbol = FieldElement::from_bytes(bytes).scale(erasures[column]);
        }
    }

    // `Z` has degree `SYMBOLS_PER_CELL` per missing cell, at most `SYMBOLS_PER_BLOB` in all, so
    // `P * Z` has degree below `SYMBOLS_PER_EXTENDED_BLOB` and moves exactly to the shifted domain.
    // `usize::BITS <= u64::BITS` is asserted in the crate root, so the cast keeps every bit.
    let shift = SYMBOLS_PER_EXTENDED_BLOB as u64;
    ifft(&mut symbols, 0);
    fft(&mut symbols, shift);
    let (columns, _) = symbols.as_chunks_mut::<SYMBOLS_PER_CELL>();
    for (cell, erasure) in columns.iter_mut().zip(erasure_values(&missing, shift)) {
        // `s_6` takes a different value on each cell of `K(0..2 * SYMBOLS_PER_EXTENDED_BLOB)`, and
        // the missing cells lie below the shifted domain, so no factor of `Z` is zero here.
        debug_assert_ne!(erasure, 0);
        let inverse = k_inv(erasure).unwrap_or_default();
        for symbol in cell {
            *symbol = symbol.scale(inverse);
        }
    }

    // Now `symbols` holds the coefficients of the polynomial that equals every given cell.
    ifft(&mut symbols, shift);
    if symbols[SYMBOLS_PER_BLOB..].iter().any(|&coefficient| coefficient != zero) {
        return Err(RecoveryError::Inconsistent);
    }
    fft(&mut symbols, 0);
    Ok(extended_blob_bytes(&[], &symbols))
}

/// The reason [`recover_extended_blob`] rejected its cells.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum RecoveryError {
    /// Fewer than 64 cells were given. Holds the number of cells given.
    #[error("{0} cells given, at least {min} needed", min = MIN_RECOVERY_CELLS)]
    TooFewCells(usize),
    /// A column is not below [`NUMBER_OF_COLUMNS`]. Holds the column.
    #[error("column {0} is out of range, columns are below {end}", end = NUMBER_OF_COLUMNS)]
    ColumnOutOfRange(usize),
    /// A column was given more than once, even with equal cells. Holds the column.
    #[error("column {0} was given more than once")]
    DuplicateColumn(usize),
    /// The cells do not belong to one extended blob. Exactly 64 cells always fit one, so only 65
    /// or more cells can be inconsistent.
    #[error("the cells do not belong to one extended blob")]
    Inconsistent,
}

/// Turns the novel-basis coefficients in `data` into the evaluations at `K(base ^ i)`, in place.
///
/// `data.len()` must be a power of two no larger than [`SYMBOLS_PER_EXTENDED_BLOB`], and `base`
/// must have no bits below `log2(data.len())`. This is the inverse of [`ifft`] with the same
/// `base`.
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
/// `data.len()` must be a power of two no larger than [`SYMBOLS_PER_EXTENDED_BLOB`], and `base`
/// must have no bits below `log2(data.len())`. This is the inverse of [`fft`] with the same `base`.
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
        len.is_power_of_two() &&
            len <= SYMBOLS_PER_EXTENDED_BLOB &&
            base.is_multiple_of(len as u64)
    );
    len.ilog2() as usize
}

/// Returns `c_j = s_j(K(2^j))` and its inverse for each `j < layers`.
pub(crate) fn normalizers(
    layers: usize,
) -> ([u64; LOG_SYMBOLS_PER_EXTENDED_BLOB], [u64; LOG_SYMBOLS_PER_EXTENDED_BLOB]) {
    let mut normalizers = [0; LOG_SYMBOLS_PER_EXTENDED_BLOB];
    let mut inverses = [0; LOG_SYMBOLS_PER_EXTENDED_BLOB];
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
pub(crate) fn subspace(x: u64, normalizers: &[u64]) -> u64 {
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

/// Returns, for each cell `c`, the value of `Z(x) = prod (s_6(x) + s_6(K(64m)))` over the missing
/// columns `m` on the cell `K(base ^ 64c ^ i)`, `i < 64`. `base` must be a multiple of
/// [`SYMBOLS_PER_EXTENDED_BLOB`].
///
/// `s_6` is F2-linear and vanishes on `K(0..64)`, so `Z` is constant on a cell. At base 0 it is
/// zero exactly on the missing cells.
fn erasure_values(missing: &[bool; NUMBER_OF_COLUMNS], base: u64) -> [u64; NUMBER_OF_COLUMNS] {
    let (normalizers, _) = normalizers(LOG_SYMBOLS_PER_CELL);
    // `usize::BITS <= u64::BITS` is asserted in the crate root, so the cast keeps every bit.
    let s_6 = |base: u64, column: usize| {
        subspace(base ^ (column * SYMBOLS_PER_CELL) as u64, &normalizers[..LOG_SYMBOLS_PER_CELL])
    };
    let roots = missing
        .iter()
        .enumerate()
        .filter(|&(_, &missing)| missing)
        .map(|(column, _)| s_6(0, column))
        .collect::<Vec<_>>();
    array::from_fn(|column| {
        let value = s_6(base, column);
        roots.iter().fold(1, |z, &root| k_mul(z, value ^ root))
    })
}

/// Returns `prefix` followed by the bytes of `symbols`, built on the heap. Together they must hold
/// [`BYTES_PER_EXTENDED_BLOB`] bytes.
fn extended_blob_bytes(
    prefix: &[u8],
    symbols: &[FieldElement],
) -> Box<[u8; BYTES_PER_EXTENDED_BLOB]> {
    let mut extended = Vec::with_capacity(BYTES_PER_EXTENDED_BLOB);
    extended.extend_from_slice(prefix);
    for symbol in symbols {
        extended.extend_from_slice(&symbol.to_bytes());
    }
    let Ok(extended) = Box::try_from(extended) else {
        unreachable!("both callers pass `BYTES_PER_EXTENDED_BLOB` bytes in all")
    };
    extended
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::{blob_commitment, Digest};
    use alloy_primitives::hex;
    use serde_json::Value;
    use sha3::{digest::ExtendableOutput, Shake256};

    fn vectors(key: &str) -> Value {
        let mut all = serde_json::from_str::<Value>(include_str!("../testdata/rs.json")).unwrap();
        all[key].take()
    }

    pub(crate) fn digest(value: &Value) -> Digest {
        value.as_str().unwrap().parse().unwrap()
    }

    pub(crate) fn symbol(value: &Value) -> [u8; SYMBOL_BYTES] {
        hex::decode_to_array(value.as_str().unwrap()).unwrap()
    }

    fn seed(case: &Value) -> u8 {
        u8::try_from(case["seed"].as_u64().unwrap()).unwrap()
    }

    /// Returns the first 40 bytes of SHAKE256 over `input`.
    pub(crate) fn shake256(input: &[u8]) -> Digest {
        let mut output = Digest::ZERO;
        Shake256::digest_xof(input, output.as_mut_slice());
        output
    }

    /// Returns the blob for `seed`: the first [`BYTES_PER_BLOB`] bytes of the
    /// SHAKE256 output over `b"blob" || [seed]`. It is built on the heap because it is 96 KiB.
    pub(crate) fn blob(seed: u8) -> Box<[u8; BYTES_PER_BLOB]> {
        let mut blob = zero_blob();
        Shake256::digest_xof([b'b', b'l', b'o', b'b', seed], blob.as_mut_slice());
        blob
    }

    pub(crate) fn zero_blob() -> Box<[u8; BYTES_PER_BLOB]> {
        Box::<[u8; BYTES_PER_BLOB]>::try_from(vec![0; BYTES_PER_BLOB]).unwrap()
    }

    fn symbols(blob: &[u8; BYTES_PER_BLOB]) -> Vec<FieldElement> {
        blob.as_chunks::<SYMBOL_BYTES>().0.iter().copied().map(FieldElement::from_bytes).collect()
    }

    /// Returns the cells of `extended` in `columns`, in that order.
    fn cells(
        extended: &[u8; BYTES_PER_EXTENDED_BLOB],
        columns: impl IntoIterator<Item = usize>,
    ) -> Vec<(usize, &[u8; CELL_BYTES])> {
        let (all, _) = extended.as_chunks::<CELL_BYTES>();
        columns.into_iter().map(|column| (column, &all[column])).collect()
    }

    /// Returns the first `count` columns of a Fisher-Yates shuffle of all columns, driven by the
    /// xorshift generator `x ^= x << 13; x ^= x >> 7; x ^= x << 17` started at `state`.
    fn shuffled_columns(mut state: u64, count: usize) -> Vec<usize> {
        let mut columns = (0..NUMBER_OF_COLUMNS).collect::<Vec<_>>();
        for i in (1..NUMBER_OF_COLUMNS).rev() {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            columns.swap(i, (state % (i as u64 + 1)) as usize);
        }
        columns.truncate(count);
        columns
    }

    /// Asserts that the extended blob of every seed is recovered from its cells in `columns`.
    fn assert_recovers_seeds(columns: impl Iterator<Item = usize> + Clone) {
        for seed in 0..3 {
            let extended = extend_blob(&blob(seed));
            let recovered = recover_extended_blob(&cells(&extended, columns.clone())).unwrap();
            assert!(recovered == extended, "{seed}");
        }
    }

    /// Asserts the extension hash, the root and the sampled extension symbols of `vector`, whose
    /// symbol indices count from the start of the extension.
    fn assert_extension(extended: &[u8; BYTES_PER_EXTENDED_BLOB], vector: &Value) {
        assert_eq!(shake256(&extended[BYTES_PER_BLOB..]), digest(&vector["extension_shake256"]));
        assert_eq!(blob_commitment(extended), digest(&vector["root"]));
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
            assert_eq!(shake256(blob.as_slice()), digest(&case["blob_shake256"]));
            let extended = extend_blob(&blob);
            assert!(extended[..BYTES_PER_BLOB] == blob[..]);
            assert_extension(&extended, case);
        }
    }

    /// At base 0 the sampled positions 0, 1, 2 and 4095 depend only on the butterfly order and the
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

    #[test]
    fn recovers_from_first_half() {
        assert_recovers_seeds(0..64);
    }

    #[test]
    fn recovers_from_second_half() {
        assert_recovers_seeds(64..128);
    }

    #[test]
    fn recovers_from_even_columns() {
        assert_recovers_seeds((0..NUMBER_OF_COLUMNS).step_by(2));
    }

    #[test]
    fn recovers_from_more_than_64_cells() {
        let extended = extend_blob(&blob(0));
        for count in [65, 127, 128] {
            let input = cells(&extended, shuffled_columns(1, count));
            assert!(recover_extended_blob(&input).unwrap() == extended, "{count}");
        }
    }

    #[test]
    fn recovers_from_shuffled_cells() {
        let extended = extend_blob(&blob(0));
        for state in 1..=3 {
            let input = cells(&extended, shuffled_columns(state, MIN_RECOVERY_CELLS));
            assert!(recover_extended_blob(&input).unwrap() == extended, "{state}");
        }
    }

    #[test]
    fn cell_order_does_not_matter() {
        let extended = extend_blob(&blob(0));
        let input = cells(&extended, (0..NUMBER_OF_COLUMNS).step_by(2).rev());
        assert!(recover_extended_blob(&input).unwrap() == extended);
    }

    #[test]
    fn rejects_too_few_cells() {
        let extended = extend_blob(&blob(0));
        let recover = |columns: &[usize]| {
            recover_extended_blob(&cells(&extended, columns.iter().copied())).err()
        };
        assert_eq!(recover(&(0..63).collect::<Vec<_>>()), Some(RecoveryError::TooFewCells(63)));
        assert_eq!(recover(&[]), Some(RecoveryError::TooFewCells(0)));
        // The length is checked before the columns.
        assert_eq!(recover(&[5, 5]), Some(RecoveryError::TooFewCells(2)));
    }

    #[test]
    fn rejects_out_of_range_column() {
        let extended = extend_blob(&blob(0));
        let cell = &extended.as_chunks::<CELL_BYTES>().0[0];

        let mut input = cells(&extended, 0..63);
        input.push((NUMBER_OF_COLUMNS, cell));
        assert_eq!(recover_extended_blob(&input).err(), Some(RecoveryError::ColumnOutOfRange(128)));

        let mut input = cells(&extended, 0..NUMBER_OF_COLUMNS);
        input.push((NUMBER_OF_COLUMNS, cell));
        assert_eq!(recover_extended_blob(&input).err(), Some(RecoveryError::ColumnOutOfRange(128)));

        // The first bad column in the given order is reported.
        let mut input = cells(&extended, 0..64);
        input.extend([(NUMBER_OF_COLUMNS, cell), (5, cell)]);
        assert_eq!(recover_extended_blob(&input).err(), Some(RecoveryError::ColumnOutOfRange(128)));
        let mut input = cells(&extended, 0..64);
        input.extend([(5, cell), (NUMBER_OF_COLUMNS, cell)]);
        assert_eq!(recover_extended_blob(&input).err(), Some(RecoveryError::DuplicateColumn(5)));
    }

    #[test]
    fn rejects_duplicate_column() {
        let extended = extend_blob(&blob(0));
        // The first column given twice is reported, not the smallest.
        let mut input = cells(&extended, 0..64);
        input.extend(cells(&extended, [40, 7]));
        assert_eq!(recover_extended_blob(&input).err(), Some(RecoveryError::DuplicateColumn(40)));

        let mut input = cells(&extended, 0..NUMBER_OF_COLUMNS);
        input.extend(cells(&extended, [0]));
        assert_eq!(recover_extended_blob(&input).err(), Some(RecoveryError::DuplicateColumn(0)));

        // 64 entries in 63 columns do not determine a blob, so a missed duplicate would return
        // `Ok`.
        let mut input = cells(&extended, 0..63);
        input.extend(cells(&extended, [62]));
        assert_eq!(recover_extended_blob(&input).err(), Some(RecoveryError::DuplicateColumn(62)));
    }

    #[test]
    fn rejects_65_cells_with_flipped_bit() {
        let extended = extend_blob(&blob(0));
        // One byte in each limb of symbol 4.
        for byte in [100, 108, 116] {
            let mut corrupted = extended.as_chunks::<CELL_BYTES>().0[10];
            corrupted[byte] ^= 1;
            let mut input = cells(&extended, 0..65);
            input[10].1 = &corrupted;
            let error = recover_extended_blob(&input).err();
            assert_eq!(error, Some(RecoveryError::Inconsistent), "{byte}");
        }
    }

    /// 64 cells determine the blob, so a corrupted cell yields a different blob that keeps it, and
    /// only the commitment shows the corruption.
    #[test]
    fn accepts_64_cells_with_flipped_bit() {
        let extended = extend_blob(&blob(0));
        let mut corrupted = extended.as_chunks::<CELL_BYTES>().0[10];
        corrupted[100] ^= 1;
        let mut input = cells(&extended, 0..64);
        input[10].1 = &corrupted;
        let recovered = recover_extended_blob(&input).unwrap();
        assert_eq!(recovered.as_chunks::<CELL_BYTES>().0[10], corrupted);
        assert_ne!(blob_commitment(&recovered), blob_commitment(&extended));
    }

    /// The input is not a codeword, so the last layer of each transform sees nonzero values, and
    /// the coefficients differ between the two bases.
    #[test]
    fn full_length_fft_inverts_ifft() {
        let mut evaluations = symbols(&blob(0));
        evaluations.extend(symbols(&blob(1)));
        let mut coefficients = Vec::new();
        for base in [0, SYMBOLS_PER_EXTENDED_BLOB as u64] {
            let mut round_trip = evaluations.clone();
            ifft(&mut round_trip, base);
            coefficients.push(round_trip.clone());
            fft(&mut round_trip, base);
            assert!(round_trip == evaluations, "{base}");
        }
        assert!(coefficients[0] != coefficients[1]);
    }

    /// `shat_12` has degree 4096 and is 0 on `K(0..4096)` and 1 on `K(4096..8192)`. Zero cells in
    /// columns `0..64` and a cell of ones in column 64 fit it, but no polynomial of lower degree.
    #[test]
    fn rejects_degree_4096() {
        let zero = [0; CELL_BYTES];
        let one = <[u8; CELL_BYTES]>::try_from(
            FieldElement::from_index(1).to_bytes().repeat(SYMBOLS_PER_CELL),
        )
        .unwrap();
        let mut input = (0..64).map(|column| (column, &zero)).collect::<Vec<_>>();
        input.push((64, &one));
        assert_eq!(recover_extended_blob(&input).err(), Some(RecoveryError::Inconsistent));
    }

    /// Only the last coefficient, 8191, of this word is nonzero, so a coefficient check that stops
    /// before the end accepts it.
    #[test]
    fn rejects_degree_8191() {
        let mut word = vec![FieldElement::from_index(0); SYMBOLS_PER_EXTENDED_BLOB];
        word[SYMBOLS_PER_EXTENDED_BLOB - 1] = FieldElement::from_index(1);
        fft(&mut word, 0);
        let bytes = extended_blob_bytes(&[], &word);
        let input = cells(&bytes, 0..NUMBER_OF_COLUMNS);
        assert_eq!(recover_extended_blob(&input).err(), Some(RecoveryError::Inconsistent));
    }
}
