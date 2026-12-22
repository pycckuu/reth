//! Reed-Solomon membership check of extended blobs, and the `LeanDA` batch check built on it.

use crate::{
    blob_commitment, challenges, rs::fft, FieldElement, BYTES_PER_EXTENDED_BLOB, SYMBOLS_PER_BLOB,
    SYMBOLS_PER_EXTENDED_BLOB, SYMBOL_BYTES,
};
use alloc::{boxed::Box, vec};
use alloy_primitives::B256;

/// The values of `L_z` at the [`SYMBOLS_PER_EXTENDED_BLOB`] evaluation points of an extended blob,
/// in symbol order, for one challenge `z`. This vector is orthogonal to every extended blob.
///
/// `L_z(x)` is the product of `1 + z^(2^j) * shat_j(x)` over `j < 13`, where `shat_j` is the
/// normalized subspace polynomial of degree `2^j`. Multiplied out, it is the sum of `z^i * X_i(x)`
/// over `i < SYMBOLS_PER_BLOB`, where the `X_i` are the basis polynomials that span the code. The
/// code is its own dual, so an input is an extended blob if and only if it is orthogonal to the
/// values of every `X_i`.
#[derive(Debug)]
pub struct MembershipVector(Box<[FieldElement]>);

impl MembershipVector {
    /// Builds the vector for `challenge`, which takes one transform over a whole extended blob.
    pub fn new(challenge: FieldElement) -> Self {
        let mut data = vec![FieldElement::from_index(0); SYMBOLS_PER_EXTENDED_BLOB];
        let mut power = FieldElement::from_index(1);
        for coefficient in &mut data[..SYMBOLS_PER_BLOB] {
            *coefficient = power;
            power = power * challenge;
        }
        fft(&mut data, 0);
        Self(data.into_boxed_slice())
    }

    /// Returns `true` if the inner product of this vector with the symbols of `extended` is zero.
    ///
    /// Every extended blob passes, so `false` proves that `extended` is not one. `true` does not
    /// prove the opposite: the inner product is a polynomial in the challenge, so any other input
    /// passes for up to 8191 of the `2^128` challenges. An input built for a known challenge can
    /// pass, so the challenge must be chosen after `extended` is fixed.
    pub fn contains(&self, extended: &[u8; BYTES_PER_EXTENDED_BLOB]) -> bool {
        self.inner_product(extended) == FieldElement::from_index(0)
    }

    /// Returns the sum of `self.0[i] * symbol[i]` over the symbols of `extended`.
    fn inner_product(&self, extended: &[u8; BYTES_PER_EXTENDED_BLOB]) -> FieldElement {
        // The crate root asserts that `extended` holds `SYMBOLS_PER_EXTENDED_BLOB` whole symbols.
        let (symbols, _) = extended.as_chunks::<SYMBOL_BYTES>();
        self.0.iter().zip(symbols).fold(FieldElement::from_index(0), |sum, (&value, &symbol)| {
            sum + value * FieldElement::from_bytes(symbol)
        })
    }
}

/// Returns `true` if there is one root per blob, each root is the [`blob_commitment`] of the blob
/// at the same position, and every blob passes [`MembershipVector::contains`] for both
/// [`challenges`] of `roots`. An empty batch passes.
///
/// This is the statement that the leanVM guest proves, except that the guest compares the
/// [`batch_commitment`](crate::batch_commitment) of the roots instead of each root. Block import
/// does not need it: a node that has the blobs extends them itself and compares the roots.
///
/// Both challenges are derived from the ordered list of `roots`. The roots are taken as given: the
/// caller must check them against the versioned hashes it expects. The cost grows with the number
/// of blobs, which is not limited here.
pub fn verify_batch(roots: &[B256], blobs: &[&[u8; BYTES_PER_EXTENDED_BLOB]]) -> bool {
    if roots.len() != blobs.len() ||
        roots.iter().zip(blobs).any(|(root, blob)| blob_commitment(blob) != *root)
    {
        return false;
    }
    let [first, second] = challenges(roots).map(MembershipVector::new);
    blobs.iter().all(|blob| first.contains(blob) && second.contains(blob))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        extend_blob, k_mul, public_input_hash,
        rs::{
            normalizers, subspace,
            tests::{b256, blob, symbol, zero_blob},
        },
        BYTES_PER_BLOB,
    };
    use alloc::vec::Vec;
    use alloy_primitives::keccak256;
    use serde_json::Value;

    fn vectors(key: &str) -> Value {
        let mut all =
            serde_json::from_str::<Value>(include_str!("../testdata/membership.json")).unwrap();
        all[key].take()
    }

    /// Returns the extended blobs of seeds 0, 1 and 2, and their roots, which match the vectors.
    fn batch() -> ([Box<[u8; BYTES_PER_EXTENDED_BLOB]>; 3], [B256; 3]) {
        let blobs = [0, 1, 2].map(|seed| extend_blob(&blob(seed)));
        let roots = blobs.each_ref().map(|blob| blob_commitment(blob));
        let expected = vectors("roots");
        assert_eq!(expected.as_array().unwrap().iter().map(b256).collect::<Vec<_>>(), roots);
        (blobs, roots)
    }

    /// Returns the membership vectors for the two challenges in the vectors.
    fn membership_vectors() -> [MembershipVector; 2] {
        let cases = vectors("challenges");
        assert_eq!(cases.as_array().unwrap().len(), 2);
        [0, 1].map(|i| MembershipVector::new(FieldElement::from_bytes(symbol(&cases[i]["z"]))))
    }

    /// Asserts that `extended` fails both challenges with the inner products in `expected`.
    fn assert_rejected(extended: &[u8; BYTES_PER_EXTENDED_BLOB], expected: &Value) {
        assert_eq!(expected.as_array().unwrap().len(), 2);
        for (i, vector) in membership_vectors().iter().enumerate() {
            assert_eq!(vector.inner_product(extended).to_bytes(), symbol(&expected[i]), "{i}");
            assert!(!vector.contains(extended), "{i}");
        }
    }

    #[test]
    fn dual_vectors() {
        let cases = vectors("challenges");
        let cases = cases.as_array().unwrap();
        let expected = challenges(&batch().1).map(|challenge| challenge.to_bytes());
        assert_eq!(cases.iter().map(|case| symbol(&case["z"])).collect::<Vec<_>>(), expected);
        for (case, vector) in cases.iter().zip(membership_vectors()) {
            let samples = case["dual"].as_object().unwrap();
            assert_eq!(samples.len(), 7);
            for (position, value) in samples {
                let position = position.parse::<usize>().unwrap();
                assert_eq!(vector.0[position].to_bytes(), symbol(value), "{position}");
            }
            let bytes = vector.0.iter().flat_map(|value| value.to_bytes()).collect::<Vec<_>>();
            assert_eq!(bytes.len(), BYTES_PER_EXTENDED_BLOB);
            assert_eq!(keccak256(bytes), b256(&case["dual_keccak"]));
        }
    }

    #[test]
    fn vector_matches_product_form() {
        let layers = SYMBOLS_PER_BLOB.ilog2() as usize;
        let (normalizers, inverses) = normalizers(layers);
        let one = FieldElement::from_index(1);
        for challenge in challenges(&batch().1) {
            let vector = MembershipVector::new(challenge);
            for position in [1, 100, 8191, 8192, 16383] {
                let mut power = challenge;
                let mut product = one;
                for j in 0..layers {
                    let shat = k_mul(subspace(position as u64, &normalizers[..j]), inverses[j]);
                    product = product * (one + power.scale(shat));
                    power = power.square();
                }
                assert_eq!(vector.0[position], product, "{position}");
            }
        }
    }

    #[test]
    fn contains_extended_blobs() {
        let blobs = [blob(0), blob(1), blob(2), zero_blob()];
        for vector in membership_vectors() {
            for (i, blob) in blobs.iter().enumerate() {
                assert!(vector.contains(&extend_blob(blob)), "{i}");
            }
        }
    }

    #[test]
    fn rejects_flipped_bits() {
        let extended = extend_blob(&blob(0));
        let flips = vectors("flips");
        let flips = flips.as_array().unwrap();
        assert_eq!(flips.len(), 4);
        for flip in flips {
            let mut flipped = extended.clone();
            let byte = usize::try_from(flip["byte"].as_u64().unwrap()).unwrap();
            flipped[byte] ^= u8::try_from(flip["xor"].as_u64().unwrap()).unwrap();
            assert_rejected(&flipped, &flip["inner_products"]);
        }
    }

    /// Adding 1 to the second half adds `shat_13`, which has degree 8192, the lowest degree that is
    /// not in the code.
    #[test]
    fn rejects_degree_8192() {
        let mut extended = extend_blob(&blob(0));
        for symbol in extended[BYTES_PER_BLOB..].as_chunks_mut::<SYMBOL_BYTES>().0 {
            symbol[0] ^= 1;
        }
        assert_rejected(&extended, &vectors("degree_8192")["inner_products"]);
    }

    #[test]
    fn verify_batch_accepts_valid_batches() {
        let (blobs, roots) = batch();
        let blobs = blobs.each_ref().map(|blob| &**blob);
        for count in [0, 1, 3] {
            assert!(verify_batch(&roots[..count], &blobs[..count]), "{count}");
        }
    }

    #[test]
    fn verify_batch_rejects_bad_blob_at_any_position() {
        let (blobs, roots) = batch();
        for position in 0..3 {
            let mut bad = blobs[position].clone();
            // Bit 0 of `c1` in symbol 0, so both inner products are nonzero only in `c1`.
            bad[8] ^= 1;
            let mut roots = roots;
            roots[position] = blob_commitment(&bad);
            let mut blobs = blobs.each_ref().map(|blob| &**blob);
            blobs[position] = &bad;
            assert!(!verify_batch(&roots, &blobs), "{position}");
        }
    }

    #[test]
    fn verify_batch_rejects_mismatched_roots() {
        let (blobs, [a, b, c]) = batch();
        let blobs = blobs.each_ref().map(|blob| &**blob);
        for (roots, count) in [
            // Another blob's root, alone and at either end of a batch.
            (&[b][..], 1),
            (&[a, c], 2),
            (&[c, b], 2),
            // Another blob's root in the middle.
            (&[a, c, c], 3),
            // Swapped order.
            (&[b, a], 2),
            // Different lengths, where the shorter list matches.
            (&[a, b], 1),
            (&[a], 2),
        ] {
            assert!(!verify_batch(roots, &blobs[..count]), "{roots:?} {count}");
        }
    }

    /// The challenges must depend on every root. Each case replaces one blob with an input that
    /// passes the challenges of the `known` roots, which leave out the root of that input.
    #[test]
    fn verify_batch_derives_challenges_from_every_root() {
        let (blobs, roots) = batch();
        for (position, known) in [
            (2, &roots[..0]),
            (2, &roots[..1]),
            (2, &roots[..2]),
            (0, &roots[1..]),
            (1, &[roots[0], roots[2]]),
        ] {
            let vectors = challenges(known).map(MembershipVector::new);
            // The cross product of the first three values of each vector is orthogonal to both.
            let [u, v] = vectors.each_ref().map(|vector| &vector.0);
            let mut input = blobs[position].clone();
            for (i, symbol) in input.as_chunks_mut::<SYMBOL_BYTES>().0[..3].iter_mut().enumerate() {
                let (j, k) = ((i + 1) % 3, (i + 2) % 3);
                let error = u[j] * v[k] + u[k] * v[j];
                *symbol = (FieldElement::from_bytes(*symbol) + error).to_bytes();
            }
            assert!(vectors.iter().all(|vector| vector.contains(&input)));
            let mut roots = roots;
            roots[position] = blob_commitment(&input);
            let mut blobs = blobs.each_ref().map(|blob| &**blob);
            blobs[position] = &input;
            assert!(!verify_batch(&roots, &blobs), "{position} {}", known.len());
        }
    }

    #[test]
    fn public_input_hash_vectors() {
        assert_eq!(public_input_hash(&batch().1), b256(&vectors("public_input_hash")));
        assert_eq!(public_input_hash(&[]), b256(&vectors("public_input_hash_empty")));
    }
}
