//! Reed-Solomon membership check of extended blobs, and the `LeanDA` batch check built on it.

use crate::{
    blob_commitment, challenges, rs::fft, Digest, FieldElement, BYTES_PER_EXTENDED_BLOB,
    SYMBOLS_PER_BLOB, SYMBOLS_PER_EXTENDED_BLOB, SYMBOL_BYTES,
};
use alloc::{boxed::Box, vec};

/// The values of `L_z` at the [`SYMBOLS_PER_EXTENDED_BLOB`] evaluation points of an extended blob,
/// in symbol order, for one challenge `z`. This vector is orthogonal to every extended blob.
///
/// `L_z(x)` is the product of `1 + z^(2^j) * shat_j(x)` over `j < 12`, where `shat_j` is the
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
    /// passes for up to 4095 of the `2^192` challenges. An input built for a known challenge can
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
/// at the same position, and every blob passes [`MembershipVector::contains`] for all
/// [`challenges`] of `roots`. An empty batch passes.
///
/// This is the statement that the leanVM guest proves, except that the guest compares the
/// [`batch_commitment`](crate::batch_commitment) of the roots instead of each root. Block import
/// does not need it: a node that has the blobs extends them itself and compares the roots.
///
/// The challenges are derived from the ordered list of `roots`. The roots are taken as given: the
/// caller must check them against the commitments it expects. The cost grows with the number of
/// blobs, which is not limited here.
pub fn verify_batch(roots: &[Digest], blobs: &[&[u8; BYTES_PER_EXTENDED_BLOB]]) -> bool {
    if roots.len() != blobs.len() ||
        roots.iter().zip(blobs).any(|(root, blob)| blob_commitment(blob) != *root)
    {
        return false;
    }
    let vectors = challenges(roots).map(MembershipVector::new);
    blobs.iter().all(|blob| vectors.iter().all(|vector| vector.contains(blob)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        extend_blob, k_mul, public_input_hash,
        rs::{
            normalizers, subspace,
            tests::{blob, digest, shake256, symbol, zero_blob},
        },
        BYTES_PER_BLOB, HASH_BYTES, NUM_CHALLENGES,
    };
    use alloc::vec::Vec;
    use core::array;
    use serde_json::Value;

    fn vectors(key: &str) -> Value {
        let mut all =
            serde_json::from_str::<Value>(include_str!("../testdata/membership.json")).unwrap();
        all[key].take()
    }

    /// Returns the extended blobs of seeds 0, 1 and 2, and their roots, which match the vectors.
    fn batch() -> ([Box<[u8; BYTES_PER_EXTENDED_BLOB]>; 3], [Digest; 3]) {
        let blobs = [0, 1, 2].map(|seed| extend_blob(&blob(seed)));
        let roots = blobs.each_ref().map(|blob| blob_commitment(blob));
        let expected = vectors("roots");
        assert_eq!(expected.as_array().unwrap().iter().map(digest).collect::<Vec<_>>(), roots);
        (blobs, roots)
    }

    /// Returns the extended blobs of seeds 0 to 6 and their roots.
    fn seven_blobs() -> ([Box<[u8; BYTES_PER_EXTENDED_BLOB]>; 7], [Digest; 7]) {
        let blobs = [0, 1, 2, 3, 4, 5, 6].map(|seed| extend_blob(&blob(seed)));
        let roots = blobs.each_ref().map(|blob| blob_commitment(blob));
        (blobs, roots)
    }

    /// Returns the membership vectors for the challenges in the vectors.
    fn membership_vectors() -> [MembershipVector; NUM_CHALLENGES] {
        let cases = vectors("challenges");
        assert_eq!(cases.as_array().unwrap().len(), NUM_CHALLENGES);
        array::from_fn(|i| MembershipVector::new(FieldElement::from_bytes(symbol(&cases[i]["z"]))))
    }

    /// Asserts that `extended` fails every challenge with the inner products in `expected`.
    fn assert_rejected(extended: &[u8; BYTES_PER_EXTENDED_BLOB], expected: &Value) {
        assert_eq!(expected.as_array().unwrap().len(), NUM_CHALLENGES);
        for (i, vector) in membership_vectors().iter().enumerate() {
            assert_eq!(vector.inner_product(extended).to_bytes(), symbol(&expected[i]), "{i}");
            assert!(!vector.contains(extended), "{i}");
        }
    }

    /// Asserts the `count` values of `vector` sampled in `samples`, keyed by position.
    fn assert_samples(vector: &MembershipVector, samples: &Value, count: usize) {
        let samples = samples.as_object().unwrap();
        assert_eq!(samples.len(), count);
        for (position, value) in samples {
            let position = position.parse::<usize>().unwrap();
            assert_eq!(vector.0[position].to_bytes(), symbol(value), "{position}");
        }
    }

    #[test]
    fn dual_vectors() {
        let cases = vectors("challenges");
        let cases = cases.as_array().unwrap();
        let expected = challenges(&batch().1).map(|challenge| challenge.to_bytes());
        assert_eq!(cases.iter().map(|case| symbol(&case["z"])).collect::<Vec<_>>(), expected);
        for (case, vector) in cases.iter().zip(membership_vectors()) {
            assert_samples(&vector, &case["dual"], 7);
            let bytes = vector.0.iter().flat_map(|value| value.to_bytes()).collect::<Vec<_>>();
            assert_eq!(bytes.len(), BYTES_PER_EXTENDED_BLOB);
            assert_eq!(shake256(&bytes), digest(&case["dual_shake256"]));
        }
    }

    /// `lean-da` publishes these values itself, for blobs of twice the size. At positions below
    /// 4096 they are the same here.
    #[test]
    fn lean_da_dual_vectors() {
        let published = vectors("lean_da_dual");
        let z = FieldElement::from_bytes(symbol(&published["z"]));
        assert_samples(&MembershipVector::new(z), &published["dual"], 4);
    }

    #[test]
    fn vector_matches_product_form() {
        let layers = SYMBOLS_PER_BLOB.ilog2() as usize;
        let (normalizers, inverses) = normalizers(layers);
        let one = FieldElement::from_index(1);
        for challenge in challenges(&batch().1) {
            let vector = MembershipVector::new(challenge);
            for position in [1, 100, 4095, 4096, 8191] {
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

    /// Adding 1 to the second half adds `shat_12`, which has degree 4096, the lowest degree that is
    /// not in the code.
    #[test]
    fn rejects_degree_4096() {
        let mut extended = extend_blob(&blob(0));
        for symbol in extended[BYTES_PER_BLOB..].as_chunks_mut::<SYMBOL_BYTES>().0 {
            symbol[0] ^= 1;
        }
        assert_rejected(&extended, &vectors("degree_4096")["inner_products"]);
    }

    #[test]
    fn verify_batch_accepts_valid_batches() {
        let (blobs, roots) = seven_blobs();
        let blobs = blobs.each_ref().map(|blob| &**blob);
        for count in 0..=7 {
            assert!(verify_batch(&roots[..count], &blobs[..count]), "{count}");
        }
    }

    #[test]
    fn verify_batch_checks_every_position() {
        let (blobs, roots) = seven_blobs();
        let valid = blobs.each_ref().map(|blob| &**blob);
        for position in 0..7 {
            let mut bad = blobs[position].clone();
            // Bit 0 of limb 0, 1 or 2 of symbol 0. Every membership vector is 1 at symbol 0, so the
            // inner products are nonzero only in that limb.
            bad[8 * (position % 3)] ^= 1;
            let mut roots = roots;
            roots[position] = blob_commitment(&bad);
            // Every blob is valid, so only the comparison of the roots can fail.
            assert!(!verify_batch(&roots, &valid), "wrong root at {position}");
            // Every root matches, so only the membership check can fail.
            let mut blobs = valid;
            blobs[position] = &bad;
            assert!(!verify_batch(&roots, &blobs), "bad blob at {position}");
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
        // Comparing only the first 32 bytes of the root, or skipping byte 0, must fail.
        for byte in [0, HASH_BYTES - 1] {
            let mut root = a;
            root[byte] ^= 1;
            assert!(!verify_batch(&[root], &blobs[..1]), "{byte}");
        }
    }

    /// The challenges must depend on every root. Each case replaces one blob with an input that
    /// passes the challenges of the `known` roots, which leave out the root of that input.
    #[test]
    fn verify_batch_derives_challenges_from_every_root() {
        let (blobs, roots) = seven_blobs();
        // Cut the list of roots short, or leave out one root. The cut to six leaves out the last.
        for (position, known) in (0..7)
            .map(|len| (6, roots[..len].to_vec()))
            .chain((0..6).map(|i| (i, [&roots[..i], &roots[i + 1..]].concat())))
        {
            let vectors = challenges(&known).map(MembershipVector::new);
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
            assert!(!verify_batch(&roots, &blobs), "{position}, {} known", known.len());
        }
    }

    #[test]
    fn public_input_hash_vectors() {
        assert_eq!(public_input_hash(&batch().1), digest(&vectors("public_input_hash")));
        assert_eq!(public_input_hash(&[]), digest(&vectors("public_input_hash_empty")));
    }
}
