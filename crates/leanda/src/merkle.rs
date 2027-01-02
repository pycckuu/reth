//! SHAKE256 Merkle commitments over the cells of an extended blob, and the challenges derived from
//! a batch of blob commitments.

use crate::{
    FieldElement, BLOB_BATCH_DOMAIN_V1, BYTES_PER_EXTENDED_BLOB, CELL_BYTES, HASH_BYTES,
    LEANDA_CHALLENGE_V1, LEANDA_PUBLIC_INPUT_V1, MERKLE_DEPTH, MERKLE_LEAF_DOMAIN_V1,
    MERKLE_NODE_DOMAIN_V1, NUMBER_OF_COLUMNS, NUM_CHALLENGES, SYMBOL_BYTES,
};
use alloc::vec::Vec;
use alloy_primitives::FixedBytes;
use core::array;
use sha3::{
    digest::{ExtendableOutput, Update},
    Shake256,
};

/// A `LeanDA` hash, written `shake256(input)` in these docs: the first [`HASH_BYTES`] bytes of the
/// SHAKE256 output over `input`.
pub type Digest = FixedBytes<HASH_BYTES>;

/// Returns the leaf hash of a cell: `shake256(MERKLE_LEAF_DOMAIN_V1 || cell)`.
pub fn leaf_hash(cell: &[u8; CELL_BYTES]) -> Digest {
    let mut hasher = Shake256::default();
    hasher.update(&MERKLE_LEAF_DOMAIN_V1);
    hasher.update(cell);
    finalize(hasher)
}

/// Returns the hash of an inner node: `shake256(MERKLE_NODE_DOMAIN_V1 || left || right)`.
pub fn node_hash(left: &Digest, right: &Digest) -> Digest {
    let mut hasher = Shake256::default();
    hasher.update(&MERKLE_NODE_DOMAIN_V1);
    hasher.update(left.as_slice());
    hasher.update(right.as_slice());
    finalize(hasher)
}

/// Returns the Merkle root over the [`NUMBER_OF_COLUMNS`] cells of an extended blob, where cell
/// `c` is bytes `c * CELL_BYTES..(c + 1) * CELL_BYTES`.
pub fn blob_commitment(extended: &[u8; BYTES_PER_EXTENDED_BLOB]) -> Digest {
    merkle_nodes(extended)[1]
}

/// Returns the [`MERKLE_DEPTH`] sibling hashes from the leaf of cell `column` up to the root, or
/// `None` if `column >= NUMBER_OF_COLUMNS`.
///
/// The sibling at level `k` is the node at index `(column >> k) ^ 1` of that level.
pub fn cell_path(
    extended: &[u8; BYTES_PER_EXTENDED_BLOB],
    column: usize,
) -> Option<[Digest; MERKLE_DEPTH]> {
    if column >= NUMBER_OF_COLUMNS {
        return None;
    }
    let nodes = merkle_nodes(extended);
    // Leaf `column` is node `NUMBER_OF_COLUMNS + column`, and the sibling of node `i` is `i ^ 1`.
    Some(array::from_fn(|level| nodes[((NUMBER_OF_COLUMNS + column) >> level) ^ 1]))
}

/// Returns the root reached by hashing `leaf` up through the siblings in `path`.
///
/// Bit `k` of `column` clear means the node at level `k` is a left child. Only the low
/// [`MERKLE_DEPTH`] bits of `column` are read, so this never panics; use [`verify_cell`] to also
/// reject columns out of range.
pub fn root_from_path(leaf: Digest, column: usize, path: &[Digest; MERKLE_DEPTH]) -> Digest {
    path.iter().enumerate().fold(leaf, |node, (level, sibling)| {
        if (column >> level) & 1 == 0 {
            node_hash(&node, sibling)
        } else {
            node_hash(sibling, &node)
        }
    })
}

/// Returns `true` if `cell` is cell `column` of the blob committed to by `root`, as proven by
/// `path`.
///
/// Returns `false` if `column >= NUMBER_OF_COLUMNS` or the path does not lead to `root`.
pub fn verify_cell(
    root: &Digest,
    column: usize,
    cell: &[u8; CELL_BYTES],
    path: &[Digest; MERKLE_DEPTH],
) -> bool {
    column < NUMBER_OF_COLUMNS && root_from_path(leaf_hash(cell), column, path) == *root
}

/// Encodes a list of blob commitments as the little-endian `u64` count followed by the roots in
/// order. Repeated roots are kept, and the list may be empty.
///
/// # Panics
///
/// Panics if the encoding is longer than `isize::MAX` bytes. On a 32-bit target, 53,687,091 roots
/// are enough for that.
pub fn encode_blob_commitments(roots: &[Digest]) -> Vec<u8> {
    let mut encoding = Vec::with_capacity(size_of::<u64>() + roots.len() * HASH_BYTES);
    encode_with(roots, |piece| encoding.extend_from_slice(piece));
    encoding
}

/// Returns the batch commitment: `shake256(BLOB_BATCH_DOMAIN_V1 || encoding)`, where `encoding` is
/// [`encode_blob_commitments`] of `roots`.
pub fn batch_commitment(roots: &[Digest]) -> Digest {
    finalize(encoding_hasher(BLOB_BATCH_DOMAIN_V1, roots))
}

/// Returns the challenge seed: `shake256(LEANDA_CHALLENGE_V1 || encoding)`, where `encoding` is
/// [`encode_blob_commitments`] of `roots`.
///
/// The [`challenges`] are the first `NUM_CHALLENGES * SYMBOL_BYTES` bytes of the same SHAKE256
/// output, so decode them from that output, not from the seed.
pub fn challenge_seed(roots: &[Digest]) -> Digest {
    finalize(encoding_hasher(LEANDA_CHALLENGE_V1, roots))
}

/// Returns the challenges: consecutive [`SYMBOL_BYTES`]-byte pieces of the SHAKE256 output over
/// `LEANDA_CHALLENGE_V1 || encoding`, where `encoding` is [`encode_blob_commitments`] of `roots`.
///
/// [`challenge_seed`] is the first [`HASH_BYTES`] bytes of the same output.
pub fn challenges(roots: &[Digest]) -> [FieldElement; NUM_CHALLENGES] {
    let mut symbols = [[0; SYMBOL_BYTES]; NUM_CHALLENGES];
    encoding_hasher(LEANDA_CHALLENGE_V1, roots).finalize_xof_into(symbols.as_flattened_mut());
    symbols.map(FieldElement::from_bytes)
}

/// Returns the public input: [`batch_commitment`] followed by [`challenge_seed`].
///
/// The bytes are concatenated, not hashed. [`public_input_hash`] hashes them under
/// [`LEANDA_PUBLIC_INPUT_V1`].
pub fn public_input(roots: &[Digest]) -> [u8; 2 * HASH_BYTES] {
    batch_commitment(roots).concat_const(challenge_seed(roots)).0
}

/// Returns the public input hash: `shake256(LEANDA_PUBLIC_INPUT_V1 || input)`, where `input` is
/// [`public_input`] of `roots`.
pub fn public_input_hash(roots: &[Digest]) -> Digest {
    let mut hasher = Shake256::default();
    hasher.update(&LEANDA_PUBLIC_INPUT_V1);
    hasher.update(&public_input(roots));
    finalize(hasher)
}

/// Builds the Merkle tree of an extended blob in heap order: node `1` is the root, node `i` has
/// children `2 * i` and `2 * i + 1`, leaf `c` is node `NUMBER_OF_COLUMNS + c`, and node `0` is
/// unused.
fn merkle_nodes(extended: &[u8; BYTES_PER_EXTENDED_BLOB]) -> [Digest; 2 * NUMBER_OF_COLUMNS] {
    let mut nodes = [Digest::ZERO; 2 * NUMBER_OF_COLUMNS];
    // `BYTES_PER_EXTENDED_BLOB == NUMBER_OF_COLUMNS * CELL_BYTES` is asserted in the crate root.
    let (cells, _) = extended.as_chunks::<CELL_BYTES>();
    for (node, cell) in nodes[NUMBER_OF_COLUMNS..].iter_mut().zip(cells) {
        *node = leaf_hash(cell);
    }
    for i in (1..NUMBER_OF_COLUMNS).rev() {
        nodes[i] = node_hash(&nodes[2 * i], &nodes[2 * i + 1]);
    }
    nodes
}

/// Returns a hasher that has absorbed `domain` followed by [`encode_blob_commitments`] of `roots`.
fn encoding_hasher(domain: [u8; 4], roots: &[Digest]) -> Shake256 {
    let mut hasher = Shake256::default();
    hasher.update(&domain);
    encode_with(roots, |piece| hasher.update(piece));
    hasher
}

/// Passes the encoding of `roots` to `sink` piece by piece.
fn encode_with(roots: &[Digest], mut sink: impl FnMut(&[u8])) {
    // `usize::BITS <= u64::BITS` is asserted in the crate root, so the cast keeps every bit.
    sink(&(roots.len() as u64).to_le_bytes());
    for root in roots {
        sink(root.as_slice());
    }
}

/// Returns the first [`HASH_BYTES`] bytes of the SHAKE256 output of `hasher`.
fn finalize(hasher: Shake256) -> Digest {
    let mut output = Digest::ZERO;
    hasher.finalize_xof_into(output.as_mut_slice());
    output
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rs::tests::{digest, symbol};
    use alloc::{boxed::Box, string::ToString, vec};
    use alloy_primitives::hex;
    use serde_json::Value;

    /// The columns every vector blob has leaves and paths for.
    const COLUMNS: [usize; 6] = [0, 1, 2, 63, 64, 127];

    fn vectors(key: &str) -> Value {
        let mut all =
            serde_json::from_str::<Value>(include_str!("../testdata/merkle.json")).unwrap();
        all[key].take()
    }

    fn roots(value: &Value) -> Vec<Digest> {
        value.as_array().unwrap().iter().map(digest).collect()
    }

    fn path(value: &Value) -> [Digest; MERKLE_DEPTH] {
        assert_eq!(value.as_array().unwrap().len(), MERKLE_DEPTH);
        array::from_fn(|level| digest(&value[level]))
    }

    fn elements(value: &Value) -> [FieldElement; NUM_CHALLENGES] {
        assert_eq!(value.as_array().unwrap().len(), NUM_CHALLENGES);
        array::from_fn(|i| FieldElement::from_bytes(symbol(&value[i])))
    }

    fn seed(blob: &Value) -> u8 {
        u8::try_from(blob["seed"].as_u64().unwrap()).unwrap()
    }

    const fn cell(blob: &[u8; BYTES_PER_EXTENDED_BLOB], column: usize) -> &[u8; CELL_BYTES] {
        &blob.as_chunks::<CELL_BYTES>().0[column]
    }

    /// Returns a stand-in for an extended blob: the first [`BYTES_PER_EXTENDED_BLOB`] bytes of the
    /// SHAKE256 output over `b"extended" || [seed]`. Its second half is not the extension of its
    /// first half, but the Merkle functions accept any bytes of this size. It is built on the heap
    /// because it is 192 KiB.
    fn extended_blob(seed: u8) -> Box<[u8; BYTES_PER_EXTENDED_BLOB]> {
        let mut blob = vec![0; BYTES_PER_EXTENDED_BLOB];
        let mut hasher = Shake256::default();
        hasher.update(b"extended");
        hasher.update(&[seed]);
        hasher.finalize_xof_into(&mut blob);
        Box::<[u8; BYTES_PER_EXTENDED_BLOB]>::try_from(blob).unwrap()
    }

    /// Asserts every hash of `roots` stored in `vector`.
    fn assert_hashes(roots: &[Digest], vector: &Value) {
        assert_eq!(batch_commitment(roots), digest(&vector["batch_commitment"]));
        assert_eq!(challenge_seed(roots), digest(&vector["challenge_seed"]));
        assert_eq!(challenges(roots), elements(&vector["challenges"]));
        assert_eq!(public_input_hash(roots), digest(&vector["public_input_hash"]));
    }

    #[test]
    fn zero_extended_blob_root() {
        let zero = Box::<[u8; BYTES_PER_EXTENDED_BLOB]>::try_from(vec![0; BYTES_PER_EXTENDED_BLOB])
            .unwrap();
        assert_eq!(blob_commitment(&zero), digest(&vectors("zero_extended_blob_root")));
    }

    #[test]
    fn blob_vectors() {
        let blobs = vectors("blobs");
        let blobs = blobs.as_array().unwrap();
        assert_eq!(blobs.len(), 3);
        for vector in blobs {
            for key in ["leaves", "paths"] {
                let mut columns = vector[key]
                    .as_object()
                    .unwrap()
                    .keys()
                    .map(|column| column.parse().unwrap())
                    .collect::<Vec<usize>>();
                columns.sort_unstable();
                assert_eq!(columns, COLUMNS);
            }

            let blob = extended_blob(seed(vector));
            let root = blob_commitment(&blob);
            assert_eq!(root, digest(&vector["root"]));

            for column in COLUMNS {
                let key = column.to_string();
                let cell = cell(&blob, column);
                let leaf = leaf_hash(cell);
                let path = path(&vector["paths"][&key]);
                assert_eq!(leaf, digest(&vector["leaves"][&key]));
                assert_eq!(cell_path(&blob, column), Some(path));
                assert_eq!(root_from_path(leaf, column, &path), root);
                assert!(verify_cell(&root, column, cell, &path));
            }
        }
    }

    #[test]
    fn batch_vectors() {
        let batches = vectors("batches");
        let batches = batches.as_array().unwrap();
        assert_eq!(batches.len(), 4);
        assert!(batches.iter().any(|batch| batch["roots"].as_array().unwrap().is_empty()));
        assert!(batches
            .iter()
            .any(|batch| roots(&batch["roots"]).windows(2).any(|w| w[0] == w[1])));
        for batch in batches {
            let roots = roots(&batch["roots"]);
            let encoding = hex::decode(batch["encoding"].as_str().unwrap()).unwrap();
            assert_eq!(encode_blob_commitments(&roots), encoding);
            assert_eq!(batch_commitment(&roots), digest(&batch["batch_commitment"]));
        }
    }

    #[test]
    fn challenge_vectors() {
        let blobs = vectors("blobs");
        let blob_roots =
            blobs.as_array().unwrap().iter().map(|blob| digest(&blob["root"])).collect::<Vec<_>>();
        assert_eq!(blob_roots, roots(&vectors("batches")[1]["roots"]));

        assert_eq!(challenge_seed(&blob_roots), digest(&vectors("challenge_seed_for_3_roots")));
        assert_eq!(challenges(&blob_roots), elements(&vectors("challenges_for_3_roots")));
        assert_eq!(
            public_input_hash(&blob_roots),
            digest(&vectors("public_input_hash_for_3_roots"))
        );
    }

    /// `lean-da` publishes these values itself. They depend on the roots alone, not on the cell
    /// size.
    #[test]
    fn lean_da_published_vectors() {
        let published = vectors("lean_da_published");
        assert_hashes(&roots(&published["roots"]), &published);
    }

    /// Seven roots take three SHAKE256 blocks. Every other vector batch fits in one.
    #[test]
    fn seven_root_vectors() {
        let vector = vectors("seven_roots");
        let roots = roots(&vector["roots"]);
        assert_eq!(roots.len(), 7);
        let encoding = hex::decode(vector["encoding"].as_str().unwrap()).unwrap();
        assert_eq!(encode_blob_commitments(&roots), encoding);
        assert_hashes(&roots, &vector);
    }

    #[test]
    fn public_input_is_batch_commitment_then_challenge_seed() {
        for batch in vectors("batches").as_array().unwrap() {
            let roots = roots(&batch["roots"]);
            let input = public_input(&roots);
            assert_eq!(input.len(), 80);
            assert_eq!(input[..40], batch_commitment(&roots)[..]);
            assert_eq!(input[40..], challenge_seed(&roots)[..]);
        }
    }

    #[test]
    fn challenges_start_with_challenge_seed() {
        for batch in vectors("batches").as_array().unwrap() {
            let roots = roots(&batch["roots"]);
            let encodings = challenges(&roots).map(FieldElement::to_bytes);
            assert_eq!(encodings.as_flattened()[..HASH_BYTES], challenge_seed(&roots)[..]);
        }
    }

    #[test]
    fn verify_cell_rejects_tampering() {
        for vector in vectors("blobs").as_array().unwrap() {
            let blob = extended_blob(seed(vector));
            let root = digest(&vector["root"]);
            for column in COLUMNS {
                let path = path(&vector["paths"][&column.to_string()]);
                let mut cell = *cell(&blob, column);
                assert!(verify_cell(&root, column, &cell, &path));

                let mut swapped = path;
                swapped.swap(0, 1);
                assert!(!verify_cell(&root, column, &cell, &swapped));
                assert!(!verify_cell(&root, column ^ 1, &cell, &path));

                // Comparing only the first 32 bytes of the root, or skipping byte 0, must fail.
                for byte in [0, HASH_BYTES - 1] {
                    let mut root = root;
                    root[byte] ^= 1;
                    assert!(!verify_cell(&root, column, &cell, &path));
                }

                cell[0] ^= 0xff;
                assert!(!verify_cell(&root, column, &cell, &path));
            }
        }
    }

    #[test]
    fn every_column_round_trips() {
        // The vector columns all have equal bits 2 and 3, so check every column, using a blob whose
        // cells are all distinct.
        let blob = extended_blob(0);
        let root = blob_commitment(&blob);
        for column in 0..NUMBER_OF_COLUMNS {
            let path = cell_path(&blob, column).unwrap();
            assert!(verify_cell(&root, column, cell(&blob, column), &path));
        }
    }

    #[test]
    fn out_of_range_column() {
        let blob = extended_blob(0);
        let root = blob_commitment(&blob);
        // Each column has the same low `MERKLE_DEPTH` bits as its alias.
        for (column, alias) in [(NUMBER_OF_COLUMNS, 0), (usize::MAX, NUMBER_OF_COLUMNS - 1)] {
            assert_eq!(cell_path(&blob, column), None);
            let cell = cell(&blob, alias);
            let path = cell_path(&blob, alias).unwrap();
            // The alias's path still rebuilds the root, so only the range check rejects it.
            assert_eq!(root_from_path(leaf_hash(cell), column, &path), root);
            assert!(!verify_cell(&root, column, cell, &path));
        }
    }
}
