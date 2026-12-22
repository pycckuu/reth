//! Keccak Merkle commitments over the cells of an extended blob, and the challenges derived from a
//! batch of blob commitments.

use crate::{
    FieldElement, BLOB_BATCH_DOMAIN_V1, BYTES_PER_EXTENDED_BLOB, CELL_BYTES, HASH_BYTES,
    LEANDA_CHALLENGE_V1, LEANDA_PUBLIC_INPUT_V1, MERKLE_DEPTH, MERKLE_LEAF_DOMAIN_V1,
    MERKLE_NODE_DOMAIN_V1, NUMBER_OF_COLUMNS, PQ_VERSION, SYMBOL_BYTES,
};
use alloc::vec::Vec;
use alloy_primitives::{Keccak256, B256};
use core::array;

/// Returns the leaf hash of a cell: `keccak256(MERKLE_LEAF_DOMAIN_V1 || cell)`.
pub fn leaf_hash(cell: &[u8; CELL_BYTES]) -> B256 {
    let mut hasher = Keccak256::new();
    hasher.update(MERKLE_LEAF_DOMAIN_V1);
    hasher.update(cell);
    hasher.finalize()
}

/// Returns the hash of an inner node: `keccak256(MERKLE_NODE_DOMAIN_V1 || left || right)`.
pub fn node_hash(left: &B256, right: &B256) -> B256 {
    let mut hasher = Keccak256::new();
    hasher.update(MERKLE_NODE_DOMAIN_V1);
    hasher.update(left);
    hasher.update(right);
    hasher.finalize()
}

/// Returns the Merkle root over the [`NUMBER_OF_COLUMNS`] cells of an extended blob, where cell
/// `c` is bytes `c * CELL_BYTES..(c + 1) * CELL_BYTES`.
pub fn blob_commitment(extended: &[u8; BYTES_PER_EXTENDED_BLOB]) -> B256 {
    merkle_nodes(extended)[1]
}

/// Returns the [`MERKLE_DEPTH`] sibling hashes from the leaf of cell `column` up to the root, or
/// `None` if `column >= NUMBER_OF_COLUMNS`.
///
/// The sibling at level `k` is the node at index `(column >> k) ^ 1` of that level.
pub fn cell_path(
    extended: &[u8; BYTES_PER_EXTENDED_BLOB],
    column: usize,
) -> Option<[B256; MERKLE_DEPTH]> {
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
pub fn root_from_path(leaf: B256, column: usize, path: &[B256; MERKLE_DEPTH]) -> B256 {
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
    root: &B256,
    column: usize,
    cell: &[u8; CELL_BYTES],
    path: &[B256; MERKLE_DEPTH],
) -> bool {
    column < NUMBER_OF_COLUMNS && root_from_path(leaf_hash(cell), column, path) == *root
}

/// Returns the versioned hash of a blob commitment: [`PQ_VERSION`] followed by bytes `1..32` of
/// `root`.
pub const fn versioned_hash(root: &B256) -> B256 {
    let mut hash = root.0;
    hash[0] = PQ_VERSION;
    B256::new(hash)
}

/// Encodes a list of blob commitments as the little-endian `u64` count followed by the roots in
/// order. Repeated roots are kept, and the list may be empty.
pub fn encode_blob_commitments(roots: &[B256]) -> Vec<u8> {
    let mut encoding = Vec::with_capacity(size_of::<u64>() + roots.len() * HASH_BYTES);
    encode_with(roots, |piece| encoding.extend_from_slice(piece));
    encoding
}

/// Returns the batch commitment: `keccak256(BLOB_BATCH_DOMAIN_V1 || encoding)`, where `encoding` is
/// [`encode_blob_commitments`] of `roots`.
pub fn batch_commitment(roots: &[B256]) -> B256 {
    hash_encoding(BLOB_BATCH_DOMAIN_V1, roots)
}

/// Returns the challenge seed: `keccak256(LEANDA_CHALLENGE_V1 || encoding)`, where `encoding` is
/// [`encode_blob_commitments`] of `roots`.
pub fn challenge_seed(roots: &[B256]) -> B256 {
    hash_encoding(LEANDA_CHALLENGE_V1, roots)
}

/// Returns the two challenges decoded from the halves of [`challenge_seed`]: bytes `0..16`, then
/// bytes `16..32`.
pub fn challenges(roots: &[B256]) -> [FieldElement; 2] {
    let seed = challenge_seed(roots);
    // The crate root asserts `HASH_BYTES == 32` and `SYMBOL_BYTES == 16`, so there are two halves.
    let (halves, _) = seed.as_chunks::<SYMBOL_BYTES>();
    [FieldElement::from_bytes(halves[0]), FieldElement::from_bytes(halves[1])]
}

/// Returns the public input: [`batch_commitment`] followed by [`challenge_seed`], whose halves are
/// the encodings of the [`challenges`].
///
/// The bytes are concatenated, not hashed. [`public_input_hash`] hashes them under
/// [`LEANDA_PUBLIC_INPUT_V1`].
pub fn public_input(roots: &[B256]) -> [u8; 2 * HASH_BYTES] {
    batch_commitment(roots).concat_const(challenge_seed(roots)).0
}

/// Returns the public input hash: `keccak256(LEANDA_PUBLIC_INPUT_V1 || input)`, where `input` is
/// [`public_input`] of `roots`.
pub fn public_input_hash(roots: &[B256]) -> B256 {
    let mut hasher = Keccak256::new();
    hasher.update(LEANDA_PUBLIC_INPUT_V1);
    hasher.update(public_input(roots));
    hasher.finalize()
}

/// Builds the Merkle tree of an extended blob in heap order: node `1` is the root, node `i` has
/// children `2 * i` and `2 * i + 1`, leaf `c` is node `NUMBER_OF_COLUMNS + c`, and node `0` is
/// unused.
fn merkle_nodes(extended: &[u8; BYTES_PER_EXTENDED_BLOB]) -> [B256; 2 * NUMBER_OF_COLUMNS] {
    let mut nodes = [B256::ZERO; 2 * NUMBER_OF_COLUMNS];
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

/// Hashes `domain` followed by [`encode_blob_commitments`] of `roots`.
fn hash_encoding(domain: [u8; 4], roots: &[B256]) -> B256 {
    let mut hasher = Keccak256::new();
    hasher.update(domain);
    encode_with(roots, |piece| hasher.update(piece));
    hasher.finalize()
}

/// Passes the encoding of `roots` to `sink` piece by piece.
fn encode_with(roots: &[B256], mut sink: impl FnMut(&[u8])) {
    // `usize::BITS <= u64::BITS` is asserted in the crate root, so the cast keeps every bit.
    sink(&(roots.len() as u64).to_le_bytes());
    for root in roots {
        sink(root.as_slice());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::{boxed::Box, string::ToString, vec};
    use alloy_primitives::{hex, keccak256};
    use serde_json::Value;

    /// The columns every vector blob has leaves and paths for.
    const COLUMNS: [usize; 6] = [0, 1, 2, 63, 64, 127];

    fn vectors(key: &str) -> Value {
        let mut all =
            serde_json::from_str::<Value>(include_str!("../testdata/merkle.json")).unwrap();
        all[key].take()
    }

    fn b256(value: &Value) -> B256 {
        value.as_str().unwrap().parse().unwrap()
    }

    fn roots(value: &Value) -> Vec<B256> {
        value.as_array().unwrap().iter().map(b256).collect()
    }

    fn path(value: &Value) -> [B256; MERKLE_DEPTH] {
        assert_eq!(value.as_array().unwrap().len(), MERKLE_DEPTH);
        array::from_fn(|level| b256(&value[level]))
    }

    fn seed(blob: &Value) -> u8 {
        u8::try_from(blob["seed"].as_u64().unwrap()).unwrap()
    }

    const fn cell(blob: &[u8; BYTES_PER_EXTENDED_BLOB], column: usize) -> &[u8; CELL_BYTES] {
        &blob.as_chunks::<CELL_BYTES>().0[column]
    }

    /// Returns the extended blob for `seed`: the concatenation over `i` of
    /// `keccak256([seed] || (i as u32).to_le_bytes())`. It is built on the heap because it is
    /// 256 KiB.
    fn extended_blob(seed: u8) -> Box<[u8; BYTES_PER_EXTENDED_BLOB]> {
        let mut blob = Vec::with_capacity(BYTES_PER_EXTENDED_BLOB);
        for i in 0..(BYTES_PER_EXTENDED_BLOB / HASH_BYTES) as u32 {
            let [a, b, c, d] = i.to_le_bytes();
            blob.extend_from_slice(keccak256([seed, a, b, c, d]).as_slice());
        }
        Box::<[u8; BYTES_PER_EXTENDED_BLOB]>::try_from(blob).unwrap()
    }

    #[test]
    fn zero_extended_blob_root() {
        let zero = Box::<[u8; BYTES_PER_EXTENDED_BLOB]>::try_from(vec![0; BYTES_PER_EXTENDED_BLOB])
            .unwrap();
        assert_eq!(blob_commitment(&zero), b256(&vectors("zero_extended_blob_root")));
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
            assert_eq!(root, b256(&vector["root"]));
            assert_eq!(versioned_hash(&root), b256(&vector["versioned_hash"]));

            for column in COLUMNS {
                let key = column.to_string();
                let cell = cell(&blob, column);
                let leaf = leaf_hash(cell);
                let path = path(&vector["paths"][&key]);
                assert_eq!(leaf, b256(&vector["leaves"][&key]));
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
            assert_eq!(batch_commitment(&roots), b256(&batch["batch_commitment"]));
        }
    }

    #[test]
    fn challenge_vectors() {
        let blobs = vectors("blobs");
        let blob_roots =
            blobs.as_array().unwrap().iter().map(|blob| b256(&blob["root"])).collect::<Vec<_>>();
        assert_eq!(blob_roots, roots(&vectors("batches")[1]["roots"]));

        assert_eq!(challenge_seed(&blob_roots), b256(&vectors("challenge_seed_for_3_roots")));
        let expected = vectors("challenges_for_3_roots");
        let expected = [0, 1].map(|half| {
            FieldElement::from_bytes(
                hex::decode_to_array(expected[half].as_str().unwrap()).unwrap(),
            )
        });
        assert_eq!(challenges(&blob_roots), expected);
        assert_eq!(
            public_input(&blob_roots),
            hex::decode_to_array(vectors("public_input_for_3_roots").as_str().unwrap()).unwrap()
        );
    }

    #[test]
    fn verify_cell_rejects_tampering() {
        for vector in vectors("blobs").as_array().unwrap() {
            let blob = extended_blob(seed(vector));
            let root = b256(&vector["root"]);
            for column in COLUMNS {
                let path = path(&vector["paths"][&column.to_string()]);
                let mut cell = *cell(&blob, column);
                assert!(verify_cell(&root, column, &cell, &path));

                let mut swapped = path;
                swapped.swap(0, 1);
                assert!(!verify_cell(&root, column, &cell, &swapped));
                assert!(!verify_cell(&root, column ^ 1, &cell, &path));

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
