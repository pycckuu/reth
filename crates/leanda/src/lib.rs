//! EIP-8479 `LeanDA` data availability primitives.
//!
//! Holds the protocol constants, the binary field arithmetic that the `LeanDA` blob encoding is
//! built on, the systematic Reed-Solomon extension of a blob and its recovery from 64 or more
//! cells, the SHAKE256 Merkle commitments over the cells of an extended blob together with the
//! batch challenges derived from them, and the Reed-Solomon membership check that uses those
//! challenges.

#![doc(
    html_logo_url = "https://raw.githubusercontent.com/paradigmxyz/reth/main/assets/reth-docs.png",
    html_favicon_url = "https://avatars0.githubusercontent.com/u/97369466?s=256",
    issue_tracker_base_url = "https://github.com/paradigmxyz/reth/issues/"
)]
#![cfg_attr(not(test), warn(unused_crate_dependencies))]
#![cfg_attr(docsrs, feature(doc_cfg))]
#![no_std]

extern crate alloc;

mod field;
pub use field::{k_inv, k_mul, FieldElement};

mod membership;
pub use membership::{verify_batch, MembershipVector};

mod merkle;
pub use merkle::{
    batch_commitment, blob_commitment, cell_path, challenge_seed, challenges,
    encode_blob_commitments, leaf_hash, node_hash, public_input, public_input_hash, root_from_path,
    verify_cell, Digest,
};

mod rs;
pub use rs::{extend_blob, recover_extended_blob, RecoveryError};

/// Number of columns (cells) in an extended blob.
pub const NUMBER_OF_COLUMNS: usize = 128;

/// Version byte for the planned `BLOBHASH40` opcode.
pub const PQ_VERSION: u8 = 0x02;

/// Maximum number of blobs in one transaction.
pub const MAX_BLOBS_PER_TX: usize = 6;

/// Size of a blob in bytes.
pub const BYTES_PER_BLOB: usize = 98_304;

/// Size of a Reed-Solomon extended blob in bytes.
pub const BYTES_PER_EXTENDED_BLOB: usize = 196_608;

/// Size of one cell (column) of an extended blob in bytes.
pub const CELL_BYTES: usize = 1536;

/// Depth of the Merkle tree over the cells of an extended blob.
pub const MERKLE_DEPTH: usize = 7;

/// Size of a hash ([`Digest`]) in bytes.
pub const HASH_BYTES: usize = 40;

/// Identifier of the `LeanDA` commitment scheme.
pub const LEANDA_SCHEME: u8 = 0x12;

/// Domain separator for Merkle leaf hashes.
pub const MERKLE_LEAF_DOMAIN_V1: [u8; 4] = [0x17, 0, 0, 0];

/// Domain separator for Merkle inner node hashes.
pub const MERKLE_NODE_DOMAIN_V1: [u8; 4] = [0x18, 0, 0, 0];

/// Domain separator for the commitment over a batch of blobs.
pub const BLOB_BATCH_DOMAIN_V1: [u8; 4] = [0x14, 0, 0, 0];

/// Domain separator for the `LeanDA` challenge derivation.
pub const LEANDA_CHALLENGE_V1: [u8; 4] = [0x15, 0, 0, 0];

/// Domain separator for the `LeanDA` public input.
pub const LEANDA_PUBLIC_INPUT_V1: [u8; 4] = [0x16, 0, 0, 0];

/// Size of one field symbol ([`FieldElement`]) in bytes.
pub const SYMBOL_BYTES: usize = 24;

/// Number of symbols in a blob.
pub const SYMBOLS_PER_BLOB: usize = 4096;

/// Number of symbols in an extended blob.
pub const SYMBOLS_PER_EXTENDED_BLOB: usize = 8192;

/// Number of symbols in a cell.
pub const SYMBOLS_PER_CELL: usize = 64;

/// Number of challenges that a batch of blobs is checked against.
pub const NUM_CHALLENGES: usize = 2;

const _: () = {
    assert!(SYMBOL_BYTES == size_of::<FieldElement>());
    assert!(NUMBER_OF_COLUMNS == 1 << MERKLE_DEPTH);
    assert!(BYTES_PER_BLOB == SYMBOLS_PER_BLOB * SYMBOL_BYTES);
    assert!(BYTES_PER_EXTENDED_BLOB == SYMBOLS_PER_EXTENDED_BLOB * SYMBOL_BYTES);
    assert!(BYTES_PER_EXTENDED_BLOB == 2 * BYTES_PER_BLOB);
    assert!(BYTES_PER_EXTENDED_BLOB == NUMBER_OF_COLUMNS * CELL_BYTES);
    assert!(CELL_BYTES == SYMBOLS_PER_CELL * SYMBOL_BYTES);
    assert!(usize::BITS <= u64::BITS);
};
