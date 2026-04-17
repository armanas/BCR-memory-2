//! BCR prefix cache v2. See `core.rs` for the pure-Rust implementation and
//! the README for the list of fixes relative to v1.
//!
//! This file is a PyO3 facade over [`core::BCRGraph`]. All logic lives in
//! `core.rs` so it can be tested with `cargo test --no-default-features`
//! without linking against a Python interpreter.

mod core;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use std::collections::HashMap;

use crate::core::{BCRGraph, GraphError};

fn map_err(e: GraphError) -> PyErr {
    match e {
        GraphError::ZeroBlockSize => PyValueError::new_err(e.to_string()),
        GraphError::ConcurrentMutation | GraphError::InvariantViolated(_) => {
            PyRuntimeError::new_err(e.to_string())
        }
    }
}

/// Block-Compressed Representation prefix cache (v2).
///
/// Thread-safety contract:
/// * The native type is NOT `unsendable` — it can be shared across Python
///   threads as long as callers serialize mutations externally (e.g. via
///   `threading.Lock`, which is what `python/bcr_cache/__init__.py` does).
/// * The Rust core maintains a `writer_guard` and will raise
///   `RuntimeError` on reentrant/racy mutators.
/// * Readers (`match_prefix`) observe a consistent snapshot *between*
///   writer calls. Concurrent reader+writer is not safe; serialize both.
///
/// Two send safety invariants hold:
/// 1. All fields in [`core::BCRGraph`] are `Send` (plain data + hashmaps +
///    vecs of `Copy` types).
/// 2. No interior pointer escapes the Python boundary — PyO3 returns
///    copies for every accessor.
#[pyclass]
pub struct BCRCache {
    inner: BCRGraph,
}

// SAFETY: BCRGraph is a pure-data struct. We enforce single-writer at the
// Python level via threading.Lock (see python/bcr_cache/__init__.py) and
// via the Rust-side writer_guard. Sharing the Python object across threads
// without holding that lock is undefined behaviour, matching the contract
// documented above.
unsafe impl Send for BCRCache {}

#[pymethods]
impl BCRCache {
    #[new]
    #[pyo3(signature = (block_size, use_freelist=true))]
    fn new(block_size: usize, use_freelist: bool) -> PyResult<Self> {
        let inner = BCRGraph::new(block_size, use_freelist).map_err(map_err)?;
        Ok(Self { inner })
    }

    /// Evict the block identified by `target_value`. Returns `True` if
    /// a block was removed, `False` otherwise. See the module docstring
    /// in `core.rs` for the cascade semantics.
    fn evict(&mut self, target_value: u64) -> PyResult<bool> {
        self.inner.evict(target_value).map_err(map_err)
    }

    /// Insert tokens and their corresponding block values.
    /// Returns the number of blocks actually inserted.
    fn insert(&mut self, tokens: Vec<u32>, values: Vec<u64>) -> PyResult<usize> {
        self.inner.insert(&tokens, &values).map_err(map_err)
    }

    /// Longest contiguous prefix match. Returns `(matched_len, values)`.
    fn match_prefix(&self, tokens: Vec<u32>) -> (usize, Vec<u64>) {
        self.inner.match_prefix(&tokens)
    }

    fn state_count(&self) -> usize {
        self.inner.state_count()
    }

    fn live_state_count(&self) -> usize {
        self.inner.live_state_count()
    }

    fn edge_count(&self) -> usize {
        self.inner.edge_count()
    }

    fn active_edge_count(&self) -> usize {
        self.inner.active_edge_count()
    }

    fn free_hole_capacity(&self) -> usize {
        self.inner.free_hole_capacity()
    }

    fn free_state_count(&self) -> usize {
        self.inner.free_state_count()
    }

    fn state_liveness(&self) -> f64 {
        self.inner.state_liveness()
    }

    fn get_edge_distribution(&self) -> HashMap<usize, usize> {
        self.inner.get_edge_distribution()
    }

    fn assert_invariants(&self) -> PyResult<()> {
        self.inner.assert_invariants().map_err(map_err)
    }
}

/// PyO3 module entry point.
#[pymodule]
fn _native(_py: Python, m: &PyModule) -> PyResult<()> {
    m.add_class::<BCRCache>()?;
    m.add("EDGE_SCAN_THRESHOLD", core::EDGE_SCAN_THRESHOLD)?;
    Ok(())
}
