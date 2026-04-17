//! Pure-Rust BCR graph. No PyO3 in this module; everything here is
//! unit-testable with `cargo test --no-default-features` without needing
//! a Python interpreter linked in.
//!
//! The public `BCRCache` type lives in `lib.rs` and is a thin PyO3 facade
//! over `BCRGraph`.

use std::collections::HashMap;
use std::io::Cursor;

/// Out-degree at which we switch a state from linear edge scan to a hash
/// index. Tunable; not a correctness parameter. See module docs in `lib.rs`.
pub const EDGE_SCAN_THRESHOLD: usize = 8;

/// Root state is always at index 0.
pub const ROOT: usize = 0;

/// Full 128-bit block hash. Both halves participate in equality so that a
/// 64-bit half-collision (which v1 would have silently accepted) is caught.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub struct Symbol128 {
    pub lo: u64,
    pub hi: u64,
}

impl Symbol128 {
    pub fn from_murmur3_x64_128(h128: u128) -> Self {
        Self {
            lo: h128 as u64,
            hi: (h128 >> 64) as u64,
        }
    }
}

/// Hash a block of u32 tokens using Murmur3 x64_128, seed=0.
///
/// **Why 128 bits and not 64?** v1 kept only the lower 64 bits. For a cache
/// of 2^32 blocks the 64-bit birthday collision probability is ~0.5. Using
/// the full 128 bits costs one extra u64 per edge and removes collisions
/// from the threat model at any realistic scale.
pub fn hash_block(block: &[u32]) -> Symbol128 {
    // SAFETY: u32 is POD at the Rust ABI level; reinterpret &[u32] as &[u8].
    let bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(
            block.as_ptr() as *const u8,
            block.len() * std::mem::size_of::<u32>(),
        )
    };
    let h = murmur3::murmur3_x64_128(&mut Cursor::new(bytes), 0)
        .expect("murmur3 over in-memory Cursor cannot fail");
    Symbol128::from_murmur3_x64_128(h)
}

#[derive(Clone, Default)]
pub struct StateData {
    pub first_edge: usize,
    pub num_edges: usize,
    pub value: Option<u64>,
    pub parent: usize,
    pub parent_edge_symbol: Option<Symbol128>,
    pub edge_index: Option<Box<HashMap<Symbol128, usize>>>,
    pub free: bool,
}

#[derive(Clone, Copy, Default)]
pub struct Edge {
    pub symbol: Symbol128,
    pub next_state: usize,
    pub dead: bool,
}

#[derive(Debug)]
pub enum GraphError {
    /// A concurrent mutator was detected via the writer guard.
    ConcurrentMutation,
    /// `block_size` was zero at construction time.
    ZeroBlockSize,
    /// `assert_invariants` detected a structural problem.
    InvariantViolated(String),
}

impl std::fmt::Display for GraphError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GraphError::ConcurrentMutation => write!(
                f,
                "BCRGraph: concurrent mutation detected. Wrap in a Mutex if you need multi-writer access."
            ),
            GraphError::ZeroBlockSize => write!(f, "BCRGraph: block_size must be >= 1"),
            GraphError::InvariantViolated(s) => write!(f, "BCRGraph invariant: {s}"),
        }
    }
}

impl std::error::Error for GraphError {}

/// BCR graph. All mutating methods increment a single-writer guard; any
/// reentrant/concurrent mutator will see the guard and return
/// [`GraphError::ConcurrentMutation`].
pub struct BCRGraph {
    pub block_size: usize,
    pub states: Vec<StateData>,
    pub edges: Vec<Edge>,
    pub value_to_state: HashMap<u64, usize>,
    pub free_holes: HashMap<usize, Vec<usize>>,
    pub free_states: Vec<usize>,
    writer_guard: u32,
    pub use_freelist: bool,
}

impl BCRGraph {
    pub fn new(block_size: usize, use_freelist: bool) -> Result<Self, GraphError> {
        if block_size == 0 {
            return Err(GraphError::ZeroBlockSize);
        }
        let mut states = Vec::with_capacity(1024);
        states.push(StateData {
            first_edge: 0,
            num_edges: 0,
            value: None,
            parent: ROOT,
            parent_edge_symbol: None,
            edge_index: None,
            free: false,
        });
        Ok(Self {
            block_size,
            states,
            edges: Vec::with_capacity(1024),
            value_to_state: HashMap::with_capacity(1024),
            free_holes: HashMap::new(),
            free_states: Vec::new(),
            writer_guard: 0,
            use_freelist,
        })
    }

    #[inline]
    fn begin_write(&mut self) -> Result<(), GraphError> {
        if self.writer_guard != 0 {
            return Err(GraphError::ConcurrentMutation);
        }
        self.writer_guard = 1;
        Ok(())
    }

    #[inline]
    fn end_write(&mut self) {
        self.writer_guard = 0;
    }

    fn alloc_state(&mut self, parent: usize, parent_edge_symbol: Symbol128) -> usize {
        if let Some(idx) = self.free_states.pop() {
            self.states[idx] = StateData {
                first_edge: 0,
                num_edges: 0,
                value: None,
                parent,
                parent_edge_symbol: Some(parent_edge_symbol),
                edge_index: None,
                free: false,
            };
            idx
        } else {
            let idx = self.states.len();
            self.states.push(StateData {
                first_edge: 0,
                num_edges: 0,
                value: None,
                parent,
                parent_edge_symbol: Some(parent_edge_symbol),
                edge_index: None,
                free: false,
            });
            idx
        }
    }

    pub fn find_edge(&self, state: usize, symbol: Symbol128) -> Option<usize> {
        let s = &self.states[state];
        if let Some(idx) = &s.edge_index {
            return idx.get(&symbol).copied();
        }
        let start = s.first_edge;
        let end = start + s.num_edges;
        for edge_idx in start..end {
            let e = &self.edges[edge_idx];
            if !e.dead && e.symbol == symbol {
                return Some(edge_idx);
            }
        }
        None
    }

    fn append_edge(&mut self, state: usize, new_edge: Edge) {
        let (old_start, old_count) = {
            let s = &self.states[state];
            (s.first_edge, s.num_edges)
        };

        if old_count == 0 {
            let mut placed_at: Option<usize> = None;
            if self.use_freelist {
                if let Some(holes) = self.free_holes.get_mut(&1) {
                    if let Some(hole) = holes.pop() {
                        self.edges[hole] = new_edge;
                        placed_at = Some(hole);
                    }
                }
            }
            let at = placed_at.unwrap_or_else(|| {
                let i = self.edges.len();
                self.edges.push(new_edge);
                i
            });
            let s = &mut self.states[state];
            s.first_edge = at;
            s.num_edges = 1;
            return;
        }

        if old_start + old_count == self.edges.len() {
            self.edges.push(new_edge);
            self.states[state].num_edges += 1;
            self.maybe_build_index(state);
            return;
        }

        let target_count = old_count + 1;
        if self.use_freelist {
            self.free_holes.entry(old_count).or_default().push(old_start);
        }

        let mut placed_at: Option<usize> = None;
        if self.use_freelist {
            if let Some(holes) = self.free_holes.get_mut(&target_count) {
                if let Some(hole) = holes.pop() {
                    for i in 0..old_count {
                        self.edges[hole + i] = self.edges[old_start + i];
                    }
                    self.edges[hole + old_count] = new_edge;
                    placed_at = Some(hole);
                }
            }
        }
        let at = placed_at.unwrap_or_else(|| {
            let i = self.edges.len();
            for e in 0..old_count {
                let edge = self.edges[old_start + e];
                self.edges.push(edge);
            }
            self.edges.push(new_edge);
            i
        });

        for i in 0..old_count {
            self.edges[old_start + i].dead = true;
        }

        let s = &mut self.states[state];
        s.first_edge = at;
        s.num_edges = target_count;
        s.edge_index = None;
        self.maybe_build_index(state);
    }

    fn maybe_build_index(&mut self, state: usize) {
        let s = &self.states[state];
        if s.num_edges <= EDGE_SCAN_THRESHOLD {
            return;
        }
        let start = s.first_edge;
        let end = start + s.num_edges;
        let mut idx: HashMap<Symbol128, usize> = HashMap::with_capacity(s.num_edges);
        for i in start..end {
            let e = &self.edges[i];
            if !e.dead {
                idx.insert(e.symbol, i);
            }
        }
        self.states[state].edge_index = Some(Box::new(idx));
    }

    fn splice_incoming_edge(&mut self, state: usize) {
        if state == ROOT {
            return;
        }
        let (parent, sym) = {
            let s = &self.states[state];
            (s.parent, s.parent_edge_symbol)
        };
        let sym = match sym {
            Some(s) => s,
            None => return,
        };
        let p = &self.states[parent];
        let start = p.first_edge;
        let end = start + p.num_edges;
        let mut found: Option<usize> = None;
        for i in start..end {
            let e = &self.edges[i];
            if !e.dead && e.symbol == sym && e.next_state == state {
                found = Some(i);
                break;
            }
        }
        if let Some(edge_idx) = found {
            self.edges[edge_idx].dead = true;
            let p_mut = &mut self.states[parent];
            if let Some(idx) = &mut p_mut.edge_index {
                idx.remove(&sym);
            }
            let live = (start..end).filter(|&i| !self.edges[i].dead).count();
            if live == 0 {
                if self.use_freelist && p_mut.num_edges > 0 {
                    self.free_holes
                        .entry(p_mut.num_edges)
                        .or_default()
                        .push(p_mut.first_edge);
                }
                p_mut.first_edge = 0;
                p_mut.num_edges = 0;
                p_mut.edge_index = None;
            }
        }
    }

    fn reclaim_state_if_unreachable(&mut self, state: usize) {
        if state == ROOT {
            return;
        }
        let (has_value, live_edges, parent) = {
            let s = &self.states[state];
            if s.free {
                return;
            }
            let live = {
                let start = s.first_edge;
                let end = start + s.num_edges;
                (start..end).filter(|&i| !self.edges[i].dead).count()
            };
            (s.value.is_some(), live, s.parent)
        };
        if has_value || live_edges > 0 {
            return;
        }
        self.splice_incoming_edge(state);
        let s = &mut self.states[state];
        s.free = true;
        s.value = None;
        s.first_edge = 0;
        s.num_edges = 0;
        s.edge_index = None;
        s.parent_edge_symbol = None;
        self.free_states.push(state);
        if parent != ROOT {
            self.reclaim_state_if_unreachable(parent);
        }
    }

    // --- Public mutating API ---------------------------------------------

    pub fn evict(&mut self, target_value: u64) -> Result<bool, GraphError> {
        self.begin_write()?;
        let out = match self.value_to_state.remove(&target_value) {
            Some(state_idx) => {
                self.states[state_idx].value = None;
                self.reclaim_state_if_unreachable(state_idx);
                true
            }
            None => false,
        };
        self.end_write();
        Ok(out)
    }

    pub fn insert(&mut self, tokens: &[u32], values: &[u64]) -> Result<usize, GraphError> {
        self.begin_write()?;
        let complete_blocks = tokens.len() / self.block_size;
        let num_values = std::cmp::min(complete_blocks, values.len());
        let mut current_state = ROOT;

        for i in 0..num_values {
            let start = i * self.block_size;
            let end = start + self.block_size;
            let block = &tokens[start..end];
            let symbol = hash_block(block);

            let next = self.find_edge(current_state, symbol);
            let target = match next {
                Some(edge_idx) => self.edges[edge_idx].next_state,
                None => {
                    let new_state = self.alloc_state(current_state, symbol);
                    self.append_edge(
                        current_state,
                        Edge {
                            symbol,
                            next_state: new_state,
                            dead: false,
                        },
                    );
                    new_state
                }
            };
            current_state = target;

            let prev = self.states[current_state].value;
            if let Some(p) = prev {
                if p != values[i] {
                    self.value_to_state.remove(&p);
                }
            }
            self.states[current_state].value = Some(values[i]);
            self.value_to_state.insert(values[i], current_state);
        }

        self.end_write();
        Ok(num_values)
    }

    pub fn match_prefix(&self, tokens: &[u32]) -> (usize, Vec<u64>) {
        let complete_blocks = tokens.len() / self.block_size;
        let mut matched_values = Vec::with_capacity(complete_blocks);
        let mut current_state = ROOT;
        let mut matched_blocks = 0;

        for i in 0..complete_blocks {
            let start = i * self.block_size;
            let end = start + self.block_size;
            let block = &tokens[start..end];
            let symbol = hash_block(block);

            let edge_idx = match self.find_edge(current_state, symbol) {
                Some(e) => e,
                None => break,
            };
            let next_state = self.edges[edge_idx].next_state;
            current_state = next_state;
            match self.states[next_state].value {
                Some(v) => {
                    matched_values.push(v);
                    matched_blocks += 1;
                }
                None => break,
            }
        }
        (matched_blocks * self.block_size, matched_values)
    }

    // --- Diagnostics -----------------------------------------------------

    pub fn state_count(&self) -> usize {
        self.states.len()
    }

    pub fn live_state_count(&self) -> usize {
        self.states.iter().filter(|s| !s.free).count()
    }

    pub fn edge_count(&self) -> usize {
        self.edges.len()
    }

    pub fn active_edge_count(&self) -> usize {
        let mut n = 0;
        for s in &self.states {
            if s.free {
                continue;
            }
            let start = s.first_edge;
            let end = start + s.num_edges;
            for i in start..end {
                if !self.edges[i].dead {
                    n += 1;
                }
            }
        }
        n
    }

    pub fn free_hole_capacity(&self) -> usize {
        self.free_holes
            .iter()
            .map(|(&size, slots)| size * slots.len())
            .sum()
    }

    pub fn free_state_count(&self) -> usize {
        self.free_states.len()
    }

    pub fn state_liveness(&self) -> f64 {
        let total = self.states.len();
        if total == 0 {
            return 1.0;
        }
        let live = total - self.free_states.len();
        (live as f64) / (total as f64)
    }

    pub fn get_edge_distribution(&self) -> HashMap<usize, usize> {
        let mut dist = HashMap::new();
        for s in &self.states {
            if s.free {
                continue;
            }
            if s.num_edges > 0 {
                *dist.entry(s.num_edges).or_insert(0) += 1;
            }
        }
        dist
    }

    pub fn assert_invariants(&self) -> Result<(), GraphError> {
        for (i, e) in self.edges.iter().enumerate() {
            if e.dead {
                continue;
            }
            if e.next_state >= self.states.len() {
                return Err(GraphError::InvariantViolated(format!(
                    "edge {i} -> state {} out of bounds",
                    e.next_state
                )));
            }
            if self.states[e.next_state].free {
                return Err(GraphError::InvariantViolated(format!(
                    "live edge {i} -> free state {} (v1 dangling-edge bug)",
                    e.next_state
                )));
            }
        }
        for (i, s) in self.states.iter().enumerate() {
            if s.free || i == ROOT {
                continue;
            }
            let sym = match s.parent_edge_symbol {
                Some(s) => s,
                None => {
                    return Err(GraphError::InvariantViolated(format!(
                        "non-root live state {i} has no parent edge symbol"
                    )));
                }
            };
            let p = &self.states[s.parent];
            let start = p.first_edge;
            let end = start + p.num_edges;
            let mut ok = false;
            for j in start..end {
                let e = &self.edges[j];
                if !e.dead && e.symbol == sym && e.next_state == i {
                    ok = true;
                    break;
                }
            }
            if !ok {
                return Err(GraphError::InvariantViolated(format!(
                    "state {i} claims parent {} but parent has no matching live edge",
                    s.parent
                )));
            }
        }
        for (&val, &state) in &self.value_to_state {
            let s = &self.states[state];
            if s.free {
                return Err(GraphError::InvariantViolated(format!(
                    "value_to_state[{val}] -> free state {state}"
                )));
            }
            match s.value {
                Some(v) if v == val => {}
                _ => {
                    return Err(GraphError::InvariantViolated(format!(
                        "value_to_state[{val}] -> state {state} but state.value = {:?}",
                        s.value
                    )));
                }
            }
        }
        Ok(())
    }
}

// --- Rust unit tests ---------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn splitmix64(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }

    fn random_block(rng: &mut u64, block_size: usize) -> Vec<u32> {
        let mut v = Vec::with_capacity(block_size);
        for _ in 0..block_size {
            let r = splitmix64(rng);
            v.push(r as u32);
            v.push((r >> 32) as u32);
        }
        v.truncate(block_size);
        v
    }

    #[test]
    fn hash_is_deterministic_and_full_128() {
        let block = vec![1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        let h1 = hash_block(&block);
        let h2 = hash_block(&block);
        assert_eq!(h1, h2);
        assert!(h1.lo != 0 || h1.hi != 0);
    }

    #[test]
    fn basic_insert_and_match() {
        let mut g = BCRGraph::new(4, true).unwrap();
        let tokens: Vec<u32> = (1..=8).collect();
        let n = g.insert(&tokens, &[100, 200]).unwrap();
        assert_eq!(n, 2);
        let (ml, mv) = g.match_prefix(&tokens);
        assert_eq!(ml, 8);
        assert_eq!(mv, vec![100, 200]);
        g.assert_invariants().unwrap();
    }

    #[test]
    fn evict_nonexistent_is_noop() {
        let mut g = BCRGraph::new(4, true).unwrap();
        g.insert(&[1, 2, 3, 4], &[100]).unwrap();
        assert_eq!(g.evict(999).unwrap(), false);
        g.assert_invariants().unwrap();
    }

    #[test]
    fn evict_returns_true_when_matched() {
        let mut g = BCRGraph::new(4, true).unwrap();
        g.insert(&[1, 2, 3, 4], &[100]).unwrap();
        assert_eq!(g.evict(100).unwrap(), true);
        g.assert_invariants().unwrap();
    }

    #[test]
    fn evict_reclaims_state_slot() {
        // The v1 bug. Repeated insert/evict cycles grew `states`
        // without bound in v1. v2 must keep `live_state_count()` bounded
        // and `state_count()` from growing more than a small constant.
        let mut g = BCRGraph::new(4, true).unwrap();
        let total_before = g.state_count();
        for i in 0..1000 {
            let tokens = vec![i as u32, (i + 1) as u32, (i + 2) as u32, (i + 3) as u32];
            g.insert(&tokens, &[i as u64]).unwrap();
            g.evict(i as u64).unwrap();
            g.assert_invariants().unwrap();
        }
        let total_after = g.state_count();
        assert_eq!(g.live_state_count(), 1, "only the root should remain live");
        assert!(
            total_after - total_before < 4,
            "state vec grew unboundedly: before={total_before} after={total_after}"
        );
    }

    #[test]
    fn evict_cascades_to_parent_when_childless() {
        let mut g = BCRGraph::new(4, true).unwrap();
        let tokens: Vec<u32> = (1..=8).collect();
        g.insert(&tokens, &[100, 200]).unwrap();
        g.evict(100).unwrap();
        g.assert_invariants().unwrap();
        assert!(
            g.live_state_count() >= 2,
            "state 1 stays live; it's on the path to state 2"
        );
        g.evict(200).unwrap();
        g.assert_invariants().unwrap();
        assert_eq!(g.live_state_count(), 1, "cascade should leave only root");
    }

    #[test]
    fn match_prefix_stops_at_evicted_intermediate() {
        let mut g = BCRGraph::new(4, true).unwrap();
        let tokens: Vec<u32> = (1..=12).collect();
        g.insert(&tokens, &[100, 200, 300]).unwrap();
        g.evict(200).unwrap();
        g.assert_invariants().unwrap();
        let (ml, mv) = g.match_prefix(&tokens);
        assert_eq!(ml, 4);
        assert_eq!(mv, vec![100]);
    }

    #[test]
    fn churn_keeps_live_state_count_bounded() {
        let mut g = BCRGraph::new(4, true).unwrap();
        let mut rng: u64 = 0xDEADBEEFCAFEBABE;
        for i in 0..10_000 {
            let block = random_block(&mut rng, 4);
            g.insert(&block, &[i as u64]).unwrap();
            g.evict(i as u64).unwrap();
        }
        g.assert_invariants().unwrap();
        assert_eq!(g.live_state_count(), 1);
    }

    #[test]
    fn hash_index_kicks_in_above_threshold() {
        let mut g = BCRGraph::new(4, true).unwrap();
        let n = EDGE_SCAN_THRESHOLD + 4;
        let mut all_tokens: Vec<Vec<u32>> = Vec::new();
        for i in 0..n {
            let tokens = vec![(i as u32) * 1000 + 1, 2, 3, 4];
            g.insert(&tokens, &[i as u64]).unwrap();
            all_tokens.push(tokens);
        }
        g.assert_invariants().unwrap();
        for (i, toks) in all_tokens.iter().enumerate() {
            let (ml, mv) = g.match_prefix(toks);
            assert_eq!(ml, 4);
            assert_eq!(mv, vec![i as u64]);
        }
        assert!(g.states[ROOT].edge_index.is_some());
    }

    #[test]
    fn collision_smoke_with_full_128_bit() {
        // Can't manufacture a real Murmur3-x64_128 collision on demand.
        // Smoke test: distinct random blocks → distinct Symbol128.
        let mut rng: u64 = 0x12345678DEADBEEF;
        let mut seen: std::collections::HashSet<Symbol128> = std::collections::HashSet::new();
        for _ in 0..100_000 {
            let b = random_block(&mut rng, 16);
            let h = hash_block(&b);
            assert!(seen.insert(h), "unexpected collision across distinct random blocks");
        }
    }

    #[test]
    fn reinsertion_after_evict_reuses_state_slot() {
        let mut g = BCRGraph::new(4, true).unwrap();
        g.insert(&[1, 2, 3, 4], &[100]).unwrap();
        let first_state_count = g.state_count();
        g.evict(100).unwrap();
        g.insert(&[1, 2, 3, 4], &[101]).unwrap();
        let second_state_count = g.state_count();
        assert_eq!(
            first_state_count, second_state_count,
            "second insert should reuse reclaimed state slot"
        );
        g.assert_invariants().unwrap();
    }

    #[test]
    fn overlapping_branches_coexist() {
        let mut g = BCRGraph::new(4, true).unwrap();
        g.insert(&[1, 2, 3, 4, 5, 6, 7, 8], &[100, 200]).unwrap();
        g.insert(&[1, 2, 3, 4, 9, 10, 11, 12], &[100, 300]).unwrap();
        g.assert_invariants().unwrap();
        let (ml1, mv1) = g.match_prefix(&[1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(ml1, 8);
        assert_eq!(mv1, vec![100, 200]);
        let (ml2, mv2) = g.match_prefix(&[1, 2, 3, 4, 9, 10, 11, 12]);
        assert_eq!(ml2, 8);
        assert_eq!(mv2, vec![100, 300]);
    }

    #[test]
    fn evicting_one_branch_does_not_affect_sibling() {
        // This is the specific v1 regression the reviewer flagged: under
        // churn, evicting one branch could render a sibling's state chain
        // unreachable due to fragmented indices. v2 must be immune.
        let mut g = BCRGraph::new(4, true).unwrap();
        g.insert(&[1, 2, 3, 4, 5, 6, 7, 8], &[100, 200]).unwrap();
        g.insert(&[1, 2, 3, 4, 9, 10, 11, 12], &[100, 300]).unwrap();
        g.evict(200).unwrap();
        g.assert_invariants().unwrap();
        let (ml, mv) = g.match_prefix(&[1, 2, 3, 4, 9, 10, 11, 12]);
        assert_eq!(ml, 8);
        assert_eq!(mv, vec![100, 300]);
    }

    #[test]
    fn single_writer_guard_allows_sequential_calls() {
        let mut g = BCRGraph::new(4, true).unwrap();
        g.insert(&[1, 2, 3, 4], &[1]).unwrap();
        g.insert(&[5, 6, 7, 8], &[2]).unwrap();
        g.evict(1).unwrap();
        g.assert_invariants().unwrap();
    }
}
