//! Tests of the search for a root range to sample from: that it chooses in
//! proportion to weight, and that it stops early rather than looking at
//! every root range.

use dynamic_random_sampler::core::{chi_squared_from_counts, MutableTree, OptimizationConfig};
use rand::{Error, RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// A generator that counts how many values are drawn from it.
struct CountingRng {
    inner: ChaCha8Rng,
    draws: u64,
}

impl CountingRng {
    fn new(seed: u64) -> Self {
        Self {
            inner: ChaCha8Rng::seed_from_u64(seed),
            draws: 0,
        }
    }
}

impl RngCore for CountingRng {
    fn next_u32(&mut self) -> u32 {
        self.draws += 1;
        self.inner.next_u32()
    }

    fn next_u64(&mut self) -> u64 {
        self.draws += 1;
        self.inner.next_u64()
    }

    fn fill_bytes(&mut self, dest: &mut [u8]) {
        self.draws += 1;
        self.inner.fill_bytes(dest);
    }

    fn try_fill_bytes(&mut self, dest: &mut [u8]) -> Result<(), Error> {
        self.draws += 1;
        self.inner.try_fill_bytes(dest)
    }
}

/// Check by chi-squared test that sampling follows the given weights.
fn assert_samples_follow_weights(tree: &MutableTree, weights: &[f64], seed: u64) {
    let num_samples = 400_000;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut counts = vec![0_usize; weights.len()];
    for _ in 0..num_samples {
        counts[tree.sample(&mut rng).expect("there are positive weights")] += 1;
    }
    let result = chi_squared_from_counts(&counts, weights, num_samples);
    assert!(
        result.passes(1e-4),
        "samples do not follow the weights: {result:?}, counts {counts:?}"
    );
}

/// Weights giving roots on several levels: single elements with a range to
/// themselves, and groups of several sizes sharing one. The groups of four
/// and of two have totals in the same range, so share a parent on level 2.
fn mixed_weights() -> Vec<f64> {
    let mut weights = Vec::new();
    for (exponent, copies) in [(0, 1), (1, 4), (2, 2), (3, 40), (4, 2), (5, 1), (7, 70)] {
        for copy in 0..copies {
            weights.push(2.0_f64.powi(exponent) * (1.0 + f64::from(copy) / 100.0));
        }
    }
    weights
}

fn log_weights(weights: &[f64]) -> Vec<f64> {
    weights.iter().map(|w| w.log2()).collect()
}

#[test]
fn roots_on_several_levels_are_chosen_in_proportion_basic() {
    let weights = mixed_weights();
    let tree = MutableTree::new(log_weights(&weights));
    assert!(tree.level_count() >= 3);
    assert_samples_follow_weights(&tree, &weights, 1);
}

#[test]
fn roots_on_several_levels_are_chosen_in_proportion_optimized() {
    let weights = mixed_weights();
    let tree = MutableTree::new_optimized(log_weights(&weights));
    assert!(tree.level_count() >= 2);
    assert_samples_follow_weights(&tree, &weights, 2);
}

#[test]
fn roots_are_chosen_in_proportion_after_updates() {
    // A small degree bound with tolerance, so that updates leave weights
    // away from the interval of the range they are in, on several levels.
    let config = OptimizationConfig::new(0.4, 3);
    let mut weights = mixed_weights();
    let mut tree = MutableTree::with_config(log_weights(&weights), config);
    for (index, weight) in weights.iter_mut().enumerate() {
        #[allow(clippy::cast_precision_loss)]
        let factor = ((index % 7) as f64).mul_add(0.25, 0.65);
        *weight *= factor;
        tree.update(index, weight.log2());
    }
    assert_samples_follow_weights(&tree, &weights, 3);
}

#[test]
fn smaller_roots_are_still_chosen() {
    // The largest root holds under half the weight, so the search often
    // has to go past it.
    let weights = [8.0, 7.9, 3.9, 3.8, 1.9, 0.9, 0.4];
    for config in [OptimizationConfig::basic(), OptimizationConfig::optimized()] {
        let tree = MutableTree::with_config(log_weights(&weights), config);
        assert_samples_follow_weights(&tree, &weights, 4);
    }
}

#[test]
fn search_does_not_look_at_every_root() {
    // One element in each of 2000 ranges: 2000 root ranges on level 1.
    let log_weights: Vec<f64> = (-1000..1000).map(|j| f64::from(j) + 0.5).collect();
    for config in [OptimizationConfig::basic(), OptimizationConfig::optimized()] {
        let tree = MutableTree::with_config(log_weights.clone(), config);
        assert_eq!(tree.get_level(1).unwrap().root_count(), 2000);

        let samples = 10_000;
        let mut rng = CountingRng::new(5);
        for _ in 0..samples {
            assert!(tree.sample(&mut rng).is_some());
        }
        // Each root considered costs a draw, as does each attempt at
        // choosing an element from the root chosen.
        let draws_per_sample = rng.draws / samples;
        assert!(draws_per_sample < 12, "{draws_per_sample} draws per sample");
    }
}

#[test]
fn level_roots_match_range_degrees_after_updates() {
    let config = OptimizationConfig::new(0.4, 3);
    let mut tree = MutableTree::with_config(log_weights(&mixed_weights()), config);
    let mut rng = ChaCha8Rng::seed_from_u64(6);
    for _ in 0..2000 {
        let index = (rng.next_u32() as usize) % tree.len();
        match rng.next_u32() % 5 {
            0 => {
                tree.delete(index);
            }
            1 => {
                tree.insert(f64::from(rng.next_u32() % 80) / 8.0);
            }
            _ => {
                tree.update(index, f64::from(rng.next_u32() % 80) / 8.0);
            }
        }
        for level_number in 1..=tree.level_count() {
            let level = tree.get_level(level_number).unwrap();
            let roots: Vec<i32> = level.root_ranges().map(|(j, _)| j).collect();
            let expected: Vec<i32> = level
                .ranges()
                .filter(|(_, range)| config.is_root_degree(range.degree()))
                .map(|(j, _)| j)
                .collect();
            assert_eq!(roots, expected, "level {level_number}");
        }
    }
}
