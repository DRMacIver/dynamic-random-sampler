//! Sampling must stay proportional to weight when the tolerance factor lets
//! a child's weight sit outside its range's nominal interval.

use dynamic_random_sampler::core::{MutableTree, OptimizationConfig};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Fraction of samples that pick element 0.
fn fraction_of_first(tree: &MutableTree, samples: u32) -> f64 {
    let mut rng = ChaCha8Rng::seed_from_u64(7);
    let hits = (0..samples)
        .filter(|_| tree.sample(&mut rng) == Some(0))
        .count();
    #[allow(clippy::cast_precision_loss)]
    let fraction = hits as f64 / f64::from(samples);
    fraction
}

#[test]
fn weight_above_nominal_interval_is_sampled_proportionally() {
    // Both elements start in range 2, which nominally covers [2, 4).
    let config = OptimizationConfig::new(0.4, 2);
    let mut tree = MutableTree::with_config(vec![2.0_f64.log2(), 2.0_f64.log2()], config);
    // 4.5 is above the nominal interval but within the tolerated [1.2, 4.8).
    assert!(!tree.would_require_parent_change(0, 4.5_f64.log2()));
    tree.update(0, 4.5_f64.log2());

    let fraction = fraction_of_first(&tree, 200_000);
    let expected = 4.5 / 6.5;
    assert!(
        (fraction - expected).abs() < 0.01,
        "element 0 sampled with frequency {fraction}, expected {expected}"
    );
}

#[test]
fn weight_below_nominal_interval_is_sampled_proportionally() {
    let config = OptimizationConfig::new(0.4, 2);
    let mut tree = MutableTree::with_config(vec![3.0_f64.log2(), 3.0_f64.log2()], config);
    // 1.3 is below the nominal interval but within the tolerated [1.2, 4.8).
    assert!(!tree.would_require_parent_change(0, 1.3_f64.log2()));
    tree.update(0, 1.3_f64.log2());

    let fraction = fraction_of_first(&tree, 200_000);
    let expected = 1.3 / 4.3;
    assert!(
        (fraction - expected).abs() < 0.01,
        "element 0 sampled with frequency {fraction}, expected {expected}"
    );
}
