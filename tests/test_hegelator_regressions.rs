//! Regression tests for bugs reported by Hegelator against the Rust core.
//!
//! Each test names the Hegelator bug it reproduces
//! (`https://hegelator.com/bugs/<id>`).

use dynamic_random_sampler::core::{
    chi_squared_from_counts, chi_squared_sf, compute_range_number, is_deleted_weight,
    likelihood_test, log_sum_exp, log_sum_exp_slice, sample, weight_in_range, Assignment, Level,
    MutableTree, OptimizationConfig, Range, Tree, MAX_RANGE_NUMBER, MIN_RANGE_NUMBER,
};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

const fn is_positive_infinity(x: f64) -> bool {
    x.is_infinite() && x.is_sign_positive()
}

const fn is_negative_infinity(x: f64) -> bool {
    x.is_infinite() && x.is_sign_negative()
}

type Shape = Vec<(usize, i32, Vec<usize>, bool)>;

/// The ranges of every level: (level, range number, sorted children, is root).
fn shape(tree: &MutableTree) -> Shape {
    let mut out = Vec::new();
    let mut level_num = 1;
    while let Some(level) = tree.get_level(level_num) {
        for (j, range) in level.ranges() {
            let mut children: Vec<usize> = range.children().map(|(i, _)| i).collect();
            children.sort_unstable();
            out.push((level_num, j, children, level.is_root_range(j)));
        }
        level_num += 1;
    }
    out.sort();
    out
}

/// Bug 1002276: deleting an element whose range becomes a root range must
/// leave the levels as a fresh build of the remaining weights would.
#[test]
fn delete_keeps_levels_consistent() {
    for weights in [vec![0.0, 0.0, 0.0], vec![0.0, 0.0]] {
        let mut tree = MutableTree::new(weights.clone());
        tree.delete(0);
        let mut remaining = weights;
        remaining[0] = f64::NEG_INFINITY;
        assert_eq!(shape(&tree), shape(&MutableTree::new(remaining)));
    }
}

/// Bug 1002287: restoring an element that was inserted with weight zero into
/// an empty tree must not panic, and must put the element in level 1.
#[test]
fn undelete_without_levels() {
    let fresh = shape(&MutableTree::new(vec![0.0]));

    let mut from_deleted = MutableTree::new(vec![f64::NEG_INFINITY]);
    assert!(from_deleted.update(0, 0.0));
    assert_eq!(shape(&from_deleted), fresh);

    let mut deleted_then_restored = MutableTree::new(vec![0.0]);
    deleted_then_restored.delete(0);
    assert!(deleted_then_restored.update(0, 0.0));
    assert_eq!(shape(&deleted_then_restored), fresh);

    let mut inserted_deleted = MutableTree::new(vec![]);
    inserted_deleted.insert(f64::NEG_INFINITY);
    assert!(inserted_deleted.update(0, 0.0));
    assert_eq!(shape(&inserted_deleted), fresh);
}

/// Bug 1002282: `delete` is idempotent, returning `true` for an element that
/// is already deleted and `false` only when the index is out of bounds.
#[test]
fn delete_return_value() {
    let mut tree = MutableTree::new(vec![0.0, 1.0]);
    assert!(tree.delete(0));
    assert!(tree.delete(0));
    assert!(!tree.delete(5));
}

/// Bug 1002281: the smallest positive subnormal halves to zero, which used to
/// trip a debug assertion.
#[test]
fn chi_squared_sf_min_subnormal() {
    for k in [1usize, 2, 10] {
        assert!((chi_squared_sf(0.0, k) - 1.0).abs() < f64::EPSILON);
        assert!((chi_squared_sf(1e-323, k) - 1.0).abs() < f64::EPSILON);
        assert!((chi_squared_sf(f64::from_bits(1), k) - 1.0).abs() < f64::EPSILON);
    }
}

/// Bug 1002298: the survival function at +inf is 0, not NaN.
#[test]
fn chi_squared_sf_infinity() {
    for k in [1usize, 2, 5, 100] {
        assert!(chi_squared_sf(1e300, k).abs() < f64::EPSILON);
        assert!(
            chi_squared_sf(f64::INFINITY, k).abs() < f64::EPSILON,
            "k = {k}"
        );
    }
}

/// Bug 1002292: weights are normalised to probabilities whatever their scale,
/// even when their sum overflows.
#[test]
fn chi_squared_weight_sum_overflow() {
    for w in [1.0, 1e300, 8.9e307, 9e307, 1e308, f64::MAX] {
        let result = chi_squared_from_counts(&[100, 0], &[w, w], 100);
        assert!(
            (result.chi_squared - 100.0).abs() < 1e-9,
            "weights [{w:e}, {w:e}]: chi2 = {}",
            result.chi_squared
        );
        assert!(!result.passes(0.05));
    }
}

/// Bug 1002290: an infinite weight makes the sum infinite, not zero.
#[test]
fn log_sum_exp_positive_infinity() {
    assert!((log_sum_exp_slice(&[2.0, 2.0]) - 3.0).abs() < f64::EPSILON);
    assert!((log_sum_exp_slice(&[0.0, 1e300]) - 1e300).abs() < f64::EPSILON);
    let all_zero = [f64::NEG_INFINITY, f64::NEG_INFINITY];
    assert!(is_negative_infinity(log_sum_exp_slice(&all_zero)));
    for xs in [
        vec![f64::INFINITY],
        vec![0.0, f64::INFINITY],
        vec![f64::NEG_INFINITY, f64::INFINITY],
    ] {
        assert!(is_positive_infinity(log_sum_exp_slice(&xs)), "{xs:?}");
        assert!(
            is_positive_infinity(log_sum_exp(xs.iter().copied())),
            "{xs:?}"
        );
    }
}

/// Bug 1002288: a two-tailed p-value is a probability, so at most 1.
#[test]
fn likelihood_p_value_at_most_one() {
    for weights in [vec![1.0, 2.0, 3.0, 4.0], vec![1.0], vec![1.0; 4]] {
        let mut rng = ChaCha8Rng::seed_from_u64(0);
        let result = likelihood_test(&weights, 1000, &[], &mut rng).unwrap();
        assert!((0.0..=1.0).contains(&result.p_value), "{weights:?}");
        assert!(!result.passes(1.0));
    }
}

/// Bug 1002277: the same seed gives the same samples from every tree built
/// from the same weights, even when they span several ranges.
#[test]
fn seeded_sampling_is_reproducible() {
    let weights: Vec<f64> = (0..12).map(f64::from).collect();
    let sequence = || {
        let tree = MutableTree::new(weights.clone());
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        (0..50)
            .map(|_| tree.sample(&mut rng).unwrap())
            .collect::<Vec<_>>()
    };
    let first = sequence();
    for _ in 0..10 {
        assert_eq!(sequence(), first);
    }
}

/// Bug 1002280: sampling straight from a `MutableTree` follows its weights,
/// including after updates, without rebuilding an immutable tree.
#[test]
fn mutable_tree_samples_current_weights() {
    let mut tree = MutableTree::new(vec![0.0, 1.0, 2.0, 3.0]);
    let mut rng = ChaCha8Rng::seed_from_u64(7);
    assert!(MutableTree::new(vec![]).sample(&mut rng).is_none());

    tree.delete(3);
    tree.update(0, 5.0); // weight 32 against 2 and 4
    let mut counts = [0usize; 4];
    for _ in 0..3800 {
        counts[tree.sample(&mut rng).unwrap()] += 1;
    }
    assert_eq!(counts[3], 0);
    // Expected 3200, 200, 400: allow generous sampling noise.
    assert!((3100..3300).contains(&counts[0]), "{counts:?}");
    assert!((130..270).contains(&counts[1]), "{counts:?}");
    assert!((320..480).contains(&counts[2]), "{counts:?}");
}

/// Bug 1002291: a range's total weight stays accurate through many
/// incremental changes, without being recomputed from every child each time.
#[test]
fn range_total_tracks_incremental_changes() {
    let mut range = Range::new(1);
    let exact = |range: &Range| log_sum_exp(range.children().map(|(_, lw)| lw));

    for i in 0..1000_u32 {
        range.add_child(i as usize, f64::from(i % 10) / 10.0);
    }
    for round in 0..20_u32 {
        for i in 0..1000_u32 {
            range.update_child_weight(i as usize, f64::from((i + round) % 10) / 10.0);
        }
        assert!((range.total_log_weight() - exact(&range)).abs() < 1e-9);
    }
    for i in 0..999 {
        range.remove_child(i);
        assert!((range.total_log_weight() - exact(&range)).abs() < 1e-9);
    }
    range.remove_child(999);
    assert!(is_negative_infinity(range.total_log_weight()));
}

/// A range still totals children whose weights lie far outside its interval.
#[test]
fn range_total_with_out_of_interval_children() {
    let mut range = Range::new(1);
    range.add_child(0, 0.5);
    range.add_child(1, 5000.0);
    assert!((range.total_log_weight() - 5000.0).abs() < 1e-9);
    range.update_child_weight(1, -5000.0);
    assert!((range.total_log_weight() - 0.5).abs() < 1e-9);
    range.update_child_weight(1, 0.5);
    assert!((range.total_log_weight() - 1.5).abs() < 1e-9);
    range.update_child_weight(0, 6000.0);
    range.remove_child(0);
    assert!((range.total_log_weight() - 0.5).abs() < 1e-9);
}

/// Taking a much larger child's weight out of a range's total does not lose
/// the smaller children: the running sum must not have absorbed them.
#[test]
fn range_total_after_large_child_shrinks() {
    for big in [52.0, 53.0, 400.0] {
        let mut range = Range::new(0);
        range.add_child(0, big);
        range.add_child(1, 0.0);
        range.update_child_weight(0, 0.0);
        let total = range.total_log_weight();
        assert!((total - 1.0).abs() < 1e-9, "big child 2^{big}: {total}");

        let mut range = Range::new(0);
        range.add_child(0, 0.0);
        range.add_child(1, big);
        range.remove_child(1);
        let total = range.total_log_weight();
        assert!(total.abs() < 1e-9, "big child 2^{big}: {total}");
    }
}

/// Bug 1002811: a sample on a zero-weight category cannot happen under the
/// expected distribution, so the fit is rejected outright.
#[test]
fn chi_squared_rejects_sample_on_zero_weight() {
    for (observed, weights) in [
        (vec![1, 999], vec![0.0, 1.0]),
        (vec![10, 495, 495], vec![0.0, 1.0, 1.0]),
    ] {
        let result = chi_squared_from_counts(&observed, &weights, 1000);
        assert!(is_positive_infinity(result.chi_squared), "{result:?}");
        assert!(result.p_value.abs() < f64::EPSILON, "{result:?}");
        assert!(!result.passes(0.0));
    }
    // No samples on the zero-weight category is still a perfect fit.
    let result = chi_squared_from_counts(&[0, 500, 500], &[0.0, 1.0, 1.0], 1000);
    assert!(result.chi_squared.abs() < 1e-9);
    assert!(result.passes(0.99));
}

/// Bug 1002822: weights that are not finite (or are negative) cannot be
/// normalised to probabilities, so they are refused rather than passed.
#[test]
fn chi_squared_refuses_invalid_weights() {
    for bad in [f64::NAN, f64::INFINITY, -1.0] {
        for weights in [[bad, 1.0], [1.0, bad]] {
            let outcome =
                std::panic::catch_unwind(|| chi_squared_from_counts(&[500, 500], &weights, 1000));
            assert!(outcome.is_err(), "weights {weights:?} were accepted");
        }
    }
}

/// Bug 1002825: a NaN statistic gives a NaN probability, without panicking.
#[test]
fn chi_squared_sf_nan() {
    for k in [0usize, 1, 2, 10] {
        assert!(chi_squared_sf(f64::NAN, k).is_nan(), "k = {k}");
    }
}

/// The chi-squared survival function for even `k`, as the Poisson sum
/// `sum_{i < k/2} e^{-z} z^i / i!` with `z = x / 2`, summed in log space.
fn exact_even_chi_squared_sf(x: f64, k: u32) -> f64 {
    let z = x / 2.0;
    let mut log_term = -z;
    let mut terms = vec![log_term];
    for i in 1..k / 2 {
        log_term += z.ln() - f64::from(i).ln();
        terms.push(log_term);
    }
    let max = terms.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    max.exp() * terms.iter().map(|t| (t - max).exp()).sum::<f64>()
}

/// Bug 1002818: the survival function stays accurate with many degrees of
/// freedom, where the series and continued fraction need many terms.
#[test]
fn chi_squared_sf_many_degrees_of_freedom() {
    for k in [100_u32, 1000, 10_000, 200_000, 2_000_000] {
        let mean = f64::from(k);
        // Three standard deviations either side of the mean, and around it.
        let spread = 3.0 * (2.0 * mean).sqrt();
        for x in [
            mean - spread,
            mean - 2.0,
            mean,
            mean + 1.0,
            mean + 3.0,
            mean + spread,
        ] {
            let expected = exact_even_chi_squared_sf(x, k);
            let actual = chi_squared_sf(x, k as usize);
            assert!(
                (actual - expected).abs() < 1e-6,
                "chi_squared_sf({x}, {k}) = {actual}, expected {expected}"
            );
        }
    }
}

/// Bug 1002827: with equal weights every sample has the same probability, so
/// the log-likelihood has no variance and matches its expectation exactly.
#[test]
fn likelihood_equal_weights_not_rejected() {
    for (weight, count, num_samples) in [
        (1.0, 6, 10_000),
        (1e10, 6, 10_000),
        (1e-10, 6, 10_000),
        (1e-300, 8, 1000),
        (1e-300, 9, 1000),
        (0.3, 7, 5000),
    ] {
        let mut rng = ChaCha8Rng::seed_from_u64(0);
        let result = likelihood_test(&vec![weight; count], num_samples, &[], &mut rng).unwrap();
        assert!(result.z_score.abs() < f64::EPSILON, "{result:?}");
        assert!((result.p_value - 1.0).abs() < 1e-6, "{result:?}");
    }
}

/// Bug 1002826: nearly equal weights give a tiny variance, not none, and a
/// correct sampler is not rejected for it.
#[test]
fn likelihood_near_equal_weights_not_rejected() {
    let weights = [1.0, 1.000_000_022_341_187_6];
    let mut z_scores = Vec::new();
    for seed in 0..200 {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let result = likelihood_test(&weights, 100, &[], &mut rng).unwrap();
        assert!(result.variance > 0.0, "{result:?}");
        assert!(result.passes(1e-6), "seed {seed}: {result:?}");
        z_scores.push(result.z_score);
    }
    // The z-scores of a correct sampler are roughly standard normal.
    let beyond_two = z_scores.iter().filter(|z| z.abs() > 2.0).count();
    assert!(beyond_two < 30, "{beyond_two} of 200 z-scores beyond 2");
    assert!(z_scores.iter().any(|z| z.abs() > 0.5));
}

/// Bug 1002824 (Rust side): weights that are not finite are refused before
/// any sampling is done.
#[test]
fn likelihood_test_refuses_non_finite_weights() {
    for bad in [f64::NAN, f64::INFINITY] {
        let initial = std::panic::catch_unwind(|| {
            let mut rng = ChaCha8Rng::seed_from_u64(0);
            likelihood_test(&[1.0, bad], 100, &[], &mut rng)
        });
        assert!(initial.is_err(), "initial weight {bad} was accepted");

        let assigned = std::panic::catch_unwind(|| {
            let mut rng = ChaCha8Rng::seed_from_u64(0);
            let assignments = [Assignment {
                sample_index: 5,
                weight_index: 0,
                new_weight: bad,
            }];
            likelihood_test(&[1.0, 1.0], 100, &assignments, &mut rng)
        });
        assert!(assigned.is_err(), "assigned weight {bad} was accepted");
    }
}

/// Bug 1002821: the sum of weights including a NaN is NaN, never the
/// deleted-weight sentinel, whatever else is in the slice.
#[test]
fn log_sum_exp_nan() {
    for xs in [
        vec![f64::NAN],
        vec![f64::NAN, f64::NEG_INFINITY],
        vec![f64::NEG_INFINITY, f64::NAN],
        vec![f64::NAN, 0.0],
        vec![f64::NAN, f64::NEG_INFINITY, 0.0],
        vec![f64::NAN, f64::INFINITY],
    ] {
        let sum = log_sum_exp_slice(&xs);
        assert!(sum.is_nan(), "log_sum_exp_slice({xs:?}) = {sum}");
        assert!(!is_deleted_weight(sum));
        assert!(log_sum_exp(xs.iter().copied()).is_nan(), "{xs:?}");
    }
    let mut range = Range::new(0);
    range.add_child(0, f64::NAN);
    assert!(range.total_log_weight().is_nan());
}

/// Bug 1002819: `roots_sum` is the sum of `2^j`, including where that is a
/// subnormal number.
#[test]
fn roots_sum_subnormal_root_range() {
    for (log_weight, j) in [
        (1022.5, 1023),
        (-1022.5, -1022),
        (-1023.5, -1023),
        (-1024.5, -1024),
        (-1073.5, -1073),
        (-1074.5, -1074),
    ] {
        let mut level = Level::new(1);
        level.insert_child(0, log_weight);
        assert_eq!(level.largest_root_range_number(), Some(j));
        let expected = f64::from(j).exp2();
        assert!(expected > 0.0);
        assert_eq!(level.roots_sum().to_bits(), expected.to_bits(), "j = {j}");
    }
}

/// Bug 1002823: a tree whose every element has weight zero has elements but
/// no ranges, so it has height 1 and no levels, however it was arrived at.
#[test]
fn all_deleted_tree_has_no_levels() {
    for weights in [vec![f64::NEG_INFINITY], vec![f64::NEG_INFINITY; 3]] {
        let tree = Tree::new(weights.clone());
        assert_eq!(tree.total_root_count(), 0);
        assert_eq!(tree.height(), 1);
        assert_eq!(tree.level_count(), 0);
        assert_eq!(tree.max_level(), 0);
        assert!(tree.get_level(1).is_none());
        let mut rng = ChaCha8Rng::seed_from_u64(0);
        assert!(sample(&tree, &mut rng).is_none());

        assert_eq!(MutableTree::new(weights).level_count(), 0);
    }

    let mut inserted = MutableTree::new(vec![]);
    inserted.insert(f64::NEG_INFINITY);
    assert_eq!(inserted.level_count(), 0);

    let mut emptied = MutableTree::new(vec![0.0, 0.0, 0.0, 5.0]);
    for i in 0..4 {
        emptied.delete(i);
    }
    assert_eq!(emptied.level_count(), 0);
    assert_eq!(emptied.as_tree().height(), 1);
    let mut rng = ChaCha8Rng::seed_from_u64(0);
    assert!(emptied.sample(&mut rng).is_none());
    assert!(emptied.update(2, 1.0));
    assert_eq!(emptied.sample(&mut rng), Some(2));
    let deleted = f64::NEG_INFINITY;
    let fresh = MutableTree::new(vec![deleted, deleted, 1.0, deleted]);
    assert_eq!(shape(&emptied), shape(&fresh));
}

/// Bug 1002820: a weight that is not a number, or is infinite, is refused
/// before the tree is changed at all.
#[test]
fn non_finite_weights_leave_tree_unchanged() {
    use std::panic::{catch_unwind, AssertUnwindSafe};

    for bad in [f64::INFINITY, f64::NAN] {
        let mut tree = MutableTree::new(vec![0.0, 0.0]);
        let before = shape(&tree);

        assert!(catch_unwind(AssertUnwindSafe(|| tree.update(0, bad))).is_err());
        assert!(catch_unwind(AssertUnwindSafe(|| tree.insert(bad))).is_err());

        assert_eq!(tree.len(), 2);
        assert_eq!(tree.element_log_weight(0), Some(0.0));
        assert_eq!(shape(&tree), before);
        assert!(tree.update(0, 0.0));
        assert!(tree.update(0, 3.0));
        assert_eq!(shape(&tree), shape(&MutableTree::new(vec![3.0, 0.0])));

        assert!(catch_unwind(|| MutableTree::new(vec![0.0, bad])).is_err());
        assert!(catch_unwind(|| Tree::new(vec![0.0, bad])).is_err());
    }
}

/// Bug 1002817: every finite log-weight has a range that contains it, however
/// large or small.
#[test]
fn every_finite_log_weight_has_a_range() {
    for x in [
        0.0,
        2_147_483_645.5,
        2_147_483_646.0,
        2_147_483_647.0,
        3e9,
        1e300,
        f64::MAX,
        -2_147_483_647.5,
        -2_147_483_648.0,
        -2_147_483_649.0,
        -1e10,
        f64::MIN,
    ] {
        let j = compute_range_number(x);
        assert!((MIN_RANGE_NUMBER..=MAX_RANGE_NUMBER).contains(&j));
        assert!(weight_in_range(j, x), "range {j} does not contain {x}");
        for config in [OptimizationConfig::basic(), OptimizationConfig::optimized()] {
            assert!(config.weight_in_tolerated_range(j, x), "{j}, {x}");
        }
    }
    assert!(!weight_in_range(MAX_RANGE_NUMBER, 2_147_483_645.5));
    assert!(!weight_in_range(MIN_RANGE_NUMBER, -2_147_483_646.5));
}

fn sample_counts(tree: &MutableTree, seed: u64, num_samples: usize) -> Vec<usize> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut counts = vec![0usize; tree.len()];
    for _ in 0..num_samples {
        counts[tree.sample(&mut rng).unwrap()] += 1;
    }
    counts
}

/// Bug 1002817: elements with enormous or minuscule log-weights are sampled
/// in proportion to their weights like any others.
#[test]
fn extreme_log_weights_sample_correctly() {
    for config in [OptimizationConfig::basic(), OptimizationConfig::optimized()] {
        // One enormous weight dominates everything else.
        for big in [1e6, 2_147_483_647.0, 3e9, 1e300] {
            let mut tree = MutableTree::with_config(vec![0.0], config);
            let idx = tree.insert(big);
            assert_eq!(sample_counts(&tree, 0, 100), [0, 100], "{big}");
            tree.update(idx, 0.0);
            let counts = sample_counts(&tree, 0, 1000);
            assert!((400..600).contains(&counts[0]), "{counts:?}");
        }

        // A minuscule weight on its own is always sampled, and never beside
        // a larger one.
        for small in [-3e9, -1e10, -1e300] {
            let mut tree = MutableTree::with_config(vec![small], config);
            assert_eq!(sample_counts(&tree, 0, 100), [100]);
            tree.insert(0.0);
            assert_eq!(sample_counts(&tree, 0, 100), [0, 100]);
            tree.delete(1);
            assert_eq!(sample_counts(&tree, 0, 100), [100, 0]);
        }

        // Within the extreme ranges, elements are still sampled in
        // proportion: weights 1 : 2 : 4 far above and far below.
        for base in [3e9, 1e12, -3e9, -1e12] {
            let weights = vec![base, base + 1.0, base + 2.0, 0.0];
            let mut tree = MutableTree::with_config(weights, config);
            if base > 0.0 {
                // The element of weight 1 is negligible beside the others.
                let counts = sample_counts(&tree, 1, 7000);
                assert_eq!(counts[3], 0);
                let result = chi_squared_from_counts(&counts[..3], &[1.0, 2.0, 4.0], 7000);
                assert!(result.passes(1e-6), "base {base}: {counts:?}");
            } else {
                assert_eq!(sample_counts(&tree, 1, 100), [0, 0, 0, 100]);
            }
            tree.delete(3);
            let counts = sample_counts(&tree, 2, 7000);
            let result = chi_squared_from_counts(&counts[..3], &[1.0, 2.0, 4.0], 7000);
            assert!(result.passes(1e-6), "base {base}: {counts:?}");
            assert_eq!(
                shape(&tree),
                shape(&MutableTree::with_config(
                    vec![base, base + 1.0, base + 2.0, f64::NEG_INFINITY],
                    config
                ))
            );

            // Weights so far apart that the smaller are never sampled.
            tree.update(1, base * 2.0);
            let counts = sample_counts(&tree, 3, 100);
            assert_eq!(counts[1], if base > 0.0 { 100 } else { 0 }, "base {base}");
        }

        // Root ranges with the top range number at two levels at once: the
        // top range of level 1, and at level 2 the range holding the range
        // below it. The weights are 1 : 1 : 4.
        let below_top = f64::from(MAX_RANGE_NUMBER) - 1.5;
        let tree = MutableTree::new(vec![below_top, below_top, below_top + 2.0]);
        assert_eq!(tree.level_count(), 2);
        for level in 1..=2 {
            let level = tree.get_level(level).unwrap();
            assert_eq!(level.largest_root_range_number(), Some(MAX_RANGE_NUMBER));
        }
        let counts = sample_counts(&tree, 5, 6000);
        let result = chi_squared_from_counts(&counts, &[1.0, 1.0, 4.0], 6000);
        assert!(result.passes(1e-6), "{counts:?}");

        // Many elements in the top range, so that it has a parent.
        let weights: Vec<f64> = (0..100)
            .map(|i| f64::from(i % 2).mul_add(1.0, 3e9))
            .collect();
        let tree = MutableTree::with_config(weights, config);
        let counts = sample_counts(&tree, 4, 30_000);
        let even: usize = counts.iter().step_by(2).sum();
        assert!((9_500..10_500).contains(&even), "{even}");
    }
}

/// Bug 1002852: a deleted element is in no range, so giving it any weight
/// moves it into one, and deleting a live element takes it out of one.
#[test]
fn deleted_elements_need_a_parent_change() {
    let deleted = f64::NEG_INFINITY;
    for config in [OptimizationConfig::basic(), OptimizationConfig::optimized()] {
        let tree = MutableTree::with_config(vec![0.0, deleted, -3e9], config);
        for x in [0.0, 3e9, -2e9, -2_147_483_648.0, -3e9, -1e300, f64::MIN] {
            assert!(tree.would_require_parent_change(1, x), "{x:e}");
        }
        // Deleting a deleted element changes nothing.
        assert!(!tree.would_require_parent_change(1, deleted));
        // Deleting a live element does, even one in the lowest range.
        assert!(tree.would_require_parent_change(0, deleted));
        assert!(tree.would_require_parent_change(2, deleted));
        // A live element in the lowest range stays there however small.
        assert!(!tree.would_require_parent_change(2, -1e300));
        assert!(tree.would_require_parent_change(2, 0.0));
        assert!(!tree.would_require_parent_change(9, 0.0));
    }
}
