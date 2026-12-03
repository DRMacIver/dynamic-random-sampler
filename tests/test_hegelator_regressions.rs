//! Regression tests for bugs reported by Hegelator against the Rust core.
//!
//! Each test names the Hegelator bug it reproduces
//! (`https://hegelator.com/bugs/<id>`).

use dynamic_random_sampler::core::{
    chi_squared_from_counts, chi_squared_sf, likelihood_test, log_sum_exp, log_sum_exp_slice,
    MutableTree, Range,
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
