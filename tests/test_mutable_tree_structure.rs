//! Structural consistency tests for `MutableTree`.
//!
//! After any sequence of updates, inserts and deletes, each level of the tree
//! must describe the level below it: every non-root range has exactly one
//! entry in the next level holding its current total weight, and nothing else
//! appears there.

use dynamic_random_sampler::core::{MutableTree, OptimizationConfig};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Check that every level above the first matches the level below it.
fn assert_levels_consistent(tree: &MutableTree) {
    let config = *tree.config();
    for level_num in 1..=tree.level_count() {
        let level = tree.get_level(level_num).unwrap();
        let mut expected: Vec<(usize, f64)> = level
            .non_root_ranges()
            .map(|(j, r)| (usize::try_from(j).unwrap(), r.compute_total_log_weight()))
            .collect();
        expected.sort_by_key(|&(j, _)| j);

        let Some(parent) = tree.get_level(level_num + 1) else {
            assert!(
                expected.is_empty(),
                "level {level_num} has non-root ranges {expected:?} but there is no next level"
            );
            continue;
        };

        let mut actual: Vec<(usize, f64, i32)> = parent
            .ranges()
            .flat_map(|(p, r)| r.children().map(move |(j, w)| (j, w, p)))
            .collect();
        actual.sort_by_key(|&(j, _, _)| j);

        assert!(
            !actual.is_empty(),
            "level {} is empty but was not removed",
            level_num + 1
        );
        assert_eq!(
            actual.iter().map(|&(j, _, _)| j).collect::<Vec<_>>(),
            expected.iter().map(|&(j, _)| j).collect::<Vec<_>>(),
            "level {} entries do not match the non-root ranges of level {level_num}",
            level_num + 1
        );
        for (&(j, stored, parent_range), &(_, total)) in actual.iter().zip(&expected) {
            assert!(
                (stored - total).abs() < 1e-9,
                "level {} entry for range {j}: stored {stored}, actual total {total}",
                level_num + 1
            );
            assert!(
                config.weight_in_tolerated_range(parent_range, stored),
                "level {} entry for range {j} has weight {stored} outside its range {parent_range}",
                level_num + 1
            );
        }
    }
}

/// Regression: moving an element out of a range that stays non-root must
/// refresh that range's weight in the parent level.
#[test]
fn update_refreshes_parent_weight_of_old_range() {
    let mut t = MutableTree::new(vec![1.0, 1.0, 1.0, 3.0]);
    assert!(t.update(0, 3.0));

    let level1 = t.get_level(1).unwrap();
    let level2 = t.get_level(2).unwrap();
    for (range_number, range) in level1.non_root_ranges() {
        let expected = range.compute_total_log_weight();
        let child = usize::try_from(range_number).unwrap();
        let stored = level2
            .ranges()
            .find_map(|(_, r)| r.get_child(child))
            .expect("non-root level-1 range has no entry in level 2");
        assert!(
            (stored - expected).abs() < 1e-9,
            "level-2 entry for level-1 range {range_number}: stored {stored}, actual total {expected}"
        );
    }
    assert_levels_consistent(&t);
}

/// Moving an element into a range that was already non-root changes that
/// range's total; the change must reach every level above it.
#[test]
fn update_into_non_root_range_propagates_to_all_levels() {
    let mut t = MutableTree::new(vec![1.0, 1.0, 1.5, 1.5, 3.0]);
    assert_levels_consistent(&t);
    assert!(t.update(4, 1.2));
    assert_levels_consistent(&t);
}

/// An in-place weight change can push a range's total into a different parent
/// range; the parent entry must move rather than go stale.
#[test]
fn in_place_update_moves_parent_entry_between_ranges() {
    let mut t = MutableTree::new(vec![1.0, 1.0, 1.0]);
    assert_levels_consistent(&t);
    // All three stay in level-1 range 2, but its total crosses from [4, 8) to [8, 16).
    for i in 0..3 {
        assert!(t.update(i, 1.9));
        assert_levels_consistent(&t);
    }
}

/// Levels that no longer have any ranges are dropped, as in a fresh tree.
#[test]
fn emptied_upper_levels_are_removed() {
    let mut t = MutableTree::new(vec![1.0, 1.0]);
    assert_eq!(t.level_count(), 2);
    assert!(t.update(0, 5.0));
    assert_eq!(t.level_count(), 1);
    assert_levels_consistent(&t);
}

/// Updating a deleted element in a tree that never had a live element.
#[test]
fn undelete_in_tree_with_no_levels() {
    let mut t = MutableTree::new(vec![]);
    assert_eq!(t.insert(f64::NEG_INFINITY), 0);
    assert_eq!(t.level_count(), 0);
    assert!(t.update(0, 1.0));
    assert_eq!(t.level_count(), 1);
    assert_levels_consistent(&t);
}

fn run_random_operations(config: OptimizationConfig, seed: u64) {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let n = rng.gen_range(1..40);
    // A narrow weight spread gives well-populated ranges and several levels.
    let spread = if rng.gen_bool(0.5) { 3.0 } else { 40.0 };
    let weights: Vec<f64> = (0..n).map(|_| rng.gen_range(0.0..spread)).collect();
    let mut tree = MutableTree::with_config(weights, config);
    assert_levels_consistent(&tree);

    for _ in 0..200 {
        match rng.gen_range(0..10) {
            0 => {
                tree.insert(rng.gen_range(0.0..spread));
            }
            1 => {
                tree.delete(rng.gen_range(0..tree.len()));
            }
            _ => {
                let index = rng.gen_range(0..tree.len());
                tree.update(index, rng.gen_range(0.0..spread));
            }
        }
        assert_levels_consistent(&tree);
    }
}

#[test]
fn random_operations_keep_levels_consistent_basic() {
    for seed in 0..200 {
        run_random_operations(OptimizationConfig::basic(), seed);
    }
}

#[test]
fn random_operations_keep_levels_consistent_low_degree_with_tolerance() {
    for seed in 0..200 {
        run_random_operations(OptimizationConfig::new(0.4, 3), seed);
    }
}

#[test]
fn random_operations_keep_levels_consistent_optimized() {
    for seed in 0..50 {
        run_random_operations(OptimizationConfig::optimized(), seed);
    }
}
