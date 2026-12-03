//! Core algorithm implementation for dynamic random sampling.
//!
//! This module contains the pure Rust implementation of the data structure
//! from "Dynamic Generation of Discrete Random Variates" (Matias, Vitter, Ni, 1993/2003).
//!
//! The implementation is separated from `PyO3` bindings to allow standalone testing.
//!
//! # Section 4 Optimizations
//!
//! This implementation includes the Section 4 optimizations for achieving
//! O(log* N) amortized update time:
//!
//! - **Tolerance factor b**: Allows weights to vary within an expanded interval
//!   without triggering parent changes, reducing update propagation.
//!
//! - **Degree bound d**: Requires at least d children for a range to have a parent,
//!   which bounds the tree height and update complexity.
//!
//! See [`OptimizationConfig`] for configuration options.

// Allow some pedantic lints that are not applicable for this mathematical implementation
#![allow(clippy::missing_panics_doc)]
#![allow(clippy::struct_field_names)]
#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::cast_sign_loss)]
#![allow(clippy::doc_markdown)] // Allow mathjax in doc comments

pub mod config;
pub mod debug;
pub mod level;
pub mod range;
pub mod sampler;
pub mod stats;
pub mod tree;
pub mod update;

pub use config::OptimizationConfig;
pub use debug::IterationCounter;
#[cfg(feature = "debug-timeout")]
pub use debug::{dump_level_state, dump_range_state, dump_tree_state};
pub use level::Level;
pub use range::Range;
pub use sampler::{sample, sample_n};
pub use stats::{
    chi_squared_from_counts, chi_squared_sf, likelihood_test, standard_normal_cdf, Assignment,
    ChiSquaredResult, LikelihoodTestResult,
};
pub use tree::Tree;
pub use update::MutableTree;

/// Sentinel value for deleted elements.
///
/// Deleted elements have their log-weight set to `NEG_INFINITY`,
/// which corresponds to a weight of 0 (since $\log_2(0) = -\infty$).
pub const DELETED_LOG_WEIGHT: f64 = f64::NEG_INFINITY;

/// Check if a log-weight represents a deleted element.
#[inline]
#[must_use]
pub fn is_deleted_weight(log_weight: f64) -> bool {
    log_weight == DELETED_LOG_WEIGHT
}

/// The largest range number.
///
/// Range numbers are `i32`s, so the ranges at the two ends take in everything
/// beyond them: this one holds every weight of `$2^{j-1}$` or more.
pub const MAX_RANGE_NUMBER: i32 = i32::MAX;

/// The smallest range number, which holds every positive weight below `$2^j$`.
///
/// One above `i32::MIN`, which is left free to stand for "no range".
pub const MIN_RANGE_NUMBER: i32 = i32::MIN + 1;

/// Compute the range number j for a given log-weight.
///
/// Given $\log_2(w)$, returns j such that $w \in [2^{j-1}, 2^j)$.
/// This is equivalent to $j = \lfloor\log_2(w)\rfloor + 1$, held within
/// [`MIN_RANGE_NUMBER`] and [`MAX_RANGE_NUMBER`]: those two ranges take in
/// every weight below and above them.
///
/// # Arguments
/// * `log_weight` - The $\log_2$ of the weight
///
/// # Returns
/// The range number j, for which [`weight_in_range`] holds
///
/// # Panics
///
/// Panics if `log_weight` is infinite or NaN (use `DELETED_LOG_WEIGHT` for
/// deleted elements).
#[inline]
#[must_use]
#[allow(clippy::missing_const_for_fn)] // floor() is not const
pub fn compute_range_number(log_weight: f64) -> i32 {
    assert!(
        log_weight.is_finite(),
        "compute_range_number called with non-finite log_weight: {log_weight}",
    );

    // The log-weights of `f64` weights lie in roughly [-1074, 1024], but a
    // log-weight may be any finite number. The conversion saturates, and so
    // does the addition, which leaves the result within the range numbers.
    #[allow(clippy::cast_possible_truncation)]
    let floor_i32 = log_weight.floor() as i32;

    floor_i32.saturating_add(1)
}

/// Check if a weight (given as $\log_2(w)$) belongs in range j.
///
/// Range j covers the interval $[2^{j-1}, 2^j)$, which in log space
/// is $[j-1, j)$. The ranges at the two ends are open-ended:
/// [`MAX_RANGE_NUMBER`] has no upper bound and [`MIN_RANGE_NUMBER`] no lower
/// bound.
///
/// # Arguments
/// * `range_number` - The range number j
/// * `log_weight` - The $\log_2$ of the weight
///
/// # Returns
/// True if the weight belongs in this range
#[inline]
#[must_use]
pub fn weight_in_range(range_number: i32, log_weight: f64) -> bool {
    log_weight >= range_lower_log(range_number) && log_weight < range_upper_log(range_number)
}

/// The $\log_2$ of the smallest weight that belongs in range j: `j - 1`, or
/// `NEG_INFINITY` for the open-ended [`MIN_RANGE_NUMBER`] (and anything below it).
#[inline]
#[must_use]
pub fn range_lower_log(range_number: i32) -> f64 {
    if range_number <= MIN_RANGE_NUMBER {
        f64::NEG_INFINITY
    } else {
        f64::from(range_number) - 1.0
    }
}

/// The $\log_2$ of the upper bound on the weights that belong in range j:
/// `j`, or `INFINITY` for the open-ended [`MAX_RANGE_NUMBER`].
#[inline]
#[must_use]
pub fn range_upper_log(range_number: i32) -> f64 {
    if range_number == MAX_RANGE_NUMBER {
        f64::INFINITY
    } else {
        f64::from(range_number)
    }
}

/// Whether range j is one of the two open-ended ranges, whose weights may be
/// any distance apart and from `$2^j$`.
#[inline]
#[must_use]
pub const fn is_open_ended_range(range_number: i32) -> bool {
    range_number <= MIN_RANGE_NUMBER || range_number == MAX_RANGE_NUMBER
}

/// Compute $\log_2(\sum 2^{\text{log\_weights}})$ using the log-sum-exp trick for numerical stability.
///
/// This computes $\log_2(w_1 + w_2 + \ldots + w_n)$ given $\log_2(w_i)$ values.
/// Uses: $\log_2(\sum w_i) = \max(\log_2 w_i) + \log_2(\sum 2^{\log_2 w_i - \max})$
///
/// # Arguments
/// * `log_weights` - Iterator over $\log_2$ weights
///
/// # Returns
/// The $\log_2$ of the sum of weights: `NEG_INFINITY` if empty or if every
/// weight is zero, `INFINITY` if any weight is infinite, and NaN if any
/// weight is NaN
pub fn log_sum_exp<I: Iterator<Item = f64>>(log_weights: I) -> f64 {
    let log_weights: Vec<f64> = log_weights.collect();
    log_sum_exp_slice(&log_weights)
}

/// Compute $\log_2(\sum 2^{\text{log\_weight}})$ from a slice without allocation.
///
/// More efficient than `log_sum_exp` when you already have a slice.
#[inline]
pub fn log_sum_exp_slice(log_weights: &[f64]) -> f64 {
    if log_weights.is_empty() {
        return f64::NEG_INFINITY;
    }

    // Find max in first pass
    let max_log = log_weights
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);

    // All weights zero, or some weight infinite: the sum is the maximum.
    // `f64::max` ignores NaN, so look for one here; with a finite maximum
    // the sum below is NaN of its own accord.
    if max_log.is_infinite() {
        if log_weights.iter().any(|lw| lw.is_nan()) {
            return f64::NAN;
        }
        return max_log;
    }

    // Compute sum in second pass
    let sum: f64 = log_weights.iter().map(|&lw| (lw - max_log).exp2()).sum();

    max_log + sum.log2()
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    #[test]
    fn test_compute_range_number() {
        // Weight 1.0: log_2(1) = 0, so j = 0 + 1 = 1
        assert_eq!(compute_range_number(0.0), 1);
        // Weight 2.0: log_2(2) = 1, so j = 1 + 1 = 2
        assert_eq!(compute_range_number(1.0), 2);
        // Weight 4.0: log_2(4) = 2, so j = 2 + 1 = 3
        assert_eq!(compute_range_number(2.0), 3);
        // Weight 0.5: log_2(0.5) = -1, so j = -1 + 1 = 0
        assert_eq!(compute_range_number(-1.0), 0);
        // Weight 0.25: log_2(0.25) = -2, so j = -2 + 1 = -1
        assert_eq!(compute_range_number(-2.0), -1);
        // Weight 1.5: log_2(1.5) ~= 0.585, so j = floor(0.585) + 1 = 1
        assert_eq!(compute_range_number(1.5_f64.log2()), 1);
    }

    #[test]
    fn test_weight_in_range() {
        // Range 1: [2^0, 2^1) = [1, 2) -> log space: [0, 1)
        assert!(weight_in_range(1, 0.0)); // weight 1.0
        assert!(weight_in_range(1, 0.5)); // weight ~1.41
        assert!(!weight_in_range(1, 1.0)); // weight 2.0, upper bound exclusive
        assert!(!weight_in_range(1, -0.1)); // weight < 1.0

        // Range 2: [2^1, 2^2) = [2, 4) -> log space: [1, 2)
        assert!(weight_in_range(2, 1.0)); // weight 2.0
        assert!(weight_in_range(2, 1.9)); // weight ~3.73
        assert!(!weight_in_range(2, 2.0)); // weight 4.0

        // Range 0: [2^-1, 2^0) = [0.5, 1) -> log space: [-1, 0)
        assert!(weight_in_range(0, -1.0)); // weight 0.5
        assert!(weight_in_range(0, -0.1)); // weight ~0.93
        assert!(!weight_in_range(0, 0.0)); // weight 1.0
    }

    #[test]
    fn test_log_sum_exp_single() {
        // Single weight: sum = weight
        let result = log_sum_exp(std::iter::once(2.0));
        assert!((result - 2.0).abs() < 1e-10);
    }

    #[test]
    fn test_log_sum_exp_two_equal() {
        // Two equal weights: log_2(2^x + 2^x) = log_2(2 * 2^x) = 1 + x
        let result = log_sum_exp([3.0, 3.0].into_iter());
        assert!((result - 4.0).abs() < 1e-10);
    }

    #[test]
    fn test_log_sum_exp_different() {
        // log_2(2 + 4) = log_2(6) ~= 2.585
        let result = log_sum_exp([1.0, 2.0].into_iter());
        assert!((result - 6.0_f64.log2()).abs() < 1e-10);
    }

    #[test]
    fn test_log_sum_exp_empty() {
        let result = log_sum_exp(std::iter::empty());
        assert!(result.is_infinite() && result < 0.0);
    }

    #[test]
    fn test_log_sum_exp_large_values() {
        // Test numerical stability with large values
        // log_2(2^100 + 2^100) = log_2(2 * 2^100) = 101
        let result = log_sum_exp([100.0, 100.0].into_iter());
        assert!((result - 101.0).abs() < 1e-10);
    }

    #[test]
    fn test_log_sum_exp_mixed_large_small() {
        // log_2(2^100 + 2^0) ~= 100 (the small value is negligible)
        let result = log_sum_exp([100.0, 0.0].into_iter());
        // 2^100 + 1 ~= 2^100, so result should be very close to 100
        assert!((result - 100.0).abs() < 1e-10);
    }

    #[test]
    fn test_is_deleted_weight() {
        assert!(is_deleted_weight(f64::NEG_INFINITY));
        assert!(is_deleted_weight(DELETED_LOG_WEIGHT));
        assert!(!is_deleted_weight(0.0));
        assert!(!is_deleted_weight(-100.0));
        assert!(!is_deleted_weight(100.0));
    }

    #[test]
    fn test_log_sum_exp_with_deleted() {
        // Deleted weights (NEG_INFINITY) should not contribute to the sum
        let result = log_sum_exp([2.0, DELETED_LOG_WEIGHT, 2.0].into_iter());
        // log_2(4 + 0 + 4) = log_2(8) = 3
        assert!((result - 3.0).abs() < 1e-10);
    }

    #[test]
    fn test_log_sum_exp_all_deleted() {
        // All deleted should return NEG_INFINITY
        let result = log_sum_exp([DELETED_LOG_WEIGHT, DELETED_LOG_WEIGHT].into_iter());
        assert!(is_deleted_weight(result));
    }

    #[test]
    #[should_panic(expected = "compute_range_number called with non-finite log_weight")]
    fn test_compute_range_number_panics_on_infinite() {
        let _ = compute_range_number(f64::INFINITY);
    }
}
