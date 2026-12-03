//! Dynamic Random Sampler - Rust implementation
//!
//! This module implements the data structure from "Dynamic Generation of Discrete
//! Random Variates" by Matias, Vitter, and Ni (1993/2003).
//!
//! The data structure itself is in [`core`], which is pure Rust. With the
//! `python` feature (on by default) this crate also provides the `PyO3`
//! bindings for the `dynamic_random_sampler` Python package.

// Enable coverage attribute when running with coverage_nightly cfg
#![cfg_attr(coverage_nightly, feature(coverage_attribute))]
#![allow(clippy::redundant_pub_crate)]

pub mod core;

#[cfg(feature = "python")]
mod python_bindings {
    use pyo3::exceptions::{PyIndexError, PyOverflowError, PyTypeError};
    use pyo3::prelude::*;
    use pyo3::types::{PyFloat, PyMapping, PySlice, PyString, PyTuple};
    use rand::prelude::*;
    use rand_chacha::ChaCha8Rng;

    use crate::core::{MutableTree, DELETED_LOG_WEIGHT};

    /// The largest log-weight below 1024, the top of the highest range a
    /// finite `f64` weight can fall in.
    const MAX_LOG_WEIGHT: f64 = f64::from_bits(1024.0_f64.to_bits() - 1);

    /// Convert a validated weight to the log-weight the tree stores.
    ///
    /// Zero becomes the deleted sentinel. The logarithm of the very largest
    /// floats rounds up to 1024, which would read back as infinity and put
    /// the weight in a range above every finite weight, so it is held just
    /// below.
    fn to_log_weight(weight: f64) -> f64 {
        if weight == 0.0 {
            DELETED_LOG_WEIGHT
        } else {
            weight.log2().min(MAX_LOG_WEIGHT)
        }
    }

    /// Whether a stored weight matches one being searched for.
    fn weights_match(stored: f64, wanted: f64) -> bool {
        // Exact equality first: the difference of two huge weights can be
        // far above the tolerance, and that of two infinities is NaN.
        #[allow(clippy::float_cmp)]
        let equal = stored == wanted;
        equal || (stored - wanted).abs() < 1e-10
    }

    /// Extract a list index from a Python object.
    ///
    /// An integer too large for a machine word is out of bounds for any
    /// list, so it is an `IndexError` as it is for `list`.
    fn extract_index(key: &Bound<'_, PyAny>) -> PyResult<isize> {
        key.extract::<isize>().map_err(|err| {
            if err.is_instance_of::<PyOverflowError>(key.py()) {
                PyIndexError::new_err("index out of bounds")
            } else {
                PyTypeError::new_err("indices must be integers or slices")
            }
        })
    }

    /// A dynamic weighted random sampler that behaves like a Python list.
    ///
    /// Implements the data structure from "Dynamic Generation of Discrete Random Variates"
    /// by Matias, Vitter, and Ni (1993/2003).
    ///
    /// Appending, popping from the end and changing a weight are incremental.
    /// Operations that shift the indices of other elements (inserting or
    /// deleting anywhere else, reversing, sorting) rebuild the sampler, taking
    /// linear time. Setting a weight to 0 excludes an element from sampling
    /// but keeps it in the list.
    #[pyclass]
    pub struct SamplerList {
        /// The mutable tree data structure. It may hold more elements than
        /// `weights`: popped elements stay behind as deleted slots, which
        /// later appends reuse.
        tree: MutableTree,
        /// The weights exactly as given. The tree stores their logarithms,
        /// which do not convert back exactly.
        weights: Vec<f64>,
        /// Internal random number generator (`ChaCha8` for reproducibility)
        rng: ChaCha8Rng,
    }

    impl SamplerList {
        /// Set the weight of an existing element.
        fn set_weight(&mut self, idx: usize, weight: f64) {
            self.weights[idx] = weight;
            self.tree.update(idx, to_log_weight(weight));
        }

        /// Validate a weight value for append/insert (must be positive).
        fn validate_positive_weight(weight: f64) -> PyResult<()> {
            if weight <= 0.0 {
                return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                    "weight must be positive",
                ));
            }
            if !weight.is_finite() {
                return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                    "weight must be finite (not infinity or NaN)",
                ));
            }
            Ok(())
        }

        /// Validate a weight value for construction/update (can be zero for
        /// soft exclusion).
        fn validate_nonnegative_weight(weight: f64) -> PyResult<()> {
            if weight < 0.0 {
                return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                    "weight must be non-negative",
                ));
            }
            if !weight.is_finite() {
                return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                    "weight must be finite (not infinity or NaN)",
                ));
            }
            Ok(())
        }

        /// Map a Python index (possibly negative) to a valid internal index.
        #[allow(clippy::cast_sign_loss)]
        fn map_index(&self, index: isize) -> PyResult<usize> {
            let len = self.weights.len();
            let idx = if index < 0 {
                // Not `-index`, which overflows for the most negative index.
                let positive = index.unsigned_abs();
                if positive > len {
                    return Err(PyErr::new::<pyo3::exceptions::PyIndexError, _>(
                        "index out of bounds",
                    ));
                }
                len - positive
            } else {
                index as usize
            };
            if idx >= len {
                return Err(PyErr::new::<pyo3::exceptions::PyIndexError, _>(
                    "index out of bounds",
                ));
            }
            Ok(idx)
        }

        /// Assign `new_weights` to the given slice, resizing if needed.
        #[allow(clippy::cast_sign_loss, clippy::cast_possible_wrap)]
        fn set_slice(&mut self, slice: &Bound<'_, PySlice>, new_weights: Vec<f64>) -> PyResult<()> {
            for &w in &new_weights {
                Self::validate_nonnegative_weight(w)?;
            }

            let len = self.weights.len();
            let indices = slice.indices(len as isize)?;
            let py_indices = slice_indices(slice, len)?;

            // For extended slices (step != 1), require exact length match (like Python)
            if indices.step != 1 {
                if new_weights.len() != py_indices.len() {
                    return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                        "attempt to assign sequence of size {} to extended slice of size {}",
                        new_weights.len(),
                        py_indices.len()
                    )));
                }
                // Same size, just update in place
                for (&idx, &weight) in py_indices.iter().zip(new_weights.iter()) {
                    self.set_weight(idx, weight);
                }
                return Ok(());
            }

            // For step=1 slices, support resizing (like Python)
            if new_weights.len() == py_indices.len() {
                // Same size, just update in place (faster)
                for (&idx, &weight) in py_indices.iter().zip(new_weights.iter()) {
                    self.set_weight(idx, weight);
                }
            } else {
                // Different size, need to rebuild. A slice whose stop is
                // before its start is empty, at its start (like Python).
                let start = (indices.start.max(0) as usize).min(len);
                let stop = (indices.stop.max(0) as usize).clamp(start, len);

                // Replace the slice with new weights
                let mut current = self.weights.clone();
                current.splice(start..stop, new_weights);

                // Rebuild from new weights
                self.rebuild_from_weights(current);
            }
            Ok(())
        }

        /// Assign `weight` to the element at the given (possibly negative) index.
        fn set_index(&mut self, index: isize, weight: f64) -> PyResult<()> {
            Self::validate_nonnegative_weight(weight)?;
            let idx = self.map_index(index)?;
            self.set_weight(idx, weight);
            Ok(())
        }

        /// Append already-collected weights, validating them all first.
        fn extend_weights(&mut self, weights: Vec<f64>) -> PyResult<()> {
            for &w in &weights {
                Self::validate_positive_weight(w)?;
            }
            for w in weights {
                self.append(w)?;
            }
            Ok(())
        }
    }

    /// Get Python indices from a slice, given the current length.
    #[allow(clippy::cast_possible_wrap, clippy::cast_sign_loss)]
    fn slice_indices(slice: &Bound<'_, PySlice>, len: usize) -> PyResult<Vec<usize>> {
        let indices = slice.indices(len as isize)?;
        let mut result = Vec::new();
        let mut i = indices.start;
        // A step near the largest integer overflows when added to the index;
        // the slice ends there, as the next index would be out of range.
        while (indices.step > 0 && i < indices.stop) || (indices.step < 0 && i > indices.stop) {
            result.push(i as usize);
            match i.checked_add(indices.step) {
                Some(next) => i = next,
                None => break,
            }
        }
        Ok(result)
    }

    /// Collect the floats from an arbitrary Python iterable.
    fn collect_weights(iterable: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
        iterable.try_iter()?.map(|item| item?.extract()).collect()
    }

    #[pymethods]
    impl SamplerList {
        /// Create a new sampler from a list of weights.
        ///
        /// Weights must be non-negative. A weight of 0 gives an element that
        /// is in the list but never sampled, as setting its weight to 0
        /// later would, so that a sampler can always be rebuilt from its own
        /// weights.
        ///
        /// # Arguments
        ///
        /// * `weights` - List of non-negative weights (can be empty)
        /// * `seed` - Optional seed for the random number generator. If None, uses entropy
        ///
        /// # Errors
        ///
        /// Returns error if weights contains negative, infinite or NaN values.
        #[new]
        #[pyo3(signature = (weights=None, *, seed=None))]
        #[allow(clippy::needless_pass_by_value)]
        pub fn new(weights: Option<Vec<f64>>, seed: Option<u64>) -> PyResult<Self> {
            let weights = weights.unwrap_or_default();
            for &w in &weights {
                Self::validate_nonnegative_weight(w)?;
            }
            let tree = MutableTree::new(weights.iter().copied().map(to_log_weight).collect());
            let rng = seed.map_or_else(ChaCha8Rng::from_entropy, ChaCha8Rng::seed_from_u64);
            Ok(Self { tree, weights, rng })
        }

        /// Return the number of elements.
        #[allow(clippy::missing_const_for_fn)] // pymethod cannot be const
        fn __len__(&self) -> usize {
            self.weights.len()
        }

        /// Get the weight at the given index or slice.
        ///
        /// Supports negative indices and slices like Python lists.
        ///
        /// # Errors
        ///
        /// Returns error if index is out of bounds.
        #[allow(deprecated)]
        fn __getitem__(&self, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
            if let Ok(slice) = key.downcast::<PySlice>() {
                // Handle slice
                let py_indices = slice_indices(slice, self.weights.len())?;
                let weights: Vec<f64> = py_indices.iter().map(|&i| self.weights[i]).collect();
                Ok(weights.into_pyobject(py)?.into_any().unbind())
            } else {
                // Handle integer index
                let idx = self.map_index(extract_index(key)?)?;
                Ok(self.weights[idx].into_pyobject(py)?.into_any().unbind())
            }
        }

        /// Set the weight at the given index or slice.
        ///
        /// Setting weight to 0 excludes the element from sampling but keeps it
        /// in the list (indices stay stable).
        ///
        /// For slices, if the value has a different length than the slice,
        /// the list is resized accordingly (like Python lists).
        ///
        /// # Errors
        ///
        /// Returns error if weight is negative, infinite, NaN, or index is out of bounds.
        #[allow(deprecated)]
        #[allow(clippy::cast_sign_loss, clippy::cast_possible_wrap)]
        fn __setitem__(
            slf: &Bound<'_, Self>,
            key: &Bound<'_, PyAny>,
            value: &Bound<'_, PyAny>,
        ) -> PyResult<()> {
            // Read the value before borrowing `slf` mutably: the value may be
            // (or iterate over) this very sampler, e.g. `s[:] = s`.
            if let Ok(slice) = key.downcast::<PySlice>() {
                let new_weights = collect_weights(value)?;
                slf.borrow_mut().set_slice(slice, new_weights)
            } else {
                let index = extract_index(key)?;
                let weight: f64 = value.extract()?;
                slf.borrow_mut().set_index(index, weight)
            }
        }
        /// Check if a weight value exists among elements.
        fn __contains__(&self, weight: f64) -> bool {
            self.weights.iter().any(|&w| weights_match(w, weight))
        }

        /// Return an iterator over all weights.
        ///
        /// Like a list's, the iterator reads the sampler as it goes, so it
        /// sees changes made after it was created.
        fn __iter__(slf: Bound<'_, Self>) -> PyWeightIterator {
            PyWeightIterator {
                list: Some(slf.unbind()),
                index: 0,
            }
        }

        // =====================================================================
        // Python list-like operations (stable indices only)
        // =====================================================================

        /// Append a weight to the end.
        ///
        /// If we previously popped elements, reuses the soft-deleted slot.
        /// Otherwise, inserts a new element.
        ///
        /// # Errors
        ///
        /// Returns error if weight is non-positive, infinite, or NaN.
        pub fn append(&mut self, weight: f64) -> PyResult<()> {
            Self::validate_positive_weight(weight)?;
            let log_weight = to_log_weight(weight);

            if self.weights.len() < self.tree.len() {
                // Reuse a popped slot - just update the weight
                self.tree.update(self.weights.len(), log_weight);
            } else {
                // Insert a new element
                self.tree.insert(log_weight);
            }
            self.weights.push(weight);
            Ok(())
        }

        /// Extend the sampler with the weights from any iterable.
        ///
        /// # Errors
        ///
        /// Returns error if any weight is non-positive, infinite, or NaN.
        pub fn extend(slf: &Bound<'_, Self>, weights: &Bound<'_, PyAny>) -> PyResult<()> {
            // Read the weights before borrowing `slf` mutably: the iterable
            // may be (or iterate over) this very sampler, e.g. `s.extend(s)`.
            let weights = collect_weights(weights)?;
            slf.borrow_mut().extend_weights(weights)
        }

        /// Remove and return the last weight.
        ///
        /// # Errors
        ///
        /// Returns error if the sampler is empty.
        pub fn pop(&mut self) -> PyResult<f64> {
            let weight = self
                .weights
                .pop()
                .ok_or_else(|| PyIndexError::new_err("pop from empty list"))?;
            self.tree.delete(self.weights.len());
            Ok(weight)
        }

        /// Find the first index of an element with the given weight.
        ///
        /// # Errors
        ///
        /// Returns error if no element with this weight exists.
        #[allow(clippy::missing_errors_doc)]
        pub fn index(&self, weight: f64) -> PyResult<usize> {
            self.weights
                .iter()
                .position(|&w| weights_match(w, weight))
                .ok_or_else(|| {
                    PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                        "{weight} is not in list"
                    ))
                })
        }

        /// Count the number of elements with the given weight.
        #[must_use]
        pub fn count(&self, weight: f64) -> usize {
            self.weights
                .iter()
                .filter(|&&w| weights_match(w, weight))
                .count()
        }

        /// Remove all elements.
        ///
        /// After calling `clear()`, the sampler will be empty (len = 0).
        pub fn clear(&mut self) {
            self.tree = MutableTree::new(vec![]);
            self.weights.clear();
        }

        /// Sample a random index according to the weight distribution.
        ///
        /// Returns an index j with probability `w_j / sum(w_i)`.
        /// Uses O(log* N) expected time.
        ///
        /// Elements with weight 0 are excluded from sampling.
        ///
        /// Uses the internal RNG. For reproducible results, create the sampler
        /// with a seed: `SamplerList(weights, seed=12345)`.
        ///
        /// # Errors
        ///
        /// Returns error if the sampler is empty or all elements have weight 0.
        pub fn sample(&mut self) -> PyResult<usize> {
            if self.weights.is_empty() {
                return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                    "cannot sample from empty list",
                ));
            }
            self.tree.sample(&mut self.rng).ok_or_else(|| {
                PyErr::new::<pyo3::exceptions::PyValueError, _>(
                    "cannot sample: all elements have weight 0",
                )
            })
        }

        /// Reseed the internal random number generator.
        ///
        /// # Arguments
        ///
        /// * `seed` - New seed value for the RNG
        pub fn seed(&mut self, seed: u64) {
            self.rng = ChaCha8Rng::seed_from_u64(seed);
        }

        /// Return a string representation.
        ///
        /// Weights are written as Python writes them, so that the result is
        /// a Python expression that evaluates to a sampler with the same
        /// weights.
        fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
            let weights = self
                .weights
                .iter()
                .map(|&weight| Ok(PyFloat::new(py, weight).repr()?.to_string()))
                .collect::<PyResult<Vec<String>>>()?;
            Ok(format!("SamplerList([{}])", weights.join(", ")))
        }

        // =====================================================================
        // List mutation methods (rebuild-based implementation)
        // =====================================================================

        /// Helper to rebuild the tree from a new list of weights.
        fn rebuild_from_weights(&mut self, weights: Vec<f64>) {
            self.tree = MutableTree::new(weights.iter().copied().map(to_log_weight).collect());
            self.weights = weights;
        }

        /// Delete the element at the given index.
        ///
        /// This shifts all subsequent indices down by one.
        ///
        /// # Errors
        ///
        /// Returns error if index is out of bounds.
        fn __delitem__(&mut self, index: &Bound<'_, PyAny>) -> PyResult<()> {
            let idx = self.map_index(extract_index(index)?)?;
            let mut weights = self.weights.clone();
            weights.remove(idx);
            self.rebuild_from_weights(weights);
            Ok(())
        }

        /// Insert a weight at the given index.
        ///
        /// All elements at and after this index are shifted right.
        ///
        /// # Errors
        ///
        /// Returns error if weight is non-positive, infinite, or NaN.
        #[allow(clippy::cast_sign_loss)]
        pub fn insert(&mut self, index: isize, weight: f64) -> PyResult<()> {
            Self::validate_positive_weight(weight)?;
            // Allow inserting at len (append equivalent)
            let len = self.weights.len();
            let idx = if index < 0 {
                len.saturating_sub(index.unsigned_abs())
            } else {
                (index as usize).min(len) // Clamp to end like Python
            };
            let mut weights = self.weights.clone();
            weights.insert(idx, weight);
            self.rebuild_from_weights(weights);
            Ok(())
        }

        /// Remove the first element with the given weight.
        ///
        /// # Errors
        ///
        /// Returns error if no element with this weight exists.
        pub fn remove(&mut self, weight: f64) -> PyResult<()> {
            let idx = self.index(weight)?;
            let mut weights = self.weights.clone();
            weights.remove(idx);
            self.rebuild_from_weights(weights);
            Ok(())
        }

        /// Reverse the order of elements in place.
        pub fn reverse(&mut self) {
            let mut weights = self.weights.clone();
            weights.reverse();
            self.rebuild_from_weights(weights);
        }

        /// Return a copy of the weights as a Python list.
        fn copy(&self) -> Vec<f64> {
            self.weights.clone()
        }

        /// Sort the weights in place.
        ///
        /// # Arguments
        ///
        /// * `reverse` - If True, sort in descending order (default: False)
        ///
        /// Like `list.sort`, the sort is stable in either direction.
        #[pyo3(signature = (*, reverse=false))]
        pub fn sort(&mut self, reverse: bool) {
            // Weights are never NaN, so they always compare.
            let compare = |a: &f64, b: &f64| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal);
            let mut weights = self.weights.clone();
            // The sort is stable. Sorting by the reversed comparison, rather
            // than reversing the sorted weights, keeps it so in reverse:
            // equal weights (0.0 and -0.0) stay in their original order.
            if reverse {
                weights.sort_by(|a, b| compare(b, a));
            } else {
                weights.sort_by(compare);
            }
            self.rebuild_from_weights(weights);
        }

        // =====================================================================
        // Internal testing utilities (not part of public API)
        // =====================================================================

        /// Run a chi-squared goodness-of-fit test on this sampler.
        ///
        /// This is an internal testing method, not part of the public API.
        /// The leading underscore indicates it should not be relied upon.
        #[pyo3(name = "_test_distribution")]
        #[pyo3(signature = (num_samples=10000, seed=None))]
        #[allow(clippy::items_after_statements)]
        #[allow(clippy::too_many_lines)]
        pub fn test_distribution(
            &self,
            num_samples: usize,
            seed: Option<u64>,
        ) -> PyChiSquaredResult {
            use rand::prelude::*;
            use rand_chacha::ChaCha8Rng;

            let n = self.weights.len();

            // Get log weights from tree
            let log_weights: Vec<f64> = (0..n)
                .map(|i| {
                    self.tree
                        .element_log_weight(i)
                        .unwrap_or(DELETED_LOG_WEIGHT)
                })
                .collect();

            // Convert log weights to regular weights (for expected probability calculation)
            let max_log = log_weights
                .iter()
                .copied()
                .filter(|&lw| lw != DELETED_LOG_WEIGHT)
                .fold(f64::NEG_INFINITY, f64::max);

            // If all deleted, return early
            if max_log == f64::NEG_INFINITY {
                return PyChiSquaredResult {
                    chi_squared: 0.0,
                    degrees_of_freedom: 0,
                    p_value: 1.0,
                    num_samples: 0,
                    excluded_count: n,
                    unexpected_samples: 0,
                };
            }

            let weights: Vec<f64> = log_weights
                .iter()
                .map(|&lw| {
                    if lw == DELETED_LOG_WEIGHT {
                        0.0
                    } else {
                        (lw - max_log).exp2()
                    }
                })
                .collect();
            let total_weight: f64 = weights.iter().sum();

            // Helper to do sampling with a given RNG using the actual tree-based algorithm
            fn do_sampling<R: Rng>(
                tree: &MutableTree,
                rng: &mut R,
                num_samples: usize,
                n: usize,
            ) -> Vec<usize> {
                let mut observed = vec![0usize; n];
                for _ in 0..num_samples {
                    if let Some(idx) = tree.sample(rng) {
                        if idx < n {
                            observed[idx] += 1;
                        }
                    }
                }
                observed
            }

            // Count observed occurrences by sampling using the tree-based algorithm
            let tree = &self.tree;
            let observed = seed.map_or_else(
                || {
                    let mut rng = rand::thread_rng();
                    do_sampling(tree, &mut rng, num_samples, n)
                },
                |s| {
                    let mut rng = ChaCha8Rng::seed_from_u64(s);
                    do_sampling(tree, &mut rng, num_samples, n)
                },
            );

            // Calculate expected counts and identify excluded indices
            // Chi-squared test requires expected counts >= ~5 for validity
            const MIN_EXPECTED_CHI2: f64 = 5.0;
            #[allow(clippy::cast_precision_loss)]
            let num_samples_f64 = num_samples as f64;

            let mut included_observed = Vec::new();
            let mut included_weights = Vec::new();
            let mut excluded_count = 0usize;
            let mut unexpected_samples = 0usize;

            for (i, &w) in weights.iter().enumerate() {
                let expected = (w / total_weight) * num_samples_f64;
                if expected >= MIN_EXPECTED_CHI2 {
                    included_observed.push(observed[i]);
                    included_weights.push(w);
                } else if w > 0.0 {
                    excluded_count += 1;
                } else {
                    excluded_count += 1;
                    if observed[i] > 0 {
                        unexpected_samples += observed[i];
                    }
                }
            }

            // If we have unexpected samples in "impossible" indices, fail immediately
            if unexpected_samples > 0 {
                return PyChiSquaredResult {
                    chi_squared: f64::INFINITY,
                    degrees_of_freedom: 0,
                    p_value: 0.0,
                    num_samples,
                    excluded_count,
                    unexpected_samples,
                };
            }

            // If no indices are included (all weights too small), skip chi-squared
            if included_observed.is_empty() {
                return PyChiSquaredResult {
                    chi_squared: 0.0,
                    degrees_of_freedom: 0,
                    p_value: 1.0,
                    num_samples,
                    excluded_count,
                    unexpected_samples: 0,
                };
            }

            // Recalculate total samples for included indices
            let included_total: usize = included_observed.iter().sum();

            // Run chi-squared only on included indices
            let result = crate::core::chi_squared_from_counts(
                &included_observed,
                &included_weights,
                included_total,
            );

            PyChiSquaredResult {
                chi_squared: result.chi_squared,
                degrees_of_freedom: result.degrees_of_freedom,
                p_value: result.p_value,
                num_samples: result.num_samples,
                excluded_count,
                unexpected_samples: 0,
            }
        }
    }

    /// Result of a chi-squared goodness-of-fit test (internal use only).
    /// Not exported in the public module API.
    #[pyclass(name = "_ChiSquaredResult")]
    #[derive(Clone)]
    pub struct PyChiSquaredResult {
        #[pyo3(get)]
        pub chi_squared: f64,
        #[pyo3(get)]
        pub degrees_of_freedom: usize,
        #[pyo3(get)]
        pub p_value: f64,
        #[pyo3(get)]
        pub num_samples: usize,
        #[pyo3(get)]
        pub excluded_count: usize,
        #[pyo3(get)]
        pub unexpected_samples: usize,
    }

    #[pymethods]
    impl PyChiSquaredResult {
        #[must_use]
        pub fn passes(&self, alpha: f64) -> bool {
            self.p_value > alpha
        }

        fn __repr__(&self) -> String {
            format!(
                "_ChiSquaredResult(chi_squared={:.4}, df={}, p_value={:.6}, n={}, excluded={}, unexpected={})",
                self.chi_squared, self.degrees_of_freedom, self.p_value, self.num_samples,
                self.excluded_count, self.unexpected_samples
            )
        }
    }

    /// Result of a likelihood-based statistical test (internal use only).
    #[pyclass(name = "_LikelihoodTestResult")]
    #[derive(Clone)]
    pub struct PyLikelihoodTestResult {
        #[pyo3(get)]
        pub observed_log_likelihood: f64,
        #[pyo3(get)]
        pub expected_log_likelihood: f64,
        #[pyo3(get)]
        pub variance: f64,
        #[pyo3(get)]
        pub z_score: f64,
        #[pyo3(get)]
        pub p_value: f64,
        #[pyo3(get)]
        pub num_samples: usize,
    }

    #[pymethods]
    impl PyLikelihoodTestResult {
        #[must_use]
        pub fn passes(&self, alpha: f64) -> bool {
            self.p_value > alpha
        }

        fn __repr__(&self) -> String {
            format!(
                "_LikelihoodTestResult(observed={:.4}, expected={:.4}, var={:.4}, z={:.4}, p={:.6}, n={})",
                self.observed_log_likelihood, self.expected_log_likelihood,
                self.variance, self.z_score, self.p_value, self.num_samples
            )
        }
    }

    /// Run a likelihood-based statistical test on a sampler.
    ///
    /// This is a standalone function (not a method) for testing the sampler's
    /// correctness with dynamic weight updates.
    ///
    /// # Arguments
    ///
    /// * `initial_weights` - Initial list of non-negative, finite weights, not all zero
    /// * `num_samples` - Number of samples to take (must be >= 100)
    /// * `assignments` - List of (`sample_index`, `weight_index`, `new_weight`) tuples
    /// * `seed` - Optional seed for reproducibility
    ///
    /// # Returns
    ///
    /// A `_LikelihoodTestResult` with the test statistics.
    ///
    /// # Errors
    ///
    /// Returns a `ValueError` if the inputs are invalid or the assignments
    /// cause all weights to become zero during the test.
    // PyO3 extracts Python lists into owned `Vec`s, so these cannot be slices.
    #[allow(clippy::needless_pass_by_value)]
    #[pyfunction]
    #[pyo3(name = "_likelihood_test")]
    #[pyo3(signature = (initial_weights, num_samples, assignments, seed=None))]
    pub fn py_likelihood_test(
        initial_weights: Vec<f64>,
        num_samples: usize,
        assignments: Vec<(usize, usize, f64)>,
        seed: Option<u64>,
    ) -> PyResult<PyLikelihoodTestResult> {
        use crate::core::{likelihood_test, Assignment};

        // Validate inputs
        if num_samples < 100 {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "num_samples must be at least 100",
            ));
        }
        if initial_weights.is_empty() {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "initial_weights cannot be empty",
            ));
        }
        if !initial_weights.iter().any(|&w| w > 0.0) {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "at least one weight must be positive",
            ));
        }
        for &weight in &initial_weights {
            if !weight.is_finite() {
                return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                    "initial weight must be finite",
                ));
            }
            if weight < 0.0 {
                return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                    "initial weight must be non-negative",
                ));
            }
        }

        // Validate assignments
        for &(sample_idx, _, weight) in &assignments {
            if sample_idx >= num_samples {
                return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                    "assignment sample_index {sample_idx} is >= num_samples {num_samples}"
                )));
            }
            if !weight.is_finite() {
                return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                    "assignment weight must be finite",
                ));
            }
            if weight < 0.0 {
                return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                    "assignment weight must be non-negative",
                ));
            }
        }

        // Convert assignments
        let rust_assignments: Vec<Assignment> = assignments
            .into_iter()
            .map(|(sample_index, weight_index, new_weight)| Assignment {
                sample_index,
                weight_index,
                new_weight,
            })
            .collect();

        // Run the test
        let result = seed.map_or_else(
            || {
                let mut rng = rand::thread_rng();
                likelihood_test(&initial_weights, num_samples, &rust_assignments, &mut rng)
            },
            |s| {
                let mut rng = ChaCha8Rng::seed_from_u64(s);
                likelihood_test(&initial_weights, num_samples, &rust_assignments, &mut rng)
            },
        );

        match result {
            Ok(r) => Ok(PyLikelihoodTestResult {
                observed_log_likelihood: r.observed_log_likelihood,
                expected_log_likelihood: r.expected_log_likelihood,
                variance: r.variance,
                z_score: r.z_score,
                p_value: r.p_value,
                num_samples: r.num_samples,
            }),
            Err(e) => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(e)),
        }
    }

    /// Iterator over weights in a `SamplerList`.
    ///
    /// Reads the list by index as it goes, as a list iterator does.
    #[pyclass]
    pub struct PyWeightIterator {
        /// The list being iterated over, until the iterator is exhausted.
        list: Option<Py<SamplerList>>,
        /// The index of the next weight to yield.
        index: usize,
    }

    #[pymethods]
    impl PyWeightIterator {
        #[allow(clippy::missing_const_for_fn)] // pymethod cannot be const
        fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
            slf
        }

        fn __next__(&mut self, py: Python<'_>) -> Option<f64> {
            let weight = self
                .list
                .as_ref()?
                .borrow(py)
                .weights
                .get(self.index)
                .copied();
            if weight.is_some() {
                self.index += 1;
            } else {
                // Exhausted for good, even if the list grows again.
                self.list = None;
            }
            weight
        }
    }

    // =========================================================================
    // SamplerDict - A dict-like type with weighted random sampling
    // =========================================================================

    use std::collections::HashMap;

    /// A dictionary-like type with weighted random sampling.
    ///
    /// Keys are strings. Values are non-negative floats representing weights.
    ///
    /// The `sample()` method returns a random key with probability proportional
    /// to its weight.
    ///
    /// # Implementation
    ///
    /// Uses a `Vec` of keys, a `HashMap` from key to index, and a
    /// `MutableTree` of the weights at those indices. Deleting a key moves
    /// the last key into its place (swap-remove), so no index is left unused.
    #[pyclass]
    pub struct SamplerDict {
        /// Keys stored in order (with swap-remove on delete)
        keys: Vec<String>,
        /// Maps keys to their index in the vec
        key_to_index: HashMap<String, usize>,
        /// The weights exactly as given, at the indices of their keys
        weights: Vec<f64>,
        /// The tree stores log-weights at corresponding indices. It may hold
        /// more elements than `keys`: deleted slots that later inserts reuse.
        tree: MutableTree,
        /// Internal random number generator
        rng: ChaCha8Rng,
    }

    impl SamplerDict {
        /// Read the key-weight pairs of a Python mapping, in its order.
        ///
        /// Any mapping will do (a `dict`, another `SamplerDict`, a
        /// `MappingProxyType`, ...), but nothing else.
        fn collect_items(mapping: &Bound<'_, PyAny>) -> PyResult<Vec<(String, f64)>> {
            let mapping = mapping
                .cast::<PyMapping>()
                .map_err(|_| PyTypeError::new_err("expected a mapping of keys to weights"))?;
            let items: Vec<(String, f64)> = mapping
                .items()?
                .iter()
                .map(|item| item.extract())
                .collect::<PyResult<_>>()?;
            for &(_, weight) in &items {
                Self::validate_weight(weight)?;
            }
            Ok(items)
        }

        /// Set the weight for a key, inserting the key if it is new.
        ///
        /// The weight must already have been validated.
        fn set_weight(&mut self, key: &str, weight: f64) {
            let log_weight = to_log_weight(weight);

            if let Some(&idx) = self.key_to_index.get(key) {
                // Update existing key's weight
                self.weights[idx] = weight;
                self.tree.update(idx, log_weight);
            } else {
                // Insert new key
                let new_idx = self.keys.len();
                self.keys.push(key.to_string());
                self.weights.push(weight);
                self.key_to_index.insert(key.to_string(), new_idx);

                // Reuse deleted slot if available, otherwise insert new
                if new_idx < self.tree.len() {
                    self.tree.update(new_idx, log_weight);
                } else {
                    self.tree.insert(log_weight);
                }
            }
        }

        /// Validate a weight value (must be non-negative and finite).
        fn validate_weight(weight: f64) -> PyResult<()> {
            if weight < 0.0 {
                return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                    "weight must be non-negative",
                ));
            }
            if !weight.is_finite() {
                return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                    "weight must be finite (not infinity or NaN)",
                ));
            }
            Ok(())
        }
    }

    #[pymethods]
    impl SamplerDict {
        /// Create a new `SamplerDict`, optionally initialized with weights.
        ///
        /// # Arguments
        ///
        /// * `weights` - Optional mapping of keys to weights (can be empty or None)
        /// * `seed` - Optional seed for the random number generator
        ///
        /// # Errors
        ///
        /// Returns error if any weight is negative, infinite, or NaN.
        #[new]
        #[pyo3(signature = (weights=None, *, seed=None))]
        pub fn new(weights: Option<&Bound<'_, PyAny>>, seed: Option<u64>) -> PyResult<Self> {
            let rng = seed.map_or_else(ChaCha8Rng::from_entropy, ChaCha8Rng::seed_from_u64);

            // Keys take the dict's own order, so that the same dict and seed
            // always give the same samples.
            let items = weights.map(Self::collect_items).transpose()?;

            let mut result = Self {
                keys: Vec::new(),
                key_to_index: HashMap::new(),
                weights: Vec::new(),
                tree: MutableTree::new(vec![]),
                rng,
            };
            for (key, weight) in items.unwrap_or_default() {
                result.set_weight(&key, weight);
            }
            Ok(result)
        }

        /// Return the number of keys.
        #[allow(clippy::missing_const_for_fn)]
        fn __len__(&self) -> usize {
            self.keys.len()
        }

        /// Get the weight for a key.
        ///
        /// # Errors
        ///
        /// Returns `KeyError` if the key is not present.
        fn __getitem__(&self, key: &str) -> PyResult<f64> {
            match self.key_to_index.get(key) {
                Some(&idx) => Ok(self.weights[idx]),
                None => Err(PyErr::new::<pyo3::exceptions::PyKeyError, _>(
                    key.to_string(),
                )),
            }
        }

        /// Set the weight for a key.
        ///
        /// If the key already exists, updates its weight.
        /// If the key is new, inserts it.
        ///
        /// Setting weight to 0 keeps the key present but excludes it from sampling.
        ///
        /// # Errors
        ///
        /// Returns `ValueError` if weight is negative, infinite, or NaN.
        fn __setitem__(&mut self, key: &str, weight: f64) -> PyResult<()> {
            Self::validate_weight(weight)?;
            self.set_weight(key, weight);
            Ok(())
        }

        /// Delete a key from the dictionary.
        ///
        /// Uses swap-remove: the last key is moved to the deleted position.
        ///
        /// # Errors
        ///
        /// Returns `KeyError` if the key is not present.
        fn __delitem__(&mut self, key: &str) -> PyResult<()> {
            let Some(&idx) = self.key_to_index.get(key) else {
                return Err(PyErr::new::<pyo3::exceptions::PyKeyError, _>(
                    key.to_string(),
                ));
            };

            let last_idx = self.keys.len() - 1;
            self.weights.swap_remove(idx);

            if idx == last_idx {
                // Deleting the last element - simple pop
                self.keys.pop();
                self.key_to_index.remove(key);
                self.tree.delete(idx);
            } else {
                // Swap-remove: move last key to deleted position
                let last_key = self.keys.pop().unwrap();

                // Update the swapped key's index in the hashmap
                self.key_to_index.remove(key);
                *self.key_to_index.get_mut(&last_key).unwrap() = idx;

                // Put the last key in the deleted position
                self.keys[idx] = last_key;

                // Update tree: copy last weight to deleted position, then delete last
                let last_weight_log = self
                    .tree
                    .element_log_weight(last_idx)
                    .unwrap_or(f64::NEG_INFINITY);
                self.tree.update(idx, last_weight_log);
                self.tree.delete(last_idx);
            }
            Ok(())
        }

        /// Check if a key exists in the dictionary.
        fn __contains__(&self, key: &str) -> bool {
            self.key_to_index.contains_key(key)
        }

        /// Return an iterator over keys.
        fn __iter__(&self) -> PyKeyIterator {
            PyKeyIterator {
                keys: self.keys.clone(),
                index: 0,
            }
        }

        /// Return a list of all keys.
        fn keys(&self) -> Vec<String> {
            self.keys.clone()
        }

        /// Return a list of all weights (values).
        fn values(&self) -> Vec<f64> {
            self.weights.clone()
        }

        /// Return a list of (key, weight) tuples.
        fn items(&self) -> Vec<(String, f64)> {
            self.keys
                .iter()
                .cloned()
                .zip(self.weights.iter().copied())
                .collect()
        }

        /// Get the weight for a key, or a default value if not present.
        ///
        /// # Arguments
        ///
        /// * `key` - The key to look up
        /// * `default` - Value to return if key is not present (default: None)
        #[pyo3(signature = (key, default=None))]
        fn get(&self, key: &str, default: Option<f64>) -> Option<f64> {
            self.key_to_index
                .get(key)
                .map(|&idx| self.weights[idx])
                .or(default)
        }

        /// Remove and return the weight for a key.
        ///
        /// Like `dict.pop`, takes an optional second argument, which is
        /// returned (whatever it is) if the key is not present.
        ///
        /// # Errors
        ///
        /// Returns `KeyError` if the key is not present and no default is
        /// given.
        #[pyo3(signature = (key, *default))]
        fn pop(
            &mut self,
            py: Python<'_>,
            key: &str,
            default: &Bound<'_, PyTuple>,
        ) -> PyResult<Py<PyAny>> {
            if default.len() > 1 {
                return Err(PyTypeError::new_err(format!(
                    "pop expected at most 2 arguments, got {}",
                    default.len() + 1
                )));
            }
            if !self.key_to_index.contains_key(key) {
                if let Ok(default) = default.get_item(0) {
                    return Ok(default.unbind());
                }
            }
            let weight = self.__getitem__(key)?;
            self.__delitem__(key)?;
            Ok(PyFloat::new(py, weight).into_any().unbind())
        }

        /// Update the dictionary with key-weight pairs from another mapping.
        ///
        /// # Errors
        ///
        /// Returns `ValueError` if any weight is invalid, in which case the
        /// dictionary is left unchanged.
        fn update(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<()> {
            // Read and validate everything before changing anything, and
            // before borrowing `slf` mutably: `other` may be this very dict.
            let items = Self::collect_items(other)?;
            let mut this = slf.borrow_mut();
            for (key, weight) in items {
                this.set_weight(&key, weight);
            }
            Ok(())
        }

        /// Remove all keys from the dictionary.
        fn clear(&mut self) {
            self.keys.clear();
            self.key_to_index.clear();
            self.weights.clear();
            self.tree = MutableTree::new(vec![]);
        }

        /// Set a key's weight if not already present.
        ///
        /// Returns the weight for the key (new or existing).
        ///
        /// # Errors
        ///
        /// Returns `ValueError` if the weight is invalid.
        fn setdefault(&mut self, key: &str, default: f64) -> PyResult<f64> {
            if let Some(&idx) = self.key_to_index.get(key) {
                Ok(self.weights[idx])
            } else {
                self.__setitem__(key, default)?;
                Ok(default)
            }
        }

        /// Sample a random key according to the weight distribution.
        ///
        /// Returns a key with probability proportional to its weight.
        /// Keys with weight 0 are excluded from sampling.
        ///
        /// # Errors
        ///
        /// Returns error if the dictionary is empty or all weights are 0.
        pub fn sample(&mut self) -> PyResult<String> {
            if self.keys.is_empty() {
                return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                    "cannot sample from empty dict",
                ));
            }
            match self.tree.sample(&mut self.rng) {
                Some(idx) => Ok(self.keys[idx].clone()),
                None => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                    "cannot sample: all weights are 0",
                )),
            }
        }

        /// Reseed the internal random number generator.
        pub fn seed(&mut self, seed: u64) {
            self.rng = ChaCha8Rng::seed_from_u64(seed);
        }

        /// Return a string representation.
        ///
        /// Keys and weights are written as Python writes them, so that the
        /// result is a valid Python expression.
        fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
            let items = self
                .keys
                .iter()
                .zip(&self.weights)
                .map(|(key, &weight)| {
                    let key = PyString::new(py, key).repr()?;
                    let weight = PyFloat::new(py, weight).repr()?;
                    Ok(format!("{key}: {weight}"))
                })
                .collect::<PyResult<Vec<String>>>()?;
            Ok(format!("SamplerDict({{{}}})", items.join(", ")))
        }
    }

    /// Iterator over keys in a `SamplerDict`.
    #[pyclass]
    pub struct PyKeyIterator {
        keys: Vec<String>,
        index: usize,
    }

    #[pymethods]
    impl PyKeyIterator {
        #[allow(clippy::missing_const_for_fn)]
        fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
            slf
        }

        fn __next__(&mut self) -> Option<String> {
            if self.index >= self.keys.len() {
                return None;
            }
            let key = self.keys[self.index].clone();
            self.index += 1;
            Some(key)
        }
    }

    /// Python module definition
    #[pymodule]
    #[allow(clippy::missing_errors_doc)]
    pub fn dynamic_random_sampler(m: &pyo3::Bound<'_, pyo3::types::PyModule>) -> PyResult<()> {
        m.add_class::<SamplerList>()?;
        m.add_class::<PyWeightIterator>()?;
        m.add_class::<SamplerDict>()?;
        m.add_class::<PyKeyIterator>()?;
        m.add_class::<PyLikelihoodTestResult>()?;
        m.add_function(wrap_pyfunction!(py_likelihood_test, m)?)?;
        Ok(())
    }
}

#[cfg(feature = "python")]
pub use python_bindings::*;
