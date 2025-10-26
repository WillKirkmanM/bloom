use bitvec::prelude::*;
use std::collections::hash_map::RandomState;
use std::f64::consts::LN_2;
use std::hash::{BuildHasher, Hash, Hasher};
use std::marker::PhantomData;

/// A probabilistic data structure for large-scale membership testing.
///
/// Saves enormous memory at the cost of occasional false positives.
/// It will *never* produce a false negative (i.e., if `check` returns
/// `false`, the item is *definitely* not in the set).
#[derive(Debug)]
pub struct BloomFilter<T: ?Sized> {
    /// The underlying bit array.
    bits: BitVec<usize>,
    
    /// The number of hash functions to use (k).
    num_hashes: usize,
    
    /// Hash builder 1, used to create the first hash.
    builder1: RandomState,
    
    /// Hash builder 2, used to create the second hash.
    builder2: RandomState,
    
    /// Zero-sized marker to tell the compiler that we act on type T.
    _phantom: PhantomData<T>,
}

impl<T: Hash + ?Sized> BloomFilter<T> {
    /// Creates a new Bloom filter.
    ///
    /// ## Arguments
    /// * `num_items` (n): The expected number of items you will add.
    /// * `false_positive_rate` (p): The desired false positive rate (e.g., 0.01 for 1%).
    ///
    /// This constructor calculates the optimal bit array size (m) and
    /// number of hash functions (k) based on your inputs.
    pub fn new(num_items: usize, false_positive_rate: f64) -> Self {
        if num_items == 0 || !(false_positive_rate > 0.0 && false_positive_rate < 1.0) {
            // Return an empty, non-functional filter for invalid inputs
            return Self {
                bits: BitVec::new(),
                num_hashes: 0,
                builder1: RandomState::new(),
                builder2: RandomState::new(),
                _phantom: PhantomData,
            };
        }

        let n = num_items as f64;
        let p = false_positive_rate;

        // Calculate optimal bit array size (m)
        // m = - (n * ln(p)) / (ln(2)^2)
        let m = - (n * p.ln()) / (LN_2 * LN_2);
        let m = m.ceil() as usize;

        // Calculate optimal number of hashes (k)
        // k = (m / n) * ln(2)
        let k = (m as f64 / n) * LN_2;
        let k = (k.ceil() as usize).max(1); // Ensure at least 1 hash function

        Self {
            bits: bitvec![usize, Lsb0; 0; m], // Allocate m bits, all set to 0
            num_hashes: k,
            builder1: RandomState::new(),
            builder2: RandomState::new(),
            _phantom: PhantomData,
        }
    }

    /// Adds an item to the Bloom filter.
    ///
    /// This operation is idempotent (adding an item multiple times
    /// has no new effect).
    pub fn add(&mut self, item: &T) {
        if self.bits.is_empty() { return; }

        let indices: Vec<usize> = self.get_indices(item).collect();

        for index in indices {
            // Set the bit at the calculated index to 1
            self.bits.set(index, true);
        }
    }

    /// Checks if an item is *probably* in the set.
    ///
    /// ## Returns
    /// * `true` if the item is *probably* in the set (could be a false positive).
    /// * `false` if the item is *definitely not* in the set.
    pub fn check(&self, item: &T) -> bool {
        if self.bits.is_empty() { return false; }
        
        self.get_indices(item).all(|index| {
            // Check if the bit at the index is 1.
            // .get() is safe, returning None if out of bounds (which shouldn't happen)
            // or Some(bool). We treat None or Some(false) as "not present".
            self.bits.get(index).as_deref().copied().unwrap_or(false)
        })
    }

    /// Returns the number of bits in the filter's bit array.
    pub fn bit_size(&self) -> usize {
        self.bits.len()
    }
    
    /// Returns the number of hash functions being used.
    pub fn num_hashes(&self) -> usize {
        self.num_hashes
    }

    // --- Private Helper Functions ---

    /// Generates two 64-bit hashes from the item.
    /// We use two different `RandomState` (BuildHasher) instances
    /// to get two independent hash functions (SipHash-1-3 by default).
    fn get_two_hashes(&self, item: &T) -> (u64, u64) {
        let mut hasher1 = self.builder1.build_hasher();
        item.hash(&mut hasher1);
        let hash1 = hasher1.finish();

        let mut hasher2 = self.builder2.build_hasher();
        item.hash(&mut hasher2);
        let hash2 = hasher2.finish();

        (hash1, hash2)
    }

    /// Generates `k` indices for the item using double hashing.
    /// This is the Kirsch-Mitzenmacher optimisation:
    /// index(i) = (hash1 + i * hash2) % m
    fn get_indices<'a>(&'a self, item: &'a T) -> impl Iterator<Item = usize> + 'a {
        let (hash1, hash2) = self.get_two_hashes(item);
        let m = self.bits.len() as u64;

        (0..self.num_hashes).map(move |i| {
            let i = i as u64;
            // Use wrapping arithmetic for hash combination
            let index = (hash1.wrapping_add(i.wrapping_mul(hash2))) % m;
            index as usize
        })
    }
}

/// Example usage and false positive rate test
fn main() {
    println!("--- Basic Bloom Filter Test ---");

    // Create a filter for 10,000 items with a 1% (0.01) false positive rate
    let n_items = 10_000;
    let fp_rate = 0.01;
    let mut filter = BloomFilter::new(n_items, fp_rate);

    println!(
        "Created filter for {} items with {} FP rate.",
        n_items, fp_rate
    );
    println!("  -> Optimal bit array size (m): {} bits", filter.bit_size());
    println!(
        "  -> Optimal hash functions (k): {}",
        filter.num_hashes()
    );

    // Add some items
    filter.add("hello");
    filter.add("world");
    filter.add(&format!("{:?}", [1, 2, 3]));

    // Check for items
    println!("\n--- Membership Checks ---");
    println!("Check 'hello': {}", filter.check("hello")); // true
    println!("Check 'world': {}", filter.check("world")); // true
    println!("Check &[1, 2, 3]: {}", filter.check(&format!("{:?}", [1, 2, 3]))); // true
    
    // Check for an item not in the set
    println!("Check 'rust': {}", filter.check("rust")); // false (probably)
    println!("Check &[4, 5, 6]: {}", filter.check(&format!("{:?}", [4, 5, 6]))); // false (probably)

    // --- False Positive Rate Test ---
    println!("\n--- False Positive Rate Test ---");
    
    let n_insertions = 100_000;
    let n_tests = 10_000;
    let fp_rate_target = 0.01; // 1%
    
    // We expect 100k items, want 1% FP rate
    let mut fp_filter = BloomFilter::new(n_insertions, fp_rate_target);

    // 1. Add `n_insertions` items
    for i in 0..n_insertions {
        fp_filter.add(&format!("item-{}", i));
    }

    // 2. Check `n_tests` *different* items
    let mut false_positives = 0;
    for i in n_insertions..(n_insertions + n_tests) {
        if fp_filter.check(&format!("item-{}", i)) {
            false_positives += 1;
        }
    }

    let actual_fp_rate = false_positives as f64 / n_tests as f64;

    println!("Inserted {} items.", n_insertions);
    println!("Tested {} *new* items for membership.", n_tests);
    println!("Target false positive rate: {}%", fp_rate_target * 100.0);
    println!(
        "Actual false positive rate: {:.4}% ({}/{})",
        actual_fp_rate * 100.0,
        false_positives,
        n_tests
    );

    // Check if the test was successful
    if actual_fp_rate <= fp_rate_target * 1.1 {
        println!("✅ Test Passed: Actual rate is close to target.");
    } else {
        println!("⚠️ Test Warning: Actual rate is higher than target.");
    }
}