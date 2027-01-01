#![no_std]
#[cfg(feature = "serde_impl")]
pub mod serde;
pub mod set;

use core::{
    iter::FromIterator,
    ops::{Index, IndexMut},
};

extern crate alloc;

use alloc::vec::{self, Vec};

#[cfg(target_pointer_width = "64")]
const U32_MAX_LEN: usize = u32::MAX as usize + 1;
#[cfg(not(target_pointer_width = "64"))]
const U32_MAX_LEN: usize = usize::MAX;

/// A std::vec::Vec based Map, motivated by the fact that, for some key types,
/// iterating over a vector can be faster than other methods for small maps.
///
/// Most of the operations on this map implementation work in O(n), including
/// some of the ones that are O(1) in HashMap. However, optimizers can work magic with
/// contiguous arrays like Vec, and so for small sets (up to 256 elements for integer keys,
/// for example), iterating through a vector actually yields better performance than the
/// less branch- and cache-predictable hash maps.
///
/// To keep item removal fast, this container doesn't form guaranties on item ordering,
/// nor on the stability of the ordering.
///
/// The good news about that is that you're free to mutate keys if your use-case requires that,
/// though I wouldn't recommend it: the underlying vector can be accessed through the unsafe part
/// of the API, in hopes to discourage you from using it.
///
/// Checking equality between maps is defined as "both maps are the same set", and performs worst
/// for maps that are permutations of each other.
#[derive(Clone)]
pub struct VecMap<K, V> {
    keys: Vec<K>,
    values: Vec<V>,
}

// #[invariant(self.keys.len() == self.values.len())]
impl<K, V> VecMap<K, V> {
    pub fn new() -> Self
    where
        K: PartialEq,
    {
        Self::with_capacity(0)
    }

    pub fn with_capacity(capacity: usize) -> Self
    where
        K: PartialEq,
    {
        VecMap {
            keys: Vec::with_capacity(capacity),
            values: Vec::with_capacity(capacity),
        }
    }

    pub fn len(&self) -> usize {
        self.keys.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn capacity(&self) -> usize {
        self.keys.capacity().min(self.values.capacity())
    }

    pub fn clear(&mut self) {
        self.keys.clear();
        self.values.clear();
    }

    #[inline]
    fn position<Q: PartialEq<K> + ?Sized>(&self, key: &Q) -> Option<usize> {
        self.keys.iter().position(|k| key == k)
    }

    pub fn contains_key<Q: PartialEq<K> + ?Sized>(&self, key: &Q) -> bool {
        self.position(key).is_some()
    }

    pub fn get<'l, Q: PartialEq<K> + ?Sized>(&'l self, key: &Q) -> Option<&'l V> {
        self.position(key).map(|p| &self.values[p])
    }

    pub fn get_mut<'l, Q: PartialEq<K> + ?Sized>(&'l mut self, key: &Q) -> Option<&'l mut V> {
        self.position(key).map(move |p| &mut self.values[p])
    }

    pub fn insert(&mut self, key: K, mut value: V) -> Option<V>
    where
        K: PartialEq,
    {
        if let Some(position) = self.position(&key) {
            core::mem::swap(&mut value, &mut self.values[position]);
            Some(value)
        } else {
            self.keys.push(key);
            self.values.push(value);
            None
        }
    }

    pub fn drain(&mut self) -> Drain<'_, K, V> {
        Drain {
            iter: self.keys.drain(..).zip(self.values.drain(..)),
        }
    }

    pub fn reserve(&mut self, additional: usize) {
        self.keys.reserve(additional);
        self.values.reserve(additional);
    }

    pub fn shrink_to_fit(&mut self) {
        self.keys.shrink_to_fit();
        self.values.shrink_to_fit();
    }

    pub fn get_key_value<Q: PartialEq<K> + ?Sized>(
        &self,
        key: &Q,
    ) -> Option<(&K, &V)> {
        self.position(key).map(|p| (&self.keys[p], &self.values[p]))
    }

    pub fn remove<Q: PartialEq<K> + ?Sized>(&mut self, key: &Q) -> Option<V> {
        if let Some(index) = self.position(key) {
            self.keys.swap_remove(index);
            Some(self.values.swap_remove(index))
        } else {
            None
        }
    }

    pub fn entry(&mut self, key: K) -> Entry<'_, K, V>
    where
        K: PartialEq,
    {
        match self
            .keys()
            .enumerate()
            .find(|(_, k)| &&key == k)
            .map(|(n, _)| n)
        {
            Some(index) => Entry::Occupied(OccupiedEntry { map: self, index }),
            None => Entry::Vacant(VacantEntry { map: self, key }),
        }
    }

    pub fn remove_entry<Q: PartialEq<K> + ?Sized>(&mut self, key: &Q) -> Option<(K, V)> {
        let index = self.position(key)?;
        Some((self.keys.swap_remove(index), self.values.swap_remove(index)))
    }

    pub fn retain<F: FnMut(&K, &mut V) -> bool>(&mut self, mut f: F) {
        for i in (0..self.len()).rev() {
            if !f(&self.keys[i], &mut self.values[i]) {
                self.keys.swap_remove(i);
                self.values.swap_remove(i);
            }
        }
    }

    pub fn iter(&self) -> Iter<'_, K, V> {
        Iter {
            iter: self.keys.iter().zip(self.values.iter()),
        }
    }

    pub fn iter_mut(&mut self) -> IterMut<'_, K, V> {
        IterMut {
            iter: self.keys.iter().zip(self.values.iter_mut()),
        }
    }

    pub fn sort(&mut self)
    where
        K: Ord,
    {
        let len = self.len();
        if len <= u8::MAX as usize + 1 {
            reorder_pair::<u8>(&mut self.keys, &mut self.values);
        } else if len <= u16::MAX as usize + 1 {
            reorder_pair::<u16>(&mut self.keys, &mut self.values);
        } else if len <= U32_MAX_LEN {
            reorder_pair::<u32>(&mut self.keys, &mut self.values);
        } else {
            reorder_pair::<usize>(&mut self.keys, &mut self.values);
        }
    }

    /// Much faster than `self == other`, but will return false if the order of the data isn't identical.
    /// # Safety
    /// Note that for the order of data with two `VecMap`s to be identical, they must either have been both sorted,
    /// or they must have undergone the insertion and removal of keys in the same order.
    pub unsafe fn identical(&self, other: &Self) -> bool
    where
        K: PartialEq,
        V: PartialEq,
    {
        self.keys == other.keys && self.values == other.values
    }

    pub fn keys(&self) -> Keys<'_, K, V> {
        Keys {
            iter: self.keys.iter(),
            _phantom: Default::default(),
        }
    }

    pub fn values(&self) -> Values<'_, K, V> {
        Values {
            iter: self.values.iter(),
            _phantom: Default::default(),
        }
    }

    /// Returns a slice containing all keys in the map.
    ///
    /// The order is arbitrary and may change when items are inserted or removed.
    #[cfg(feature = "expose_pair_of_slices")]
    pub fn keys_as_slice(&self) -> &[K] {
        &self.keys
    }

    /// Returns a slice containing all values in the map.
    ///
    /// The order is arbitrary and may change when items are inserted or removed.
    #[cfg(feature = "expose_pair_of_slices")]
    pub fn values_as_slice(&self) -> &[V] {
        &self.values
    }

    /// Returns a mutable slice containing all values in the map.
    ///
    /// The order is arbitrary and may change when items are inserted or removed.
    #[cfg(feature = "expose_pair_of_slices")]
    pub fn values_as_slice_mut(&mut self) -> &mut [V] {
        &mut self.values
    }
}

impl<K: PartialEq, V> Default for VecMap<K, V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K: core::fmt::Debug, V: core::fmt::Debug> core::fmt::Debug for VecMap<K, V> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_map().entries(self.iter()).finish()
    }
}

trait SortIndex: Copy {
    fn to_usize(self) -> usize;
    fn from_usize(index: usize) -> Self;
}

impl SortIndex for u8 {
    fn to_usize(self) -> usize {
        usize::from(self)
    }

    fn from_usize(index: usize) -> Self {
        index as u8
    }
}

impl SortIndex for u16 {
    fn to_usize(self) -> usize {
        usize::from(self)
    }

    fn from_usize(index: usize) -> Self {
        index as u16
    }
}

impl SortIndex for u32 {
    fn to_usize(self) -> usize {
        self as usize
    }

    fn from_usize(index: usize) -> Self {
        index as u32
    }
}

impl SortIndex for usize {
    fn to_usize(self) -> usize {
        self
    }

    fn from_usize(index: usize) -> Self {
        index
    }
}

fn reorder_pair<I: SortIndex>(keys: &mut [impl Ord], values: &mut [impl Sized]) {
    let len = keys.len();
    let mut order: Vec<I> = (0..len).map(I::from_usize).collect();
    order.sort_unstable_by_key(|i| &keys[i.to_usize()]);
    let keys_ptr = keys.as_mut_ptr();
    let values_ptr = values.as_mut_ptr();
    for start in 0..order.len() {
        if order[start].to_usize() == start {
            continue;
        }

        // SAFETY: `order` is a permutation, so each cycle reads initialized slots
        // and restores its temporarily uninitialized start before it ends.
        unsafe {
            let key = keys_ptr.add(start).read();
            let value = values_ptr.add(start).read();
            let mut current = start;
            loop {
                let next = order[current].to_usize();
                order[current] = I::from_usize(current);
                if next == start {
                    keys_ptr.add(current).write(key);
                    values_ptr.add(current).write(value);
                    break;
                }
                keys_ptr.add(current).write(keys_ptr.add(next).read());
                values_ptr.add(current).write(values_ptr.add(next).read());
                current = next;
            }
        }
    }
}

impl<K: PartialEq, V: PartialEq> PartialEq for VecMap<K, V> {
    fn eq(&self, other: &Self) -> bool {
        if self.len() != other.len() {
            return false;
        }
        for (key, value) in self.iter() {
            match other.get(key) {
                Some(v) if value == v => {}
                _ => return false,
            }
        }
        true
    }
}

impl<'a, K: PartialEq + Copy + 'a, V: Copy + 'a> Extend<(&'a K, &'a V)> for VecMap<K, V> {
    fn extend<T: IntoIterator<Item = (&'a K, &'a V)>>(&mut self, iter: T) {
        for (key, value) in iter.into_iter() {
            self.insert(*key, *value);
        }
    }
}

impl<K: PartialEq, V> Extend<(K, V)> for VecMap<K, V> {
    fn extend<T: IntoIterator<Item = (K, V)>>(&mut self, iter: T) {
        for (key, value) in iter.into_iter() {
            self.insert(key, value);
        }
    }
}

impl<K: PartialEq, V> FromIterator<(K, V)> for VecMap<K, V> {
    fn from_iter<T: IntoIterator<Item = (K, V)>>(iter: T) -> Self {
        let iterator = iter.into_iter();
        let lower = iterator.size_hint().0;
        let mut this = Self::with_capacity(lower);
        this.extend(iterator);
        this
    }
}

impl<'a, Q: PartialEq<K> + ?Sized, K, V> Index<&'a Q> for VecMap<K, V> {
    type Output = V;
    fn index(&self, key: &'a Q) -> &Self::Output {
        self.get(key).unwrap()
    }
}

impl<'a, Q: PartialEq<K> + ?Sized, K, V> IndexMut<&'a Q> for VecMap<K, V> {
    fn index_mut(&mut self, key: &'a Q) -> &mut Self::Output {
        self.get_mut(key).unwrap()
    }
}

impl<'a, K, V> IntoIterator for &'a VecMap<K, V> {
    type Item = (&'a K, &'a V);
    type IntoIter = Iter<'a, K, V>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<'a, K, V> IntoIterator for &'a mut VecMap<K, V> {
    type Item = (&'a K, &'a mut V);
    type IntoIter = IterMut<'a, K, V>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter_mut()
    }
}

impl<K, V> IntoIterator for VecMap<K, V> {
    type Item = (K, V);
    type IntoIter = IntoIter<K, V>;
    fn into_iter(self) -> Self::IntoIter {
        IntoIter {
            iter: self.keys.into_iter().zip(self.values),
        }
    }
}

#[derive(Clone)]
pub struct IntoIter<K, V> {
    iter: core::iter::Zip<vec::IntoIter<K>, vec::IntoIter<V>>,
}

impl<K, V> Iterator for IntoIter<K, V> {
    type Item = (K, V);

    fn next(&mut self) -> Option<(K, V)> {
        self.iter.next()
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.iter.size_hint()
    }
}

impl<K, V> DoubleEndedIterator for IntoIter<K, V> {
    fn next_back(&mut self) -> Option<(K, V)> {
        self.iter.next_back()
    }
}

impl<K, V> ExactSizeIterator for IntoIter<K, V> {
    fn len(&self) -> usize {
        self.iter.len()
    }
}

/// A view into a single occupied location in a `VecMap`.
///
/// See [`VecMap::entry`](struct.VecMap.html#method.entry) for details.
pub struct OccupiedEntry<'a, K: 'a, V: 'a> {
    map: &'a mut VecMap<K, V>,
    index: usize,
}

/// A view into a single vacant location in a `VecMap`.
///
/// See [`VecMap::entry`](struct.VecMap.html#method.entry) for details.
pub struct VacantEntry<'a, K: 'a, V: 'a> {
    map: &'a mut VecMap<K, V>,
    key: K,
}

/// A view into a single entry in a `VecMap`.
///
/// See [`VecMap::entry`](struct.VecMap.html#method.entry) for details.
pub enum Entry<'a, K: 'a, V: 'a> {
    /// An occupied entry.
    Occupied(OccupiedEntry<'a, K, V>),

    /// A vacant entry.
    Vacant(VacantEntry<'a, K, V>),
}
use Entry::*;
impl<'a, K, V> Entry<'a, K, V> {
    /// Ensures that the entry is occupied by inserting the given value if it is vacant.
    ///
    /// Returns a mutable reference to the entry's value.
    pub fn or_insert(self, default: V) -> &'a mut V {
        match self {
            Occupied(entry) => entry.into_mut(),
            Vacant(entry) => entry.insert(default),
        }
    }

    /// Ensures that the entry is occupied by inserting the the result of the given function if it
    /// is vacant.
    ///
    /// Returns a mutable reference to the entry's value.
    pub fn or_insert_with<F: FnOnce() -> V>(self, default: F) -> &'a mut V {
        match self {
            Occupied(entry) => entry.into_mut(),
            Vacant(entry) => entry.insert(default()),
        }
    }

    /// Ensures that the entry is occupied by inserting the default value if it is vacant.
    ///
    /// Returns a mutable reference to the entry's value.
    pub fn or_default(self) -> &'a mut V
    where
        V: Default,
    {
        self.or_insert_with(Default::default)
    }
}

impl<'a, K, V> OccupiedEntry<'a, K, V> {
    /// Returns a reference to the entry's value.
    pub fn get(&self) -> &V {
        &self.map.values[self.index]
    }

    /// Returns a mutable reference to the entry's value.
    pub fn get_mut(&mut self) -> &mut V {
        &mut self.map.values[self.index]
    }

    /// Returns a mutable reference to the entry's value with the same lifetime as the map.
    pub fn into_mut(self) -> &'a mut V {
        &mut self.map.values[self.index]
    }

    /// Replaces the entry's value with the given one and returns the previous value.
    pub fn insert(&mut self, value: V) -> V {
        core::mem::replace(self.get_mut(), value)
    }

    /// Removes the entry from the map and returns its value.
    pub fn remove(self) -> V {
        self.map.keys.swap_remove(self.index);
        self.map.values.swap_remove(self.index)
    }
}

impl<'a, K, V> VacantEntry<'a, K, V> {
    /// Inserts the entry into the map with the given value.
    ///
    /// Returns a mutable reference to the entry's value with the same lifetime as the map.
    pub fn insert(self, value: V) -> &'a mut V {
        self.map.keys.push(self.key);
        self.map.values.push(value);
        self.map.values.last_mut().unwrap()
    }
}

/// A draining iterator over a `VecMap`.
///
/// See [`VecMap::drain`](struct.VecMap.html#method.drain) for details.
pub struct Drain<'a, K: 'a, V: 'a> {
    iter: core::iter::Zip<vec::Drain<'a, K>, vec::Drain<'a, V>>,
}

/// An iterator yielding references to a `VecMap`'s keys and their corresponding values.
///
/// See [`VecMap::iter`](struct.VecMap.html#method.iter) for details.
#[derive(Clone)]
pub struct Iter<'a, K: 'a, V: 'a> {
    iter: core::iter::Zip<core::slice::Iter<'a, K>, core::slice::Iter<'a, V>>,
}

/// An iterator yielding references to a `VecMap`'s keys and mutable references to their
/// corresponding values.
///
/// See [`VecMap::iter_mut`](struct.VecMap.html#method.iter_mut) for details.
pub struct IterMut<'a, K: 'a, V: 'a> {
    iter: core::iter::Zip<core::slice::Iter<'a, K>, core::slice::IterMut<'a, V>>,
}

/// An iterator yielding references to a `VecMap`'s keys in arbitrary order.
///
/// See [`VecMap::keys`](struct.VecMap.html#method.keys) for details.
pub struct Keys<'a, K: 'a, V> {
    iter: core::slice::Iter<'a, K>,
    _phantom: core::marker::PhantomData<V>,
}

impl<'a, K, V> Clone for Keys<'a, K, V> {
    fn clone(&self) -> Self {
        Keys {
            iter: self.iter.clone(),
            _phantom: Default::default(),
        }
    }
}

/// An iterator yielding references to a `VecMap`'s values in arbitrary order.
///
/// See [`VecMap::values`](struct.VecMap.html#method.values) for details.
pub struct Values<'a, K, V: 'a> {
    iter: core::slice::Iter<'a, V>,
    _phantom: core::marker::PhantomData<K>,
}

impl<'a, K, V> Clone for Values<'a, K, V> {
    fn clone(&self) -> Self {
        Values {
            iter: self.iter.clone(),
            _phantom: Default::default(),
        }
    }
}

macro_rules! impl_iter {
    ($typ:ty, $item:ty) => {
        impl<'a, K, V> Iterator for $typ {
            type Item = $item;

            fn next(&mut self) -> Option<Self::Item> {
                self.iter.next()
            }

            fn size_hint(&self) -> (usize, Option<usize>) {
                self.iter.size_hint()
            }
        }

        impl<'a, K, V> DoubleEndedIterator for $typ {
            fn next_back(&mut self) -> Option<Self::Item> {
                self.iter.next_back()
            }
        }

        impl<'a, K, V> ExactSizeIterator for $typ {
            fn len(&self) -> usize {
                self.iter.len()
            }
        }
    };
}
impl_iter! {Drain<'a,K,V>,  (K,V)}
impl_iter! {Iter<'a,K,V>,  (&'a K, &'a V)}
impl_iter! {IterMut<'a,K,V>,  (&'a K, &'a mut V)}
impl_iter! {Keys<'a,K,V>,  &'a K}
impl_iter! {Values<'a,K,V>,  &'a V}

#[test]
fn sort_keeps_values_with_keys() {
    let mut map = VecMap::new();
    map.insert(
        alloc::string::String::from("c"),
        alloc::string::String::from("three"),
    );
    map.insert(
        alloc::string::String::from("a"),
        alloc::string::String::from("one"),
    );
    map.insert(
        alloc::string::String::from("b"),
        alloc::string::String::from("two"),
    );

    map.sort();

    assert_eq!(
        map.iter()
            .map(|(key, value)| (key.as_str(), value.as_str()))
            .collect::<Vec<_>>(),
        alloc::vec![("a", "one"), ("b", "two"), ("c", "three")]
    );

    let mut empty: VecMap<i32, i32> = VecMap::new();
    empty.sort();
    assert!(empty.is_empty());
}

#[test]
fn sort_handles_compact_index_boundary() {
    for len in [256, 257, 65_536, 65_537] {
        let mut map = VecMap {
            keys: (0..len).rev().collect(),
            values: (0..len).rev().collect(),
        };

        map.sort();

        let expected: Vec<_> = (0..len).collect();
        assert_eq!(map.keys, expected);
        assert_eq!(map.values, expected);
    }
}

#[test]
fn unsized_key_queries() {
    let mut map = VecMap::<alloc::string::String, u8>::new();
    map.insert(alloc::string::String::from("foo"), 1);
    map.insert(alloc::string::String::from("bar"), 2);

    assert_eq!(&map["bar"], &2);
}
