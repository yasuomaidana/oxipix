//! `std::nth_element` of GNU libstdc++, the standard library of OpenCV on Linux: introselect with a
//! median-of-three pivot, a heap selection when it recurses too deep, and an insertion sort of the last three.

use super::{KeyPoint, before};

/// Swaps the median of `v[a]`, `v[b]`, `v[c]` into `v[0]`.
fn median_to_front(v: &mut [KeyPoint], a: usize, b: usize, c: usize) {
    let less = |x: usize, y: usize| before(&v[x], &v[y]);
    let median = if less(a, b) {
        if less(b, c) {
            b
        } else if less(a, c) {
            c
        } else {
            a
        }
    } else if less(a, c) {
        a
    } else if less(b, c) {
        c
    } else {
        b
    };
    v.swap(0, median);
}

/// Partitions `v[1..]` around the pivot `v[0]`; returns where the second part begins.
fn split(v: &mut [KeyPoint]) -> usize {
    let (mut first, mut last) = (1, v.len());
    loop {
        while before(&v[first], &v[0]) {
            first += 1;
        }
        last -= 1;
        while before(&v[0], &v[last]) {
            last -= 1;
        }
        if first >= last {
            return first;
        }
        v.swap(first, last);
        first += 1;
    }
}

/// Moves the hole at `hole` down the heap `v[..len]` to a leaf, then moves `value` up from there.
fn sift(v: &mut [KeyPoint], mut hole: usize, len: usize, value: KeyPoint) {
    let top = hole;
    let mut child = hole;
    while child < (len - 1) / 2 {
        child = 2 * (child + 1);
        if before(&v[child], &v[child - 1]) {
            child -= 1;
        }
        v[hole] = v[child];
        hole = child;
    }
    if len.is_multiple_of(2) && child == (len - 2) / 2 {
        child = 2 * (child + 1);
        v[hole] = v[child - 1];
        hole = child - 1;
    }
    while hole > top && before(&v[(hole - 1) / 2], &value) {
        v[hole] = v[(hole - 1) / 2];
        hole = (hole - 1) / 2;
    }
    v[hole] = value;
}

/// Leaves the `middle` strongest elements of `v` in a heap with the weakest of them on top.
fn heap_select(v: &mut [KeyPoint], middle: usize) {
    if middle >= 2 {
        for parent in (0..=(middle - 2) / 2).rev() {
            sift(v, parent, middle, v[parent]);
        }
    }
    for i in middle..v.len() {
        if before(&v[i], &v[0]) {
            let value = v[i];
            v[i] = v[0];
            sift(v, 0, middle, value);
        }
    }
}

fn insertion_sort(v: &mut [KeyPoint]) {
    for i in 1..v.len() {
        let value = v[i];
        let mut at = i;
        while at > 0 && before(&value, &v[at - 1]) {
            v[at] = v[at - 1];
            at -= 1;
        }
        v[at] = value;
    }
}

pub(super) fn nth_element(v: &mut [KeyPoint], nth: usize) {
    if nth == v.len() {
        return;
    }
    let (mut first, mut last) = (0, v.len());
    let mut depth = 2 * v.len().max(1).ilog2();
    while last - first > 3 {
        let range = &mut v[first..last];
        if depth == 0 {
            heap_select(range, nth - first + 1);
            range.swap(0, nth - first);
            return;
        }
        depth -= 1;
        median_to_front(range, 1, range.len() / 2, range.len() - 1);
        let cut = first + split(range);
        if cut <= nth {
            first = cut;
        } else {
            last = cut;
        }
    }
    insertion_sort(&mut v[first..last]);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::detect::orb::retain::tests::list;

    #[test]
    fn a_heap_selection_keeps_the_strongest() {
        for middle in [1, 2, 5] {
            let mut v = list(&[5, 9, 1, 7, 3, 8, 2]);
            heap_select(&mut v, middle);
            let mut top: Vec<f32> = v[..middle].iter().map(|k| k.response).collect();
            top.sort_by(|a, b| b.total_cmp(a));
            assert_eq!(top, [9.0, 8.0, 7.0, 5.0, 3.0][..middle]);
        }
    }
}
