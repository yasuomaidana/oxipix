//! `std::nth_element` of LLVM's libc++, the standard library of OpenCV on Apple platforms.

use super::{KeyPoint, before};

/// Orders `v[x]`, `v[y]`, `v[z]`; whether it swapped anything.
fn sort3(v: &mut [KeyPoint], x: usize, y: usize, z: usize) -> bool {
    if !before(&v[y], &v[x]) {
        if !before(&v[z], &v[y]) {
            return false;
        }
        v.swap(y, z);
        if before(&v[y], &v[x]) {
            v.swap(x, y);
        }
    } else if before(&v[z], &v[y]) {
        v.swap(x, z);
    } else {
        v.swap(x, y);
        if before(&v[z], &v[y]) {
            v.swap(y, z);
        }
    }
    true
}

/// Selection sort of up to seven elements.
fn sort_few(v: &mut [KeyPoint]) {
    for at in 0..v.len() - 1 {
        let mut least = at;
        for i in at + 1..v.len() {
            if before(&v[i], &v[least]) {
                least = i;
            }
        }
        if least != at {
            v.swap(at, least);
        }
    }
}

/// Sorts the ranges short enough to sort outright.
fn small(v: &mut [KeyPoint]) {
    match v.len() {
        0 | 1 => {}
        2 => {
            if before(&v[1], &v[0]) {
                v.swap(0, 1);
            }
        }
        3 => {
            sort3(v, 0, 1, 2);
        }
        _ => sort_few(v),
    }
}

/// Splits `first..last`, whose first element is as strong as any, into the elements equal to it and the rest.
/// Returns where the rest begins, or `None` when every element is equal.
fn split_equal(v: &mut [KeyPoint], first: usize, last: usize) -> Option<usize> {
    let mut i = first + 1;
    let mut j = last - 1;
    if !before(&v[first], &v[j]) {
        while i != j && !before(&v[first], &v[i]) {
            i += 1;
        }
        if i == j {
            return None;
        }
        v.swap(i, j);
        i += 1;
    }
    if i == j {
        return None;
    }
    loop {
        while !before(&v[first], &v[i]) {
            i += 1;
        }
        j -= 1;
        while before(&v[first], &v[j]) {
            j -= 1;
        }
        if i >= j {
            return Some(i);
        }
        v.swap(i, j);
        i += 1;
    }
}

/// The last element of `first..last` that goes before the one at `pivot`, if any.
fn last_before(v: &[KeyPoint], first: usize, last: usize, pivot: usize) -> Option<usize> {
    (first + 1..last).rev().find(|&j| before(&v[j], &v[pivot]))
}

/// The partition of `i..j` around the pivot at `pivot`; returns where the second part begins and where the
/// pivot ended up.
fn split(
    v: &mut [KeyPoint],
    mut i: usize,
    mut j: usize,
    mut pivot: usize,
    swaps: &mut u32,
) -> (usize, usize) {
    i += 1;
    if i >= j {
        return (i, pivot);
    }
    loop {
        while before(&v[i], &v[pivot]) {
            i += 1;
        }
        j -= 1;
        while !before(&v[j], &v[pivot]) {
            j -= 1;
        }
        if i >= j {
            return (i, pivot);
        }
        v.swap(i, j);
        *swaps += 1;
        if pivot == i {
            pivot = j;
        }
        i += 1;
    }
}

/// Whether no element of `v` is stronger than the one before it.
fn sorted(v: &[KeyPoint]) -> bool {
    v.windows(2).all(|w| !before(&w[1], &w[0]))
}

/// One partition of `first..last`, more than seven elements long: the range that still holds `nth`, or `None`
/// when it is in place.
fn narrow(v: &mut [KeyPoint], nth: usize, first: usize, last: usize) -> Option<(usize, usize)> {
    let middle = first + (last - first) / 2;
    let end = last - 1;
    let mut swaps = u32::from(sort3(v, first, middle, end));
    let mut j = end;
    if !before(&v[first], &v[middle]) {
        // The first element ties the pivot: look for a stronger one from the back.
        let Some(found) = last_before(v, first, j, middle) else {
            let rest = split_equal(v, first, last).filter(|&rest| nth >= rest);
            return rest.map(|rest| (rest, last));
        };
        j = found;
        v.swap(first, j);
        swaps += 1;
    }
    let (i, pivot) = split(v, first, j, middle, &mut swaps);
    if i != pivot && before(&v[pivot], &v[i]) {
        v.swap(i, pivot);
        swaps += 1;
    }
    let side = if nth < i { first..i } else { i..last };
    if nth == i || (swaps == 0 && sorted(&v[side])) {
        return None;
    }
    Some(if nth < i { (first, i) } else { (i + 1, last) })
}

pub(super) fn nth_element(v: &mut [KeyPoint], nth: usize) {
    let (mut first, mut last) = (0, v.len());
    while nth != last {
        if last - first <= 7 {
            small(&mut v[first..last]);
            return;
        }
        let Some(range) = narrow(v, nth, first, last) else {
            return;
        };
        (first, last) = range;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::detect::orb::retain::tests::list;

    #[test]
    fn equal_elements_are_split_from_the_rest() {
        let split = |responses: &[u32]| {
            let mut v = list(responses);
            split_equal(&mut v, 0, responses.len())
        };
        assert_eq!(split(&[9, 9, 9]), None);
        // The only weaker element is swapped to the end, which leaves nothing to scan.
        assert_eq!(split(&[9, 8, 9]), None);
        assert_eq!(split(&[9, 8, 9, 8, 9, 8]), Some(3));
    }
}
