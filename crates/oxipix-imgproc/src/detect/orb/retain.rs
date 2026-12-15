//! Which keypoints survive, and in which order.
//!
//! `cv::KeyPointsFilter::retainBest` leaves them in the order the C++ standard library's `nth_element` and
//! `partition` happen to produce, and every later step keeps that order. The two libraries OpenCV is built
//! with differ, so both `nth_element`s are reproduced here.

mod libcxx;
mod libstdcxx;

use super::KeyPoint;

/// The `nth_element` of the standard library of OpenCV on this platform.
const NTH: fn(&mut [KeyPoint], usize) = if cfg!(target_vendor = "apple") {
    libcxx::nth_element
} else {
    libstdcxx::nth_element
};

/// Whether `a` goes before `b`: stronger first.
#[inline]
fn before(a: &KeyPoint, b: &KeyPoint) -> bool {
    a.response > b.response
}

/// Keeps the `keep` strongest keypoints, and every other one as strong as the weakest of them.
pub(super) fn best(keypoints: &mut Vec<KeyPoint>, keep: usize) {
    best_with(keypoints, keep, NTH);
}

fn best_with(keypoints: &mut Vec<KeyPoint>, keep: usize, nth_element: fn(&mut [KeyPoint], usize)) {
    if keypoints.len() <= keep {
        return;
    }
    if keep == 0 {
        keypoints.clear();
        return;
    }
    nth_element(keypoints, keep - 1);
    let weakest = keypoints[keep - 1].response;
    let tail = partition(&mut keypoints[keep..], |k| k.response >= weakest);
    keypoints.truncate(keep + tail);
}

/// `std::partition`, the same in both libraries: swaps from both ends; returns how many match.
fn partition(items: &mut [KeyPoint], matches: impl Fn(&KeyPoint) -> bool) -> usize {
    let (mut first, mut last) = (0, items.len());
    loop {
        while first < last && matches(&items[first]) {
            first += 1;
        }
        while first < last && !matches(&items[last - 1]) {
            last -= 1;
        }
        if first == last {
            return first;
        }
        items.swap(first, last - 1);
        first += 1;
        last -= 1;
    }
}

/// `runByImageBorder` on a level: nothing when the border leaves no room.
pub(super) fn inside_level(keypoints: &mut Vec<KeyPoint>, (w, h): (u32, u32), border: u32) {
    if border == 0 {
        return;
    }
    if w <= 2 * border || h <= 2 * border {
        keypoints.clear();
        return;
    }
    inside_picture(keypoints, (w, h), border);
}

/// Keeps the keypoints whose rounded position is at least `border` pixels inside the picture.
pub(super) fn inside_picture(keypoints: &mut Vec<KeyPoint>, (w, h): (u32, u32), border: u32) {
    if border == 0 {
        return;
    }
    let inside = |v: f32, side: u32| {
        let v = i64::from(v.round_ties_even() as i32);
        v >= i64::from(border) && v < i64::from(side) - i64::from(border)
    };
    keypoints.retain(|k| inside(k.x, w) && inside(k.y, h));
}

#[cfg(test)]
pub(super) mod tests;
