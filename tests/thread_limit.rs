//! A caller that limits the threads with a rayon pool, its own or the global one, gets that limit: no function may start
//! threads besides the pool. An integration test, because unit tests bypass the Apple worker pool.

#![cfg(all(
    feature = "parallel",
    feature = "mosaic",
    any(target_os = "linux", target_os = "macos")
))]

use image::{GrayImage, Luma, Rgba, RgbaImage};
use oxipix::imgproc::blur::box_blur;
use oxipix::imgproc::components::{Connectivity, connected_components_with_stats};
use oxipix::imgproc::hough::{LineParams, hough_lines, hough_lines_with, hough_sharpness};
use oxipix::imgproc::sharpen::unsharp_mask;
use oxipix::mosaic::{map_rgb_channels, map_rgb_planes, map_rgba_channels, rgba_to_luma_vec};
use rstest::rstest;
use std::process::Command;

/// Set for the child process when it calls from outside a pool.
const OUTSIDE: &str = "OXIPIX_TEST_OUTSIDE";

/// Threads of this process.
#[cfg(target_os = "linux")]
fn threads() -> usize {
    std::fs::read_dir("/proc/self/task").expect("tasks").count()
}

/// Threads of this process: `ps -M` prints a header and a line for each.
#[cfg(target_os = "macos")]
fn threads() -> usize {
    let id = std::process::id().to_string();
    let listed = Command::new("ps").args(["-M", "-p", &id]).output();
    let listed = listed.expect("ps runs");
    assert!(listed.status.success(), "{listed:?}");
    listed.stdout.iter().filter(|&&b| b == b'\n').count() - 1
}

/// Calls every function on a picture that is large enough to be split.
fn no_function_starts_a_thread() {
    // Starts the global pool when the caller is outside one.
    let limit = rayon::current_num_threads();
    let before = threads();
    assert!(before > limit, "{before} threads, pool of {limit}");
    let mut page = RgbaImage::from_pixel(1024, 1024, Rgba([10, 20, 30, 40]));
    let check = |name: &str| assert_eq!(threads(), before, "{name}, pool of {limit}");
    let _ = rgba_to_luma_vec(&page);
    check("rgba_to_luma_vec");
    map_rgb_channels(&mut page, |_, plane, _, _| plane.to_vec());
    check("map_rgb_channels");
    map_rgba_channels(&mut page, |_, plane, _, _| plane.to_vec());
    check("map_rgba_channels");
    map_rgb_planes(&mut page, |_, plane| plane);
    check("map_rgb_planes");
    let _ = box_blur(&page, 15);
    check("box_blur");
    let stripes = GrayImage::from_fn(1024, 1024, |x, y| {
        Luma([if (x + y) % 9 < 3 { 255 } else { 0 }])
    });
    let _ = connected_components_with_stats(&stripes, Connectivity::Eight);
    check("connected_components_with_stats");
    let _ = hough_lines(&stripes, 100);
    check("hough_lines");
    let fine = LineParams {
        rho: 1.0,
        theta: 0.01,
        min_theta: 0.0,
        max_theta: 3.0,
        threshold: 100,
    };
    let _ = hough_lines_with(&stripes, &fine);
    check("hough_lines_with");
    let _ = hough_sharpness(&stripes, &fine);
    check("hough_sharpness");
    // A window of the kernel for small windows, and one of the kernel for all others.
    for sigma in [1.0, 3.0] {
        let _ = unsharp_mask(&stripes, sigma, 1.2, 2);
        check("unsharp_mask");
    }
}

/// The global pool can be set up once per process, and other tests would add threads, so each case is a process.
#[test]
#[ignore = "run by a_limit_holds_for_every_function"]
fn child() {
    if std::env::var_os(OUTSIDE).is_some() {
        no_function_starts_a_thread();
    } else {
        let pool = rayon::ThreadPoolBuilder::new().build().expect("a pool");
        pool.install(no_function_starts_a_thread);
    }
}

#[rstest]
fn a_limit_holds_for_every_function(
    #[values("1", "2")] limit: &str,
    #[values(false, true)] outside: bool,
) {
    let mut command = Command::new(std::env::current_exe().expect("this binary"));
    command
        .args(["--exact", "child", "--ignored"])
        .env("RAYON_NUM_THREADS", limit);
    if outside {
        command.env(OUTSIDE, "1");
    }
    let output = command.output().expect("the child runs");
    let text = String::from_utf8_lossy(&output.stdout);
    assert!(output.status.success(), "{text}");
    assert!(text.contains("1 passed"), "{text}");
}
