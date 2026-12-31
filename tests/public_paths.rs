//! Compile-time check that the facade keeps its public paths after the split into sub-crates.
#![allow(unused_imports)]

mod density {
    use oxipix::density::{Density, DensityError, DensityUnit, Ratio};
    use oxipix::density::{encode_with_density, read_density, set_density};
}

#[cfg(feature = "imgproc")]
#[rustfmt::skip]
mod imgproc {
    use oxipix::imgproc::{arith, bilateral, blur, canny, clahe, components, contours, distance, equalize};
    use oxipix::imgproc::{features, filter2d, gradient, hash, hough, median, morph, pyramid, quality};
    #[cfg(feature = "fft")]
    use oxipix::imgproc::{phase::phase_correlate, template::match_template};
    use oxipix::imgproc::{resize, sharpen, template, threshold, undistort, warp};
    use oxipix::imgproc::orb::{KeyPoint, OrbParams, orb_detect_and_compute};
    use oxipix::imgproc::color::clahe::clahe as by_group_color;
    use oxipix::imgproc::detect::features::fast9;
    use oxipix::imgproc::filter::blur::gaussian_blur;
    use oxipix::imgproc::geometry::resize::{ResizeCompat, resize as by_group_resize};
    use oxipix::imgproc::geometry::warp::warp_perspective;
}

#[cfg(feature = "mosaic")]
#[rustfmt::skip]
mod mosaic {
    use oxipix::mosaic::{MosaicError, OverlapAxis, auto_dewarp_dominant_quad, detect_strip_overlap_zmad};
    #[cfg(feature = "fft")]
    use oxipix::mosaic::estimate_orthogonal_drift_ecc;
    use oxipix::mosaic::{map_rgb_channels, map_rgba_channels, rgb_to_luma_u8};
    use oxipix::mosaic::{rgba_to_luma_vec, stitch_frames_feathered, stitch_pair_horizontal};
    use oxipix::mosaic::{stitch_pair_vertical, stitch_panorama, unwarp_quad_rgba};
    use oxipix::mosaic::map_rgb_planes;
    use oxipix::mosaic::{error, luma, panorama, perspective, registration, stitch};
}

#[cfg(feature = "vectorize")]
#[rustfmt::skip]
mod vectorize {
    use oxipix::vectorize::{SvgVectorPath, VectorizeConfig, VectorizedGraphic, contour, otsu_threshold};
    use oxipix::vectorize::{approx_closed_polygon, perpendicular_distance, simplify_rdp, trace_moore_neighbor_contours};
    use oxipix::vectorize::vectorize_rgba_to_svg;
}

#[cfg(feature = "gpu")]
mod gpu {
    use oxipix::gpu::cpu::{convolve3x3, warp_perspective};
    use oxipix::gpu::{Convolve3x3, GpuChain, GpuOp, WarpPerspective};
    use oxipix::gpu::{GpuContext, GpuError, GpuImageExt, shaders};
}

/// The imports above are the test; this keeps the binary from reporting zero tests.
#[test]
fn facade_paths_resolve() {}
