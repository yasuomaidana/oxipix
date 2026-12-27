//! The arithmetic in which the builds of OpenCV differ.

/// Whether OpenCV's own loops fuse a multiplication and the following addition on this target: its arm64
/// builds do, its x86_64 builds (compiled for SSE3) do not.
pub(in crate::detect) const FUSED: bool = cfg!(target_arch = "aarch64");

/// `a * b + c`, rounded once where OpenCV rounds once.
#[inline]
pub(in crate::detect) fn mul_add(a: f32, b: f32, c: f32) -> f32 {
    if FUSED { a.mul_add(b, c) } else { a * b + c }
}

/// Whether OpenCV's filters fuse on this machine. They pick their code at run time: fused on arm64, and on an
/// x86_64 processor with AVX2 and FMA.
pub(super) fn filters_fuse() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        FUSED
    }
}

/// `cv::fastAtan2`: the angle of `(x, y)` in degrees, `0..=360`, from a polynomial.
pub(super) fn fast_atan2(y: f32, x: f32) -> f32 {
    const P1: f32 = f32::from_bits(0x4265_226f);
    const P3: f32 = f32::from_bits(0xc195_56ee);
    const P5: f32 = f32::from_bits(0x410e_9fbf);
    const P7: f32 = f32::from_bits(0xc022_8ad9);
    let (ax, ay) = (x.abs(), y.abs());
    let steep = ay > ax;
    let (low, high) = if steep { (ax, ay) } else { (ay, ax) };
    let c = low / (high + f64::EPSILON as f32);
    let square = c * c;
    let polynomial = mul_add(mul_add(mul_add(P7, square, P5), square, P3), square, P1);
    let mut angle = if steep {
        mul_add(-polynomial, c, 90.0)
    } else {
        polynomial * c
    };
    if x < 0.0 {
        angle = 180.0 - angle;
    }
    if y < 0.0 {
        angle = 360.0 - angle;
    }
    angle
}

#[cfg(test)]
mod tests {
    use super::*;
    use rstest::rstest;

    #[rstest]
    #[case(0.0, 1.0, 0.0)]
    #[case(1.0, 1.0, 45.0)]
    #[case(1.0, 0.0, 90.0)]
    #[case(0.5, -1.0, 153.435)]
    #[case(-1.0, -0.25, 255.964)]
    #[case(-1.0, 1.0, 315.0)]
    #[case(0.0, 0.0, 0.0)]
    fn angles_are_close_to_the_arc_tangent(#[case] y: f32, #[case] x: f32, #[case] want: f32) {
        assert!(
            (fast_atan2(y, x) - want).abs() < 0.02,
            "{}",
            fast_atan2(y, x)
        );
    }

    #[test]
    fn a_product_and_a_sum() {
        assert_eq!(mul_add(3.0, 4.0, 5.0), 17.0);
        assert_eq!(filters_fuse(), filters_fuse());
    }
}
