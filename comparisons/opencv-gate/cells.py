"""Which cells the gate measures."""
from fnmatch import fnmatchcase

S, T, V, TUT, HD, UHD, SQ = "256x256", "451x300", "640x480", "868x600", "1920x1080", "3840x2160", "384x303"
# A4 at 150 and 300 dpi, and a 12 MP photo.
A4, A4_300, PHOTO = "1240x1754", "2480x3508", "4000x3000"
STD = [S, T, V, HD, UHD]
SMALL = [T, HD]
WIDE = [SQ, T, V, HD, UHD]
PAGES = [A4, A4_300, PHOTO]
# An odd width for what works pixel by pixel, because all other widths are multiples of 8. Compared but not timed.
ODD = "1241x1754"


def _morph():
    cells = [("erode", r) for r in (1, 5, 7, 10, 15, 25)]
    cells += [(o, r) for o in ("dilate", "open", "tophat") for r in (5, 15)]
    cells += [(o, 2) for o in ("erode", "close", "blackhat", "gradient")]
    return [f"morph_{o}_{r}" for o, r in cells]


def _resize():
    scales = [("kleidi", "1_2"), ("kleidi", "2_1"), ("kleidi", "3_4"), ("kleidi", "3_2"),
              ("exact", "1_2"), ("exact", "5_6"), ("exact", "2_1")]
    return [f"resize_{m}_{s}_c{c}" for m, s in scales for c in (1, 3)]


def _area():
    return [f"area_{s}_c{c}" for s in ("1_2", "1_4", "3_4", "9_20") for c in (1, 4)]


# (sizes, kernels)
TABLE = [
    (STD, ["add_weighted_general", "add_weighted_37", "add_weighted_half"]),
    (STD + ["600x400"], ["convert_scale"]),
    (STD + ["560x420"], ["contours_external", "contours_tree", "approx_poly"]),
    ([T, HD], ["contours_dense", "approx_poly_dense"]),
    (STD + [TUT], ["gaussian14_gray", "gaussian10_rgb", "gaussian11r2_rgb", "canny", "hough_lines", "canny_hough",
                   "equalize_hist", "ssim"]),
    # 2.5 gives 11 taps. `_into`: the output is a picture both sides keep from call to call.
    (STD + [TUT], ["gaussian25_rgb", "gaussian14_gray_into", "gaussian10_rgb_into", "gaussian11r2_rgb_into",
                   "gaussian25_rgb_into"]),
    ([T, HD, UHD], ["warp_affine", "warp_perspective", "warp_blur", "warp_blur_into"]),
    ([T, V, HD, UHD], ["remap", "median3_rgb", "median5_rgb", "pyrdown_c1", "pyrdown_c3"] + _resize() + _area()),
    (WIDE, ["hough_circles", "otsu"] + _morph()),
    (STD, ["match_t40", "match_t128", "filter2d_box_rgb", "filter2d_box_gray", "filter2d_sharpen_rgb",
           "bilateral_rgb", "bilateral_gray"]),
    (STD + ["320x240"], ["in_range_hsv"]),
    (STD, ["adaptive_threshold"]),
    ([S, SQ, T, V, HD, UHD], ["distance_coins", "distance_blobs"]),
    (SMALL, ["sobel_x", "pyrup_c3", "clahe", "unsharp", "laplaciansharpen", "fast", "undistort"]),
    # Single planes and RGBA pictures with the parameters of a document pipeline.
    (PAGES, ["page_gray", "page_otsu", "page_otsu_level", "page_otsu_vectorize", "page_planes"]),
    (PAGES, ["page_box15", "page_clahe", "page_median3", "page_open1", "page_close1", "page_unsharp",
             "page_laplacian"]),
    (PAGES, ["page_components4", "page_components8", "page_contours", "page_measures", "page_hough"]),
    (PAGES, ["page_skew", "page_undistort", "page_unwarp", "page_crop", "page_dewarp", "page_resize_1_2"]),
    # A photo is not enlarged.
    ([A4, A4_300], ["page_resize_2_1", "page_resize_3_2"]),
    (PAGES, ["page_phash", "page_dhash", "page_overlap", "page_overlap_proof", "page_drift", "page_stitch_down",
             "page_stitch_across",
             "page_stitch_frames", "page_panorama", "page_panorama_scene", "page_panorama_apart",
             "page_vectorize"]),
    ([ODD], ["page_gray", "page_otsu", "page_otsu_level", "page_planes", "page_box15", "page_clahe", "page_median3",
             "page_open1", "page_close1", "page_unsharp", "page_laplacian", "page_components4", "page_components8",
             "page_contours", "page_skew", "page_undistort", "page_unwarp", "page_crop", "page_dewarp",
             "page_resize_1_2", "page_resize_2_1", "page_resize_3_2", "page_stitch_down", "page_stitch_across",
             "page_stitch_frames"]),
]


def is_timed(kernel, size):
    """A refusal and a stitched picture are not the same work."""
    return kernel != "page_panorama_apart" and size != ODD


# What a platform leaves out, and why.
SKIPPED = {("macos-arm64", "contours_dense 3840x2160"): "OpenCV needs over 20 s per call"}
# The builds of a platform.
VARIANTS = {"macos-arm64": ("pool", "nopool"), "linux-arm64": ("parallel",), "linux-x86_64": ("parallel",)}


def _known(wanted):
    """Stops on a pattern that matches no kernel."""
    kernels = [k for _, ks in TABLE for k in ks]
    unknown = [p for p in wanted if not any(fnmatchcase(k, p) for k in kernels)]
    if unknown:
        raise SystemExit(f"no kernel matches: {', '.join(unknown)}\nkernels: {' '.join(kernels)}")


def _chosen(only):
    """A test for kernel names from a comma list of names or shell patterns; an empty list takes all."""
    wanted = [p.strip() for p in only.split(",") if p.strip()]
    _known(wanted)
    return lambda k: not wanted or any(fnmatchcase(k, p) for p in wanted)


def pairs(only="", skip=()):
    """(kernel, size) pairs to measure, without the `kernel size` strings of `skip`."""
    chosen = _chosen(only)
    every = ((k, s) for sizes, ks in TABLE for k in ks if chosen(k) for s in sizes)
    return [(k, s) for k, s in every if f"{k} {s}" not in skip]


def timed_pairs(only="", skip=()):
    return [pair for pair in pairs(only, skip) if is_timed(*pair)]


def sizes():
    return sorted({s for group, _ in TABLE for s in group})


def rounds_for(kernel, size, base):
    """More rounds for the noisy cells."""
    if base < 9:
        return base
    if kernel == "ssim" or (kernel == "resize_kleidi_1_2_c1" and size == T):
        return max(base, 21)
    return max(base, 15) if kernel.startswith(("median", "remap")) else base


# Every kernel of a document pipeline is measured in these.
MODES = ("one", "all", "direct")
DIRECT = ("gaussian", "canny", "hough_lines", "warp", "remap", "median", "page_")


def modes_for(kernel, size):
    """`direct` (outside any pool) everywhere at two sizes, and at every size for the pool-sensitive kernels."""
    modes = ["one", "all"]
    if size in SMALL or kernel.startswith(DIRECT):
        modes.append("direct")
    if kernel.startswith(("median", "remap")):
        modes += ["spaced", "spacedall"]
    return modes


# Cells whose OpenCV side is the nearest pipeline of several calls, not one function that does the same.
NEAREST = ("page_unsharp", "page_crop", "page_planes", "page_overlap*", "page_drift", "page_stitch_*",
           "page_panorama*",
           "page_dewarp", "page_vectorize", "page_phash", "page_dhash")


def is_nearest(kernel):
    return any(fnmatchcase(kernel, p) for p in NEAREST)


# How far each measured number of a kernel may be from OpenCV's. Whole pixels and grey levels that must
# agree get 0.5; a panorama reports its width, height and mean. Any other kernel (`ssim`) gets 0.001.
VALUES = {"page_drift": 0.5, "page_otsu_level": 0.5, "page_otsu_vectorize": 1.0, "page_overlap": 1.0,
          "page_overlap_proof": 0.5,
          "page_panorama": 1.0, "page_panorama_scene": 1.0}


def value_tolerance(kernel, value):
    if kernel == "page_vectorize":
        return 0.05 * abs(value)
    return VALUES.get(kernel, 1e-3)


def opencv_mode(mode):
    """The OpenCV run an oxipix mode is compared with."""
    if mode == "one":
        return "one"
    return "spaced" if mode.startswith("spaced") else "all"
