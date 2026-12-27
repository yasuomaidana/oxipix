// Warps, resizes and pyramids.
#include <cmath>
#include <memory>
#include "common.hpp"

// The inverse rotation by 30 degrees and scale 0.6, in float as in Rust.
static cv::Matx23f rotation() {
    cv::Size size = size_now();
    float cx = size.width / 2.0f, cy = size.height / 2.0f, angle = -30.0f * static_cast<float>(CV_PI) / 180.0f;
    float s = std::sin(angle), c = std::cos(angle), k = 1.0f / 0.6f;
    return {c * k, -s * k, cx - (c * cx - s * cy) * k, s * k, c * k, cy - (s * cx + c * cy) * k};
}

static cv::Mat perspective() {
    float w = static_cast<float>(size_now().width - 1), h = static_cast<float>(size_now().height - 1);
    cv::Point2f page[4] = {{0, 0}, {w, 0}, {w, h}, {0, h}};
    cv::Point2f quad[4] = {{0.05f * w, 0.02f * h}, {0.97f * w, 0.0f}, {w, 0.98f * h}, {0.0f, h}};
    return cv::getPerspectiveTransform(page, quad);
}

static void affine(const cv::Mat& s, const cv::Matx23f& m, cv::Mat& o) {
    cv::warpAffine(s, o, m, s.size(), cv::INTER_LINEAR | cv::WARP_INVERSE_MAP);
}

static Op warp_affine() {
    cv::Mat s = rgba();
    cv::Matx23f m = rotation();
    return image([s, m](cv::Mat& o) { affine(s, m, o); });
}

static Op warp_blur() {
    cv::Mat s = rgba();
    cv::Matx23f m = rotation();
    return image([s, m](cv::Mat& o) {
        cv::Mat warped;
        affine(s, m, warped);
        cv::GaussianBlur(warped, o, cv::Size(7, 7), 1.4);
    });
}

// `warp_blur` with both pictures kept between calls, as on the oxipix side of this cell.
static Op warp_blur_into() {
    cv::Mat s = rgba();
    cv::Matx23f m = rotation();
    auto warped = std::make_shared<cv::Mat>(), out = std::make_shared<cv::Mat>();
    return [s, m, warped, out](Digest* d) {
        affine(s, m, *warped);
        cv::GaussianBlur(*warped, *out, cv::Size(7, 7), 1.4);
        if (d) *d = of_image(*out);
    };
}

static Op warp_perspective() {
    cv::Mat s = rgba(), m = perspective();
    return image([s, m](cv::Mat& o) { cv::warpPerspective(s, o, m, s.size(), cv::INTER_LINEAR | cv::WARP_INVERSE_MAP); });
}

static Op remap() {
    cv::Mat s = rgba(), map(s.size(), CV_32FC2);
    cv::Matx23f m = rotation();
    for (int y = 0; y < map.rows; ++y)
        for (int x = 0; x < map.cols; ++x) {
            float fx = static_cast<float>(x), fy = static_cast<float>(y);
            map.at<cv::Vec2f>(y, x) = {m(0, 0) * fx + m(0, 1) * fy + m(0, 2), m(1, 0) * fx + m(1, 1) * fy + m(1, 2)};
        }
    return image([s, map](cv::Mat& o) { cv::remap(s, o, map, cv::noArray(), cv::INTER_LINEAR); });
}

static Op undistort() {
    cv::Mat s = rgba();
    return image([s](cv::Mat& o) {
        double w = s.cols, h = s.rows;
        cv::Matx33d m(w, 0, w / 2.0, 0, w, h / 2.0, 0, 0, 1);
        cv::undistort(s, o, m, cv::Vec<double, 5>(0.15, 0, 0, 0, 0));
    });
}

static Op resized(cv::Mat s, int num, int den, int interp) {
    cv::Size size(s.cols * num / den, s.rows * num / den);
    return image([s, size, interp](cv::Mat& o) { cv::resize(s, o, size, 0, 0, interp); });
}

// `resize_<kleidi|exact>_<num>_<den>_c<1|3>`.
static void add_resize(Registry& r, int num, int den) {
    const std::string scale = std::to_string(num) + "_" + std::to_string(den);
    for (const auto& [mode, interp] : {std::pair{"kleidi", cv::INTER_LINEAR}, std::pair{"exact", cv::INTER_LINEAR_EXACT}}) {
        const std::string name = std::string("resize_") + mode + "_" + scale;
        r[name + "_c1"] = [=, i = interp] { return resized(gray(), num, den, i); };
        r[name + "_c3"] = [=, i = interp] { return resized(rgb(), num, den, i); };
    }
}

// `area_<num>_<den>_c<1|4>`.
static void add_area(Registry& r, int num, int den) {
    const std::string name = "area_" + std::to_string(num) + "_" + std::to_string(den);
    r[name + "_c1"] = [=] { return resized(gray(), num, den, cv::INTER_AREA); };
    r[name + "_c4"] = [=] { return resized(rgba(), num, den, cv::INTER_AREA); };
}

static Op pyramid_down(cv::Mat s) {
    return image([s](cv::Mat& o) { cv::pyrDown(s, o); });
}

static Op pyramid_up() {
    cv::Mat s = rgb();
    return image([s](cv::Mat& o) { cv::pyrUp(s, o); });
}

void add_geometry(Registry& r) {
    r["warp_affine"] = warp_affine;
    r["warp_blur"] = warp_blur;
    r["warp_blur_into"] = warp_blur_into;
    r["warp_perspective"] = warp_perspective;
    r["remap"] = remap;
    r["undistort"] = undistort;
    for (const auto& [num, den] : {std::pair{1, 2}, {2, 1}, {3, 4}, {3, 2}, {5, 6}}) add_resize(r, num, den);
    for (const auto& [num, den] : {std::pair{1, 2}, {1, 4}, {3, 4}, {9, 20}}) add_area(r, num, den);
    r["pyrdown_c1"] = [] { return pyramid_down(gray()); };
    r["pyrdown_c3"] = [] { return pyramid_down(rgb()); };
    r["pyrup_c3"] = pyramid_up;
}
