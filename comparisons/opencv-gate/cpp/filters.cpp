// Neighbourhood filters and the measures built on them.
#include "common.hpp"

static Op gauss(cv::Mat s, int side, double sigma) {
    return image([s, side, sigma](cv::Mat& o) { cv::GaussianBlur(s, o, cv::Size(side, side), sigma); });
}

static Op gauss_into(cv::Mat s, int side, double sigma) {
    return kept([s, side, sigma](cv::Mat& o) { cv::GaussianBlur(s, o, cv::Size(side, side), sigma); });
}

static Op canny() {
    cv::Mat s = gray();
    return image([s](cv::Mat& o) {
        cv::Mat b;
        cv::GaussianBlur(s, b, cv::Size(7, 7), 1.4);
        cv::Canny(b, o, 50, 150, 3, true);
    });
}

static Op sobel() {
    cv::Mat s = gray();
    return image([s](cv::Mat& o) {
        cv::Mat g;
        cv::Sobel(s, g, CV_16S, 1, 0, 3);
        cv::convertScaleAbs(g, o);
    });
}

static Op filtered(cv::Mat s, cv::Mat kernel) {
    return image([s, kernel](cv::Mat& o) { cv::filter2D(s, o, -1, kernel); });
}
static cv::Mat box5() { return cv::Mat(cv::Mat::ones(5, 5, CV_32F) / 25.0f); }
static cv::Mat sharpen3() { return cv::Mat(cv::Matx33f(0, -1, 0, -1, 5, -1, 0, -1, 0), true); }

static Op bilateral(cv::Mat s) {
    return image([s](cv::Mat& o) { cv::bilateralFilter(s, o, 5, 30.0, 2.0); });
}

static Op median(int side) {
    cv::Mat s = rgb();
    return image([s, side](cv::Mat& o) { cv::medianBlur(s, o, side); });
}

static Op morph(int type, int radius) {
    cv::Mat s = gray();
    cv::Mat e = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(2 * radius + 1, 2 * radius + 1));
    // MORPH_ERODE and MORPH_DILATE are the plain calls.
    return image([s, e, type](cv::Mat& o) { cv::morphologyEx(s, o, type, e); });
}

static cv::Mat blurred11(const cv::Mat& m) {
    cv::Mat o;
    cv::GaussianBlur(m, o, cv::Size(11, 11), 1.5);
    return o;
}

static double ssim_of(const cv::Mat& a, const cv::Mat& b) {
    const double C1 = 6.5025, C2 = 58.5225;
    cv::Mat x, y;
    a.convertTo(x, CV_32F);
    b.convertTo(y, CV_32F);
    cv::Mat mx = blurred11(x), my = blurred11(y);
    cv::Mat mx2 = mx.mul(mx), my2 = my.mul(my), mxy = mx.mul(my);
    cv::Mat sx = blurred11(x.mul(x)) - mx2, sy = blurred11(y.mul(y)) - my2, sxy = blurred11(x.mul(y)) - mxy;
    cv::Mat top = (2 * mxy + C1).mul(2 * sxy + C2);
    cv::Mat bottom = (mx2 + my2 + C1).mul(sx + sy + C2);
    cv::Mat map;
    cv::divide(top, bottom, map);
    return cv::mean(map)[0];
}

static Op ssim() {
    cv::Mat a = gray(), b = load("gray2", 1);
    return [a, b](Digest* d) {
        double v = ssim_of(a, b);
        if (d) *d = of_values({v});
    };
}

static void add_morph(Registry& r) {
    const std::map<std::string, int> types = {
        {"erode", cv::MORPH_ERODE},   {"dilate", cv::MORPH_DILATE},     {"open", cv::MORPH_OPEN},
        {"close", cv::MORPH_CLOSE},   {"tophat", cv::MORPH_TOPHAT},     {"blackhat", cv::MORPH_BLACKHAT},
        {"gradient", cv::MORPH_GRADIENT},
    };
    for (const auto& [name, type] : types)
        for (int radius : {1, 2, 5, 7, 10, 15, 25})
            r["morph_" + name + "_" + std::to_string(radius)] = [t = type, radius] { return morph(t, radius); };
}

void add_filters(Registry& r) {
    r["gaussian14_gray"] = [] { return gauss(gray(), 7, 1.4f); };
    r["gaussian10_rgb"] = [] { return gauss(rgb(), 5, 1.0); };
    r["gaussian11r2_rgb"] = [] { return gauss(rgb(), 5, 1.1f); };
    r["gaussian25_rgb"] = [] { return gauss(rgb(), 11, 2.5); };
    r["gaussian14_gray_into"] = [] { return gauss_into(gray(), 7, 1.4f); };
    r["gaussian10_rgb_into"] = [] { return gauss_into(rgb(), 5, 1.0); };
    r["gaussian11r2_rgb_into"] = [] { return gauss_into(rgb(), 5, 1.1f); };
    r["gaussian25_rgb_into"] = [] { return gauss_into(rgb(), 11, 2.5); };
    r["canny"] = canny;
    r["sobel_x"] = sobel;
    r["filter2d_box_rgb"] = [] { return filtered(rgb(), box5()); };
    r["filter2d_box_gray"] = [] { return filtered(gray(), box5()); };
    r["filter2d_sharpen_rgb"] = [] { return filtered(rgb(), sharpen3()); };
    r["laplaciansharpen"] = [] { return filtered(gray(), sharpen3()); };
    r["bilateral_rgb"] = [] { return bilateral(rgb()); };
    r["bilateral_gray"] = [] { return bilateral(gray()); };
    r["median3_rgb"] = [] { return median(3); };
    r["median5_rgb"] = [] { return median(5); };
    r["ssim"] = ssim;
    add_morph(r);
}
