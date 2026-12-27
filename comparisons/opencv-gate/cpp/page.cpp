// Kernels on whole pages, one colour plane or one RGBA picture at a time. Same names as `src/cases/page.rs`.
// oxipix repeats the nearest pixel at the picture's edge in its filters, so the borders are BORDER_REPLICATE here.
#include <cmath>
#include "common.hpp"

static cv::Mat page() { return load("page", 1); }
static cv::Mat page_rgba() { return load("page_rgba", 4); }

template <class Fn> static Factory on_plane(Fn fn) {
    return [fn] { cv::Mat s = page(); return image([s, fn](cv::Mat& o) { fn(s, o); }); };
}
template <class Fn> static Factory on_rgba(Fn fn) {
    return [fn] { cv::Mat s = page_rgba(); return image([s, fn](cv::Mat& o) { fn(s, o); }); };
}

static void box15(const cv::Mat& s, cv::Mat& o) {
    cv::blur(s, o, cv::Size(31, 31), cv::Point(-1, -1), cv::BORDER_REPLICATE);
}

static Factory square(int type) {
    return on_plane([type](const cv::Mat& s, cv::Mat& o) {
        cv::morphologyEx(s, o, type, cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3)));
    });
}

// The unsharp mask of OpenCV's documentation, which leaves low-contrast pixels alone.
static void unsharp(const cv::Mat& s, cv::Mat& o) {
    const float amount = 1.2f;
    cv::Mat blurred, apart;
    cv::GaussianBlur(s, blurred, cv::Size(5, 5), 1.0, 1.0, cv::BORDER_REPLICATE);
    cv::addWeighted(s, 1.0 + amount, blurred, -amount, 0.0, o);
    cv::absdiff(s, blurred, apart);
    s.copyTo(o, apart < 2);
}

static void laplacian(const cv::Mat& s, cv::Mat& o) {
    const float k = 0.5f;
    cv::Matx33f kernel(0, -k, 0, -k, 1 + 4 * k, -k, 0, -k, 0);
    cv::filter2D(s, o, -1, kernel, cv::Point(-1, -1), 0.0, cv::BORDER_REPLICATE);
}

static Op otsu_level() {
    cv::Mat s = page();
    return [s](Digest* d) {
        cv::Mat unused;
        double v = cv::threshold(s, unused, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU | cv::THRESH_DRYRUN);
        if (d) *d = of_values({v});
    };
}

// How many, then box, area and centre of each and the label of every pixel. The first row of OpenCV is the background,
// which oxipix does not return. oxipix keeps its centres as floats.
static Digest of_components(const cv::Mat& labels, const cv::Mat& stats, const cv::Mat& centroids) {
    std::vector<double> head = {double(stats.rows - 1)};
    for (int i = 1; i < stats.rows; ++i) {
        for (int k = 0; k < 5; ++k) head.push_back(stats.at<int>(i, k));
        for (int k = 0; k < 2; ++k) head.push_back(static_cast<float>(centroids.at<double>(i, k)));
    }
    return {double(stats.rows - 1), 1.0, 0.0, packed(head, labels)};
}

static Op components(const std::string& name, int connectivity) {
    cv::Mat s = load(name, 1);
    return [s, connectivity](Digest* d) {
        cv::Mat labels, stats, centroids;
        cv::connectedComponentsWithStats(s, labels, stats, centroids, connectivity, CV_32S);
        if (d) *d = of_components(labels, stats, centroids);
    };
}

static Op lines() {
    cv::Mat s = load("text", 1);
    return [s](Digest* d) {
        std::vector<cv::Vec2f> l;
        cv::HoughLines(s, l, 1.0, CV_PI / 180.0, 150);
        if (!d) return;
        cv::Mat found;
        cv::Mat(l).reshape(1, static_cast<int>(l.size())).convertTo(found, CV_64F);
        for (int i = 0; i < found.rows; ++i) found.at<double>(i, 1) *= 180.0 / CV_PI;
        *d = of_rows(found);
    };
}

// Edges of text in steps of a tenth of a degree, up to 45 degrees off both axes, with the votes of each line.
static Op fine_lines() {
    cv::Mat s = load("text_edges", 1);
    return [s](Digest* d) {
        std::vector<cv::Vec3f> l;
        cv::HoughLines(s, l, 1.0, CV_PI / 1800.0, s.cols / 8, 0, 0, -CV_PI / 4.0, 3.0 * CV_PI / 4.0);
        if (!d) return;
        cv::Mat found;
        cv::Mat(l).reshape(1, static_cast<int>(l.size())).convertTo(found, CV_64F);
        for (int i = 0; i < found.rows; ++i) found.at<double>(i, 1) *= 180.0 / CV_PI;
        *d = of_rows(found);
    };
}

using Contours = std::vector<std::vector<cv::Point>>;
using Measure = cv::Vec<double, 5>;

static Contours outlines(const cv::Mat& s) {
    Contours found;
    cv::findContours(s, found, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);
    return found;
}

static Measure measured(const std::vector<cv::Point>& c) {
    cv::Rect box = cv::boundingRect(c);
    return {cv::contourArea(c), double(box.x), double(box.y), double(box.width), double(box.height)};
}

// Number of points, area, box and all points of each contour.
static Digest of_contours(const Contours& found) {
    std::vector<double> all;
    for (const auto& c : found) {
        Measure m = measured(c);
        all.push_back(double(c.size()));
        all.insert(all.end(), m.val, m.val + 5);
        for (const auto& p : c) all.insert(all.end(), {double(p.x), double(p.y)});
    }
    return {double(found.size()), 1.0, 0.0, cv::Mat(all, true)};
}

static Op contours() {
    cv::Mat s = load("text", 1);
    return [s](Digest* d) {
        Contours found = outlines(s);
        if (d) *d = of_contours(found);
    };
}

static Op measures() {
    Contours found = outlines(load("text", 1));
    return [found](Digest* d) {
        std::vector<Measure> all;
        for (const auto& c : found) all.push_back(measured(c));
        if (d) *d = of_rows(cv::Mat(all, true).reshape(1, static_cast<int>(all.size())));
    };
}

static void skew(const cv::Mat& s, cv::Mat& o) {
    float angle = 2.3f * static_cast<float>(CV_PI) / 180.0f, sin = std::sin(angle), cos = std::cos(angle);
    float cx = static_cast<float>(s.cols) / 2.0f, cy = static_cast<float>(s.rows) / 2.0f;
    cv::Matx23f inverse(cos, -sin, cx - cos * cx + sin * cy, sin, cos, cy - sin * cx - cos * cy);
    cv::warpAffine(s, o, inverse, s.size(), cv::INTER_LINEAR | cv::WARP_INVERSE_MAP);
}

static void undistorted(const cv::Mat& s, cv::Mat& o) {
    double cx = s.cols / 2.0, cy = s.rows / 2.0, f = cx / std::tan(65.0 * CV_PI / 360.0);
    cv::undistort(s, o, cv::Matx33d(f, 0, cx, 0, f, cy, 0, 0, 1), cv::Vec<double, 5>(0.15, 0, 0, 0, 0));
}

static Factory resized(int num, int den) {
    return on_rgba([num, den](const cv::Mat& s, cv::Mat& o) {
        cv::resize(s, o, cv::Size(s.cols * num / den, s.rows * num / den), 0, 0, cv::INTER_LINEAR);
    });
}

static Digest of_bits(const cv::Mat& set) {
    return {64.0, 1.0, 0.0, set};
}

// `img_hash::PHash`, whose module is not part of a plain OpenCV build.
static Op phash() {
    cv::Mat s = page();
    return [s](Digest* d) {
        cv::Mat small, wide, dct;
        cv::resize(s, small, cv::Size(32, 32), 0, 0, cv::INTER_LINEAR_EXACT);
        small.convertTo(wide, CV_32F);
        cv::dct(wide, dct);
        cv::Mat low = dct(cv::Rect(0, 0, 8, 8));
        low.at<float>(0, 0) = 0.0f;
        cv::Mat set = low > cv::mean(low)[0];
        if (d) *d = of_bits(set);
    };
}

static Op dhash() {
    cv::Mat s = page();
    return [s](Digest* d) {
        cv::Mat small;
        cv::resize(s, small, cv::Size(9, 8), 0, 0, cv::INTER_LINEAR_EXACT);
        cv::Mat set = small.colRange(0, 8) > small.colRange(1, 9);
        if (d) *d = of_bits(set);
    };
}

void add_page(Registry& r) {
    r["page_gray"] = on_rgba([](const cv::Mat& s, cv::Mat& o) { cv::cvtColor(s, o, cv::COLOR_RGBA2GRAY); });
    r["page_otsu"] = on_plane([](const cv::Mat& s, cv::Mat& o) {
        cv::threshold(s, o, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
    });
    r["page_otsu_level"] = otsu_level;
    r["page_otsu_vectorize"] = otsu_level;
    r["page_box15"] = on_plane(box15);
    r["page_clahe"] = on_plane([](const cv::Mat& s, cv::Mat& o) { cv::createCLAHE(2.0, cv::Size(8, 8))->apply(s, o); });
    r["page_median3"] = on_plane([](const cv::Mat& s, cv::Mat& o) { cv::medianBlur(s, o, 3); });
    r["page_open1"] = square(cv::MORPH_OPEN);
    r["page_close1"] = square(cv::MORPH_CLOSE);
    r["page_unsharp"] = on_plane(unsharp);
    r["page_laplacian"] = on_plane(laplacian);
    r["page_components4"] = [] { return components("text", 4); };
    r["page_components8"] = [] { return components("bright", 8); };
    r["page_hough"] = lines;
    r["page_hough_fine"] = fine_lines;
    r["page_contours"] = contours;
    r["page_measures"] = measures;
    r["page_skew"] = on_rgba(skew);
    r["page_undistort"] = on_rgba(undistorted);
    r["page_resize_2_1"] = resized(2, 1);
    r["page_resize_3_2"] = resized(3, 2);
    r["page_resize_1_2"] = resized(1, 2);
    r["page_phash"] = phash;
    r["page_dhash"] = dhash;
}
