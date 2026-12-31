// Kernels that read a picture and return something else.
#include "common.hpp"

static Op contour(const std::string& name, int mode) {
    cv::Mat m = load(name, 1);
    return [m, mode](Digest* d) {
        std::vector<std::vector<cv::Point>> c;
        std::vector<cv::Vec4i> hier;
        cv::findContours(m, c, hier, mode, cv::CHAIN_APPROX_NONE);
        if (d) *d = of_count(c.size());
    };
}

static Op approx(const std::string& name) {
    std::vector<std::vector<cv::Point>> found;
    cv::findContours(load(name, 1), found, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);
    return [found](Digest* d) {
        size_t n = 0;
        for (const auto& c : found) {
            std::vector<cv::Point> a;
            cv::approxPolyDP(c, a, 2.0, true);
            n += a.size();
        }
        if (d) *d = of_count(n);
    };
}

static Op lines() {
    cv::Mat s = load("edges", 1);
    return [s](Digest* d) {
        std::vector<cv::Vec2f> l;
        cv::HoughLines(s, l, 1.0, CV_PI / 180.0, 150);
        if (d) *d = of_count(l.size());
    };
}

static Op canny_lines() {
    cv::Mat s = gray();
    return [s](Digest* d) {
        cv::Mat b, e;
        std::vector<cv::Vec2f> l;
        cv::GaussianBlur(s, b, cv::Size(7, 7), 1.4);
        cv::Canny(b, e, 50, 150, 3, true);
        cv::HoughLines(e, l, 1.0, CV_PI / 180.0, 150);
        if (d) *d = of_count(l.size());
    };
}

static Op circles() {
    cv::Mat s = load("coins", 1);
    return [s](Digest* d) {
        std::vector<cv::Vec3f> c;
        cv::HoughCircles(s, c, cv::HOUGH_GRADIENT, 1.0, 20.0, 150.0, 25.0, 15, 40);
        if (d) *d = of_count(c.size());
    };
}

static Op matching(int side) {
    cv::Mat s = gray();
    cv::Mat t = s(cv::Rect(s.cols / 3, s.rows / 3, side, side)).clone();
    return image([s, t](cv::Mat& o) { cv::matchTemplate(s, t, o, cv::TM_SQDIFF); });
}

static cv::Mat elliptical_mask(int side) {
    cv::Mat m(side, side, CV_8U, cv::Scalar(0));
    float c = (static_cast<float>(side) - 1.0f) * 0.5f;
    float r2 = (static_cast<float>(side) * 0.5f) * (static_cast<float>(side) * 0.5f);
    for (int y = 0; y < side; ++y) {
        uchar* row = m.ptr<uchar>(y);
        float dy = static_cast<float>(y) - c;
        for (int x = 0; x < side; ++x) {
            float dx = static_cast<float>(x) - c;
            if (dx * dx + dy * dy <= r2) row[x] = 1;
        }
    }
    return m;
}

static Op matching_masked(int side) {
    cv::Mat s = gray();
    cv::Mat t = s(cv::Rect(s.cols / 3, s.rows / 3, side, side)).clone();
    cv::Mat m = elliptical_mask(side);
    return image([s, t, m](cv::Mat& o) { cv::matchTemplate(s, t, o, cv::TM_SQDIFF, m); });
}

static Op distances(const std::string& name) {
    cv::Mat s = load(name, 1);
    return image([s](cv::Mat& o) { cv::distanceTransform(s, o, cv::DIST_L2, cv::DIST_MASK_PRECISE); });
}

static Op corners() {
    cv::Mat s = gray();
    return [s](Digest* d) {
        std::vector<cv::KeyPoint> c;
        cv::FAST(s, c, 30, true);
        if (d) *d = of_count(c.size());
    };
}

void add_analysis(Registry& r) {
    r["contours_external"] = [] { return contour("blobs", cv::RETR_EXTERNAL); };
    r["contours_tree"] = [] { return contour("blobs", cv::RETR_TREE); };
    r["contours_dense"] = [] { return contour("dense", cv::RETR_TREE); };
    r["approx_poly"] = [] { return approx("blobs"); };
    r["approx_poly_dense"] = [] { return approx("dense"); };
    r["hough_lines"] = lines;
    r["canny_hough"] = canny_lines;
    r["hough_circles"] = circles;
    r["match_t40"] = [] { return matching(40); };
    r["match_t128"] = [] { return matching(128); };
    r["match_t40_masked"] = [] { return matching_masked(40); };
    r["match_t128_masked"] = [] { return matching_masked(128); };
    r["distance_coins"] = [] { return distances("mask"); };
    r["distance_blobs"] = [] { return distances("blobs"); };
    r["fast"] = corners;
}
