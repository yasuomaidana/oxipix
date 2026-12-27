// Per-pixel kernels.
#include "common.hpp"

static Op weighted(double a, double b, double g) {
    cv::Mat x = rgb(), y = load("rgb2", 3);
    return image([x, y, a, b, g](cv::Mat& o) { cv::addWeighted(x, a, y, b, g, o); });
}

static Op convert_scale() {
    cv::Mat s = rgb();
    return image([s](cv::Mat& o) { s.convertTo(o, -1, 1.3f, 40.0); });
}

static Op equalize() {
    cv::Mat s = gray();
    return image([s](cv::Mat& o) { cv::equalizeHist(s, o); });
}

static Op otsu() {
    cv::Mat s = load("coins", 1);
    return image([s](cv::Mat& o) { cv::threshold(s, o, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU); });
}

static Op adaptive() {
    cv::Mat s = gray();
    return image([s](cv::Mat& o) { cv::adaptiveThreshold(s, o, 255, cv::ADAPTIVE_THRESH_MEAN_C, cv::THRESH_BINARY, 25, 1); });
}

static Op in_range_hsv() {
    cv::Mat s = load("logo", 3);
    return image([s](cv::Mat& o) {
        cv::Mat hsv, a, b;
        cv::cvtColor(s, hsv, cv::COLOR_RGB2HSV_FULL);
        cv::inRange(hsv, cv::Scalar(244, 128, 102), cv::Scalar(255, 255, 255), a);
        cv::inRange(hsv, cv::Scalar(0, 128, 102), cv::Scalar(11, 255, 255), b);
        cv::bitwise_or(a, b, o);
    });
}

static Op clahe() {
    cv::Mat s = gray();
    return image([s](cv::Mat& o) { cv::createCLAHE(2.0, cv::Size(8, 8))->apply(s, o); });
}

static Op unsharp() {
    cv::Mat s = gray();
    return image([s](cv::Mat& o) {
        cv::Mat b;
        cv::GaussianBlur(s, b, cv::Size(7, 7), 1.5);
        cv::addWeighted(s, 2.0, b, -1.0, 0.0, o);
    });
}

void add_pixels(Registry& r) {
    // oxipix takes its weights as f32.
    r["add_weighted_general"] = [] { return weighted(0.6f, 0.4f, -3.3f); };
    r["add_weighted_37"] = [] { return weighted(0.3f, 0.7f, 0.0f); };
    r["add_weighted_half"] = [] { return weighted(0.5, 0.5, 0.0); };
    r["convert_scale"] = convert_scale;
    r["equalize_hist"] = equalize;
    r["otsu"] = otsu;
    r["adaptive_threshold"] = adaptive;
    r["in_range_hsv"] = in_range_hsv;
    r["clahe"] = clahe;
    r["unsharp"] = unsharp;
}
