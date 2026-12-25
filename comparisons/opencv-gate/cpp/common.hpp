// Shared by the OpenCV side. Each case file adds its kernels to the registry; names match `src/cases/`.
#pragma once

#include <functional>
#include <map>
#include <sstream>
#include <string>
#include <vector>
#include <opencv2/opencv.hpp>

struct Digest { double w, h, mean; };
using Op = std::function<void(Digest*)>;
using Factory = std::function<Op()>;
using Registry = std::map<std::string, Factory>;

void add_analysis(Registry& r);
void add_filters(Registry& r);
void add_geometry(Registry& r);
void add_pixels(Registry& r);

// The raw input picture `name` at the current size.
cv::Mat load(const std::string& name, int channels);
// The current size.
cv::Size size_now();

inline cv::Mat gray() { return load("gray", 1); }
inline cv::Mat rgb() { return load("rgb", 3); }
inline cv::Mat rgba() { return load("rgba", 4); }

inline Digest of_image(const cv::Mat& m) {
    cv::Scalar s = cv::mean(m);
    double sum = 0.0;
    for (int c = 0; c < m.channels(); ++c) sum += s[c];
    return {double(m.cols), double(m.rows), sum / m.channels()};
}
inline Digest of_count(size_t n) { return {double(n), 1.0, 0.0}; }

template <class Fn> Op image(Fn fn) {
    return [fn](Digest* d) { cv::Mat out; fn(out); if (d) *d = of_image(out); };
}
