// Shared by the OpenCV side. Each case file adds its kernels to the registry; names match `src/cases/`.
#pragma once

#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>
#include <opencv2/opencv.hpp>

// Size and mean, the whole output for the comparison (`gate_cpp ... dump`), and the measured numbers if that is what
// the kernel returns.
struct Digest { double w, h, mean; cv::Mat out; std::vector<double> numbers = {}; };
using Op = std::function<void(Digest*)>;
using Factory = std::function<Op()>;
using Registry = std::map<std::string, Factory>;

void add_analysis(Registry& r);
void add_filters(Registry& r);
void add_geometry(Registry& r);
void add_mosaic(Registry& r);
void add_page(Registry& r);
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
    return {double(m.cols), double(m.rows), sum / m.channels(), m};
}
inline Digest of_count(size_t n) { return {double(n), 1.0, 0.0, cv::Mat(1, 1, CV_64F, cv::Scalar(double(n)))}; }
// Things found, one row of CV_64F each.
inline Digest of_rows(const cv::Mat& m) { return {double(m.rows), 1.0, 0.0, m}; }
// Numbers and then the raw bytes of a picture as one output.
inline cv::Mat packed(const std::vector<double>& head, const cv::Mat& body) {
    cv::Mat whole = body.isContinuous() ? body : body.clone();
    size_t first = head.size() * sizeof(double), rest = whole.total() * whole.elemSize();
    cv::Mat all(1, int(first + rest), CV_8U);
    std::memcpy(all.data, head.data(), first);
    std::memcpy(all.data + first, whole.data, rest);
    return all;
}
inline Digest of_values(const std::vector<double>& v) {
    cv::Mat m(v, true);
    return {double(v.size()), 0.0, cv::mean(m)[0], m, v};
}

template <class Fn> Op image(Fn fn) {
    return [fn](Digest* d) { cv::Mat out; fn(out); if (d) *d = of_image(out); };
}
// A kernel whose output is one `cv::Mat` kept from call to call: OpenCV allocates it in the first call only.
template <class Fn> Op kept(Fn fn) {
    auto out = std::make_shared<cv::Mat>();
    return [fn, out](Digest* d) { fn(*out); if (d) *d = of_image(*out); };
}
