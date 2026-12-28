// `diagcpp <gray|planes> <WxH> <one|all> <variant>` prints the median ms of one call, sampled as the gate does.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <iostream>
#include <string>
#include <vector>
#include <opencv2/opencv.hpp>

static double wall_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static double batch(int calls, const std::function<void()>& op) {
    double start = wall_ms();
    for (int i = 0; i < calls; ++i) op();
    return (wall_ms() - start) / calls;
}
static double sample(const std::function<void()>& op) {
    op();
    double first = batch(1, op);
    int calls = static_cast<int>(std::clamp(std::ceil(2.0 / std::max(first, 1e-6)), 1.0, 10000.0));
    double started = wall_ms();
    std::vector<double> s;
    while (s.size() < 3 || (s.size() < 30 && wall_ms() - started < 60.0)) s.push_back(batch(calls, op));
    std::sort(s.begin(), s.end());
    return s[s.size() / 2];
}

int main(int argc, char** argv) {
    if (argc != 5) return 2;
    int W, H;
    std::sscanf(argv[2], "%dx%d", &W, &H);
    if (std::string(argv[3]) == "one") cv::setNumThreads(1);
    std::string kind = argv[1], variant = argv[4];
    cv::Mat s(H, W, CV_8UC4);
    unsigned state = 12345;
    for (size_t i = 0; i < s.total() * 4; ++i) {
        state = state * 1664525u + 1013904223u;
        s.data[i] = static_cast<unsigned char>(state >> 24);
    }
    if (std::string(argv[1]) == "planes") for (size_t i = 3; i < s.total() * 4; i += 4) s.data[i] = 255;
    std::function<void()> op;
    cv::Mat kept;
    std::vector<cv::Mat> made;
    cv::split(s, made);
    if (kind == "gray" && variant == "fresh") op = [&] { cv::Mat out; cv::cvtColor(s, out, cv::COLOR_RGBA2GRAY); };
    else if (kind == "gray" && variant == "reuse") op = [&] { cv::cvtColor(s, kept, cv::COLOR_RGBA2GRAY); };
    else if (kind == "planes" && variant == "full") op = [&] {
        std::vector<cv::Mat> all;
        cv::split(s, all);
        for (int c = 0; c < 3; ++c) all[size_t(c)] = all[size_t(c)].clone();
        cv::merge(all, s);
    };
    else if (kind == "planes" && variant == "split") op = [&] { std::vector<cv::Mat> all; cv::split(s, all); };
    else if (kind == "planes" && variant == "clone3") op = [&] { cv::Mat a = made[0].clone(), b = made[1].clone(), c = made[2].clone(); };
    else if (kind == "planes" && variant == "merge") op = [&] { cv::merge(made, s); };
    else return 2;
    std::cout.precision(12);
    std::cout << sample(op) << "\n";
    return 0;
}
