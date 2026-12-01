// Copy of cvbench/bench2.cpp, extended: phaseCorrelate only, single-thread CPU time AND default-threads wall
// time; `bench2 shift a.pgm b.pgm` prints cv::phaseCorrelate's answer for a fixture pair.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <iostream>
#include <opencv2/opencv.hpp>
#include <vector>
template <class Fn> double bench_cpu_ms(Fn fn) {
    for (int i = 0; i < 2; ++i) fn();
    std::vector<double> s;
    for (int i = 0; i < 25; ++i) {
        std::clock_t c0 = std::clock(); fn(); std::clock_t c1 = std::clock();
        s.push_back(1000.0 * (double)(c1 - c0) / CLOCKS_PER_SEC);
    }
    std::sort(s.begin(), s.end());
    return s[s.size() / 4];
}
template <class Fn> double bench_wall_ms(Fn fn) {
    for (int i = 0; i < 2; ++i) fn();
    std::vector<double> s;
    for (int i = 0; i < 25; ++i) {
        auto c0 = std::chrono::steady_clock::now(); fn(); auto c1 = std::chrono::steady_clock::now();
        s.push_back(std::chrono::duration<double, std::milli>(c1 - c0).count());
    }
    std::sort(s.begin(), s.end());
    return s[s.size() / 4];
}
static cv::Mat noise(int w, int h, uint32_t seed) {
    cv::Mat m(h, w, CV_8UC1);
    for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) {
        uint32_t hash = ((uint32_t)x * 0x9E3779B1u ^ (uint32_t)y * 0x85EBCA77u ^ seed) * 0xC2B2AE3Du;
        m.at<uint8_t>(y, x) = hash >> 24;
    }
    return m;
}
int main(int argc, char** argv) {
    if (argc == 4 && (std::string(argv[1]) == "shift" || std::string(argv[1]) == "shift-hann")) {
        cv::Mat a = cv::imread(argv[2], cv::IMREAD_GRAYSCALE), b = cv::imread(argv[3], cv::IMREAD_GRAYSCALE);
        cv::Mat fa, fb, win;
        a.convertTo(fa, CV_32F); b.convertTo(fb, CV_32F);
        cv::createHanningWindow(win, a.size(), CV_32F);
        if (std::string(argv[1]) == "shift-hann") win = win.mul(win);  // the full Hann window
        double response = 0;
        cv::Point2d p = cv::phaseCorrelate(fa, fb, win, &response);
        std::printf("%.6f %.6f %.6f\n", p.x, p.y, response);
        return 0;
    }
    int threads = cv::getNumThreads();
    struct S { const char* n; int w, h; } sizes[] = {{"256", 256, 256}, {"1080p", 1920, 1080}, {"a4", 2480, 3508}};
    for (auto s : sizes) {
        cv::Mat ga = noise(s.w, s.h, 1), gb = noise(s.w, s.h, 2);
        cv::Mat win; cv::createHanningWindow(win, cv::Size(s.w, s.h), CV_32F);
        auto run = [&] { cv::Mat fa, fb; ga.convertTo(fa, CV_32F); gb.convertTo(fb, CV_32F); cv::phaseCorrelate(fa, fb, win); };
        cv::setNumThreads(1);
        double one = bench_cpu_ms(run);
        cv::setNumThreads(threads);
        double all = bench_wall_ms(run);
        std::printf("opencv %s 1thread_cpu=%.2f all%d_wall=%.2f\n", s.n, one, threads, all);
    }
}
