// `cv <op> <st|mt> <width> <height> <channels>`: median milliseconds of one OpenCV call.
#include <opencv2/imgproc.hpp>
#if __has_include(<opencv2/features.hpp>)
#include <opencv2/features.hpp>
#else
#include <opencv2/features2d.hpp>
#endif
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <string>
#include <vector>

static double now(clockid_t c) { timespec t; clock_gettime(c, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

static void input(const std::string& op, size_t w, size_t h, size_t c, uint8_t* d) {
  if (op != "fast_scene" && op != "orb_scene") {
    for (size_t i = 0; i < w * h * c; i++) d[i] = (uint8_t)(((uint64_t)i * 2654435761ull) >> 13);
    return;
  }
  for (size_t i = 0; i < w * h; i++) d[i] = 64 + (((i % w + 2 * (i / w)) >> 3) % 64);
  for (size_t k = 0; k < 400; k++) {
    auto r = [&](size_t j) { return (size_t)((uint64_t)(k * 7 + j) * 2654435761ull) >> 7; };
    size_t x0 = r(0) % w, y0 = r(1) % h, rw = 4 + r(2) % 37, rh = 4 + r(3) % 37;
    uint8_t v = r(4) % 256;
    for (size_t y = y0; y < std::min(y0 + rh, h); y++)
      std::fill(d + y * w + x0, d + y * w + std::min(x0 + rw, w), v);
  }
}

template <class F> static void time_it(clockid_t k, F f) {
  unsigned n = 1;
  for (;;) { double t = now(k); for (unsigned i = 0; i < n; i++) f(); if (now(k) - t > 0.05) break; n *= 2; }
  std::vector<double> v;
  for (int r = 0; r < 5; r++) {
    double t = now(k);
    for (unsigned i = 0; i < (n + 1) / 2; i++) f();
    v.push_back((now(k) - t) / ((n + 1) / 2) * 1e3);
  }
  std::sort(v.begin(), v.end());
  printf("%g\n", v[2]);
}

int main(int, char** argv) {
  std::string op = argv[1];
  bool st = std::string(argv[2]) == "st";
  if (st) cv::setNumThreads(1);
  int w = atoi(argv[3]), h = atoi(argv[4]), c = atoi(argv[5]);
  cv::Mat a(h, w, CV_8UC(c));
  input(op, w, h, c, a.data);
  clockid_t k = st ? CLOCK_PROCESS_CPUTIME_ID : CLOCK_MONOTONIC;
  if (op == "pyr_down")
    time_it(k, [&] { cv::Mat o; cv::pyrDown(a, o); asm volatile("" ::"r"(o.data) : "memory"); });
  else if (op == "pyr_up")
    time_it(k, [&] { cv::Mat o; cv::pyrUp(a, o); asm volatile("" ::"r"(o.data) : "memory"); });
  else if (op.rfind("resize", 0) == 0) {
    cv::Size d = op == "resize_half" ? cv::Size((w + 1) / 2, (h + 1) / 2)
               : op == "resize_up2"  ? cv::Size(2 * w, 2 * h)
                                     : cv::Size((int)std::lround(w / 1.2), (int)std::lround(h / 1.2));
    time_it(k, [&] { cv::Mat o; cv::resize(a, o, d, 0, 0, cv::INTER_LINEAR); asm volatile("" ::"r"(o.data) : "memory"); });
  } else if (op == "orb_scene") {
    auto orb = cv::ORB::create();
    size_t found = 0;
    time_it(k, [&] { std::vector<cv::KeyPoint> p; cv::Mat d; orb->detectAndCompute(a, cv::noArray(), p, d); found = p.size(); asm volatile("" ::"r"(d.data) : "memory"); });
    fprintf(stderr, "keypoints %zu\n", found);
  } else
    time_it(k, [&] { std::vector<cv::KeyPoint> p; cv::FAST(a, p, 20, true); asm volatile("" ::"r"(p.data()) : "memory"); });
}
