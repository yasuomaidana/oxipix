// OpenCV side. `gate_cpp <data> <kernel> <WxH> <one|all|spaced>` prints one round of one cell as JSON.
// The sampling rule is the one of `src/sample.rs`.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <iostream>
#include <thread>
#include <sys/resource.h>
#include "common.hpp"

static std::string g_data, g_size;
static int W, H;

cv::Mat load(const std::string& name, int channels) {
    cv::Mat m(H, W, CV_8UC(channels));
    std::ifstream f(g_data + "/" + name + "_" + g_size + ".raw", std::ios::binary);
    f.read(reinterpret_cast<char*>(m.data), static_cast<std::streamsize>(m.total() * m.elemSize()));
    if (!f) { std::cerr << "cannot read input " << name << "\n"; std::exit(2); }
    return m;
}

cv::Size size_now() { return {W, H}; }

static Op build(const std::string& kernel) {
    Registry r;
    add_analysis(r);
    add_filters(r);
    add_geometry(r);
    add_pixels(r);
    auto found = r.find(kernel);
    if (found == r.end()) { std::cerr << "unknown kernel " << kernel << "\n"; std::exit(2); }
    return found->second();
}

static double wall_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static double cpu_ms() {
    timespec t{};
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t);
    return 1e3 * static_cast<double>(t.tv_sec) + 1e-6 * static_cast<double>(t.tv_nsec);
}
static long g_calls = 0;
static long minor_faults() {
    rusage u{};
    getrusage(RUSAGE_SELF, &u);
    return u.ru_minflt;
}
static double batch(double (*now)(), int calls, const Op& op) {
    g_calls += calls;
    double start = now();
    for (int i = 0; i < calls; ++i) op(nullptr);
    return (now() - start) / calls;
}
static double middle(std::vector<double>& s) {
    std::sort(s.begin(), s.end());
    return s[s.size() / 2];
}
// The median wall time of one call when the calls are 2 ms apart.
static double spaced(const Op& op) {
    op(nullptr);
    std::vector<double> s;
    for (int i = 0; i < 30; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        s.push_back(batch(wall_ms, 1, op));
    }
    return middle(s);
}
static double sample(double (*now)(), const Op& op) {
    op(nullptr);
    double first = batch(wall_ms, 1, op);
    int calls = static_cast<int>(std::clamp(std::ceil(2.0 / std::max(first, 1e-6)), 1.0, 10000.0));
    double started = wall_ms();
    std::vector<double> s;
    while (s.size() < 3 || (s.size() < 30 && wall_ms() - started < 60.0)) s.push_back(batch(now, calls, op));
    return middle(s);
}

int main(int argc, char** argv) {
    if (argc != 5) { std::cerr << "usage: gate_cpp <data> <kernel> <WxH> <one|all|spaced>\n"; return 2; }
    g_data = argv[1];
    g_size = argv[3];
    std::sscanf(argv[3], "%dx%d", &W, &H);
    const std::string mode = argv[4];
    if (mode == "one") cv::setNumThreads(1);
    Op op = build(argv[2]);
    Digest d{};
    op(&d);
    for (int i = 0; i < 3; ++i) op(nullptr);
    long before = minor_faults();
    g_calls = 0;
    double ms = mode == "spaced" ? spaced(op) : sample(mode == "one" ? cpu_ms : wall_ms, op);
    // `sample` and `spaced` each make one call outside `batch`.
    if (std::getenv("CVG_DIAG")) std::cerr << "faults_per_call " << double(minor_faults() - before) / double(g_calls + 1) << " calls " << g_calls + 1 << "\n";
    std::cout.precision(12);
    std::cout << "{\"ms\": " << ms << ", \"w\": " << d.w << ", \"h\": " << d.h << ", \"mean\": " << d.mean << "}\n";
    return 0;
}
