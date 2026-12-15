// Prints golden lines for tests/resize_golden.rs from the OpenCV this program is linked against.
//
//   c++ -std=c++17 -O2 gen_resize_golden.cpp -o gen $(pkg-config --cflags --libs opencv4)
//   echo "1 64 48 32 24 1000" | ./gen portable > resize_x86.csv     # cn sw sh dw dh seed, one case per line
//
// The first argument is the mode column: `exact` for cv::INTER_LINEAR_EXACT (any build), `portable` for a build that runs OpenCV's own generic code (x86_64,
// no hardware-abstraction library), `kleidi` for Homebrew OpenCV on Apple silicon. Only the generic path is
// meaningful for `portable`; run it on a machine where cv::resize(INTER_LINEAR) is not routed to IPP or to a
// HAL (check with cv::getBuildInformation()).
#include <opencv2/opencv.hpp>
#include <cstdint>
#include <cstdio>
#include <cstring>

static uint32_t mix32(uint32_t z) { z ^= z >> 16; z *= 0x7feb352dU; z ^= z >> 15; z *= 0x846ca68bU; return z ^ (z >> 16); }
static uint64_t fnv(const cv::Mat& m) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (int y = 0; y < m.rows; y++)
        for (int i = 0; i < m.cols * m.channels(); i++) { h ^= m.ptr(y)[i]; h *= 0x100000001b3ULL; }
    return h;
}

int main(int argc, char** argv) {
    const char* mode = argc > 1 ? argv[1] : "portable";
    const bool exact = strcmp(mode, "exact") == 0;
    int cn, sw, sh, dw, dh; unsigned seed;
    while (scanf("%d %d %d %d %d %u", &cn, &sw, &sh, &dw, &dh, &seed) == 6) {
        cv::Mat src(sh, sw, CV_8UC(cn)), dst;
        for (int y = 0; y < sh; y++)
            for (int x = 0; x < sw; x++)
                for (int c = 0; c < cn; c++)
                    src.ptr(y)[x * cn + c] = mix32(seed + (uint32_t)((y * sw + x) * cn + c) * 0x9e3779b9U) >> 24;
        cv::resize(src, dst, cv::Size(dw, dh), 0, 0, exact ? cv::INTER_LINEAR_EXACT : cv::INTER_LINEAR);
        printf("%s,%d,%d,%d,%d,%d,%u,%016llx,%016llx\n", mode, cn, sw, sh, dw, dh, seed,
               (unsigned long long)fnv(src), (unsigned long long)fnv(dst));
    }
}
