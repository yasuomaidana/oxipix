// Writes the ORB goldens from the OpenCV 5.1.0 this program is linked against. See gen_orb_golden.sh.
//
//   gen_orb_golden <dir with building.png and box.png> <out dir> <tag>
//   gen_orb_golden fuzz <count> <out file>
//
// orb_<tag>.csv     one `case` line per input and parameter set, followed by its `kp` lines, in output order.
// retain_<tag>.csv  the order KeyPointsFilter::retainBest leaves (the standard library's nth_element + partition).
// blur_<tag>.csv    hashes of the float GaussianBlur that ORB runs on its pyramid sub-matrices.
#include <opencv2/core.hpp>
#include <opencv2/features.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static uint32_t mix32(uint32_t z) {
    z ^= z >> 16; z *= 0x7feb352dU; z ^= z >> 15; z *= 0x846ca68bU; return z ^ (z >> 16);
}
static const uint32_t G = 0x9e3779b9U;

static uint64_t fnv(const uint8_t* p, size_t n, uint64_t h) {
    for (size_t i = 0; i < n; i++) { h ^= p[i]; h *= 0x100000001b3ULL; }
    return h;
}
static uint64_t fnv(const cv::Mat& m) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (int y = 0; y < m.rows; y++) h = fnv(m.ptr(y), m.cols * m.elemSize(), h);
    return h;
}
static uint32_t bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

static cv::Mat noise(int w, int h, uint32_t seed) {
    cv::Mat m(h, w, CV_8U);
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) m.at<uchar>(y, x) = mix32(seed + (uint32_t)(y * w + x) * G) >> 24;
    return m;
}

// A gradient, 400 rectangles and +-4 of noise.
static cv::Mat scene(int w, int h, uint32_t seed) {
    cv::Mat m(h, w, CV_8U);
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) m.at<uchar>(y, x) = 64 + ((x + 2 * y) >> 3) % 64;
    uint32_t n = 0;
    auto next = [&]() { return mix32(seed + G * (n++)); };
    for (int i = 0; i < 400; i++) {
        int rw = 4 + next() % 37, rh = 4 + next() % 37;
        int x0 = next() % w, y0 = next() % h, v = next() % 256;
        for (int y = y0; y < std::min(h, y0 + rh); y++)
            for (int x = x0; x < std::min(w, x0 + rw); x++) m.at<uchar>(y, x) = v;
    }
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            int v = m.at<uchar>(y, x) + (int)(mix32((seed ^ 0xa5a5a5a5U) + (uint32_t)(y * w + x) * G) % 9) - 4;
            m.at<uchar>(y, x) = std::max(0, std::min(255, v));
        }
    return m;
}

// Nearest-neighbour rotation about the centre in 16.16 fixed point, so that the tests can redo it exactly.
static cv::Mat rotate(const cv::Mat& s, int64_t c, int64_t sn) {
    cv::Mat d(s.rows, s.cols, CV_8U, cv::Scalar(0));
    for (int y = 0; y < s.rows; y++)
        for (int x = 0; x < s.cols; x++) {
            int64_t dx = 2 * x - (s.cols - 1), dy = 2 * y - (s.rows - 1);
            int64_t u = c * dx + sn * dy + ((int64_t)(s.cols - 1) << 16);
            int64_t v = -sn * dx + c * dy + ((int64_t)(s.rows - 1) << 16);
            int64_t sx = (u + (1 << 16)) >> 17, sy = (v + (1 << 16)) >> 17;
            if (sx >= 0 && sy >= 0 && sx < s.cols && sy < s.rows) d.at<uchar>(y, x) = s.at<uchar>(sy, sx);
        }
    return d;
}

static cv::Mat transform(const cv::Mat& s, const std::string& t) {
    cv::Mat d;
    if (t == "rot30") return rotate(s, 56756, 32768);
    if (t == "rot90") return rotate(s, 0, 65536);
    if (t == "rot180") return rotate(s, -65536, 0);
    if (t == "half") { cv::resize(s, d, cv::Size((s.cols + 1) / 2, (s.rows + 1) / 2), 0, 0, cv::INTER_LINEAR_EXACT); return d; }
    if (t == "s144") { cv::resize(s, d, cv::Size(s.cols * 25 / 36, s.rows * 25 / 36), 0, 0, cv::INTER_LINEAR_EXACT); return d; }
    return s.clone();
}

// One keypoint and its descriptor. By default two FNV-1a hashes (fields, descriptor), so that a mismatch names
// the case, the index and which of the two differs; with ORB_FULL=1 in the environment, every value.
static void keypoint(FILE* out, const char* tag, const cv::KeyPoint& k, const uchar* desc) {
    const uint32_t f[6] = {bits(k.pt.x), bits(k.pt.y), bits(k.size), bits(k.angle), bits(k.response),
                           (uint32_t)k.octave};
    if (std::getenv("ORB_FULL")) {
        std::fprintf(out, "%s,%08x,%08x,%08x,%08x,%08x,%u,", tag, f[0], f[1], f[2], f[3], f[4], f[5]);
        for (int b = 0; b < 32; b++) std::fprintf(out, "%02x", desc[b]);
        std::fputc('\n', out);
        return;
    }
    uint8_t le[24];
    for (int i = 0; i < 24; i++) le[i] = f[i / 4] >> (8 * (i % 4));
    std::fprintf(out, "%s,%016llx,%016llx\n", tag, (unsigned long long)fnv(le, 24, 0xcbf29ce484222325ULL),
                 (unsigned long long)fnv(desc, 32, 0xcbf29ce484222325ULL));
}

struct Params {
    int nf = 500; float sf = 1.2f; int nl = 8, et = 31, fl = 0, score = 0, ps = 31, ft = 20, mask = 0;
};

static void orb_case(FILE* out, const std::string& gen, const std::string& t, const cv::Mat& base, uint32_t seed,
                     const Params& p) {
    cv::Mat image = transform(base, t), mask, desc, again;
    if (p.mask) {
        mask = cv::Mat::zeros(image.size(), CV_8U);
        mask(cv::Rect(image.cols / 4, image.rows / 4, image.cols / 2, image.rows / 2)).setTo(255);
    }
    auto orb = cv::ORB::create(p.nf, p.sf, p.nl, p.et, p.fl, 2,
                               p.score ? cv::ORB::FAST_SCORE : cv::ORB::HARRIS_SCORE, p.ps, p.ft);
    std::vector<cv::KeyPoint> kps;
    orb->detectAndCompute(image, mask, kps, desc);
    std::vector<cv::KeyPoint> given = kps;
    orb->compute(image, given, again);
    const bool same = given.size() == kps.size() && (kps.empty() || cv::norm(desc, again, cv::NORM_HAMMING) == 0);
    std::fprintf(out, "case,%s,%s,%d,%d,%u,%d,%08x,%d,%d,%d,%d,%d,%d,%d,%016llx,%zu,%d\n", gen.c_str(), t.c_str(),
                 base.cols, base.rows, seed, p.nf, bits(p.sf), p.nl, p.et, p.fl, p.score, p.ps, p.ft, p.mask,
                 (unsigned long long)fnv(image), kps.size(), same ? 1 : 0);
    for (size_t i = 0; i < kps.size(); i++) keypoint(out, "kp", kps[i], desc.ptr((int)i));
    if (same) return;
    // `compute` on the detected keypoints does not give what `detectAndCompute` gave: record it too.
    std::fprintf(out, "computed,%zu\n", given.size());
    for (size_t i = 0; i < given.size(); i++) keypoint(out, "ck", given[i], again.ptr((int)i));
}

static void orb_cases(FILE* out, const std::string& images) {
    cv::Mat building = cv::imread(images + "/building.png", cv::IMREAD_GRAYSCALE);
    cv::Mat box = cv::imread(images + "/box.png", cv::IMREAD_GRAYSCALE);
    CV_Assert(!building.empty() && !box.empty());
    const Params d;
    orb_case(out, "scene", "none", scene(320, 240, 2), 2, d);
    orb_case(out, "scene", "none", scene(640, 480, 4), 4, d);
    orb_case(out, "scene", "none", scene(1920, 1080, 5), 5, d);
    orb_case(out, "noise", "none", noise(200, 150, 6), 6, d);
    orb_case(out, "noise", "none", noise(63, 63, 7), 7, d);
    orb_case(out, "noise", "none", noise(62, 90, 8), 8, d);
    for (const char* t : {"none", "rot30", "rot90", "rot180", "half", "s144"}) {
        orb_case(out, "building", t, building, 0, d);
        orb_case(out, "box", t, box, 0, d);
    }
    std::vector<Params> variants(12, d);
    variants[0].nf = 5000; variants[1].nf = 1; variants[2].score = 1; variants[3].fl = 1; variants[4].fl = 3;
    variants[5].ps = 25; variants[6].et = 19; variants[7].nl = 1; variants[8].sf = 1.5f; variants[9].ft = 5;
    variants[10].mask = 1; variants[11].ps = 41; variants[11].et = 45;
    for (const auto& p : variants) {
        orb_case(out, "scene", "none", scene(640, 480, 4), 4, p);
        orb_case(out, "building", "none", building, 0, p);
    }
}

// `count` random inputs and parameter sets, for a black-box comparison beyond the recorded goldens: point the
// `orb_golden` test at the file with ORB_GOLDEN.
static Params random_params(uint32_t seed) {
    auto pick = [seed](uint32_t n, uint32_t below) { return mix32(seed + G * n) % below; };
    Params p;
    p.nf = 1 + pick(1, 2000);
    p.sf = 1.05f + 0.001f * pick(2, 950);
    p.nl = 1 + pick(3, 10);
    p.et = pick(4, 50);
    p.fl = pick(5, 4) == 0 ? 1 + pick(6, 3) : 0;
    p.score = pick(7, 4) == 0;
    p.ps = pick(8, 3) == 0 ? 2 + pick(9, 60) : 31;
    p.ft = 1 + pick(10, 60);
    p.mask = pick(11, 5) == 0;
    return p;
}

static void fuzz_cases(FILE* out, uint32_t count) {
    const char* transforms[] = {"none", "rot30", "rot90", "rot180", "half", "s144"};
    uint32_t skipped = 0;
    for (uint32_t c = 0; c < count; c++) {
        const uint32_t seed = mix32(c + 77);
        const int w = 20 + mix32(seed ^ 1) % 680, h = 20 + mix32(seed ^ 2) % 500;
        const bool noisy = mix32(seed ^ 3) % 4 == 0;
        cv::Mat base = noisy ? noise(w, h, seed) : scene(w, h, seed);
        try {
            orb_case(out, noisy ? "noise" : "scene", transforms[mix32(seed ^ 4) % 6], base, seed, random_params(seed));
        } catch (const cv::Exception&) {
            skipped++;  // OpenCV asserts when a pyramid level has no pixel: there is nothing to compare with.
        }
    }
    std::printf("%u cases, %u that OpenCV refused\n", count - skipped, skipped);
}

// McIlroy's adversary: values chosen while nth_element runs, so that it takes its worst-case path.
static std::vector<int> adversary(int n, int nth) {
    std::vector<int> value(n, n), index(n);
    int solid = 0, candidate = 0;
    for (int i = 0; i < n; i++) index[i] = i;
    std::nth_element(index.begin(), index.begin() + nth, index.end(), [&](int x, int y) {
        if (value[x] == n && value[y] == n) value[x == candidate ? x : y] = solid++;
        if (value[x] == n) candidate = x;
        else if (value[y] == n) candidate = y;
        return value[x] > value[y];
    });
    for (int i = 0; i < n; i++) if (value[i] == n) value[i] = solid++;
    return value;
}

static uint64_t retained(const std::vector<int>& responses, int keep, size_t* count) {
    std::vector<cv::KeyPoint> kps;
    for (size_t i = 0; i < responses.size(); i++)
        kps.emplace_back(cv::Point2f(0, 0), 1.f, -1.f, (float)responses[i], 0, (int)i);
    cv::KeyPointsFilter::retainBest(kps, keep);
    uint64_t h = 0xcbf29ce484222325ULL;
    for (const auto& k : kps) {
        uint8_t le[4] = {(uint8_t)k.class_id, (uint8_t)(k.class_id >> 8), (uint8_t)(k.class_id >> 16),
                         (uint8_t)(k.class_id >> 24)};
        h = fnv(le, 4, h);
    }
    *count = kps.size();
    return h;
}

// random,<seed>,<len>,<keep>,<distinct values>,<kept>,<hash>: response i is mix32(seed + i*G) % distinct.
// given,<keep>,<kept>,<hash>,<responses separated by ;>
static void random_cases(FILE* out) {
    for (uint32_t c = 0; c < 1500; c++) {
        uint32_t seed = mix32(c + 1);
        int len = 1 + mix32(seed ^ 1) % (c % 10 == 0 ? 4000 : 64);
        int keep = mix32(seed ^ 2) % (len + 2);
        uint32_t distinct = 1 + mix32(seed ^ 3) % (c % 3 == 0 ? 4 : 100000);
        std::vector<int> r(len);
        for (int i = 0; i < len; i++) r[i] = mix32(seed + (uint32_t)i * G) % distinct;
        size_t kept;
        uint64_t h = retained(r, keep, &kept);
        std::fprintf(out, "random,%u,%d,%d,%u,%zu,%016llx\n", seed, len, keep, distinct, kept, (unsigned long long)h);
    }
}

static void adversary_cases(FILE* out) {
    for (int len : {16, 17, 64, 200, 1000, 3000})
        for (int keep : {1, len / 4, len / 2, len - 1}) {
            std::vector<int> r = adversary(len, keep - 1);
            size_t kept;
            uint64_t h = retained(r, keep, &kept);
            std::fprintf(out, "given,%d,%zu,%016llx,", keep, kept, (unsigned long long)h);
            for (int i = 0; i < len; i++) std::fprintf(out, "%s%d", i ? ";" : "", r[i]);
            std::fputc('\n', out);
        }
}

// blur,<gen>,<w>,<h>,<seed>,<hash>: the blur of a level that is a sub-matrix of a reflect-101 padded picture.
static void blur_cases(FILE* out) {
    const int sizes[][2] = {{7, 7}, {65, 63}, {97, 61}, {320, 240}, {641, 359}, {1920, 1080}};
    uint32_t seed = 100;
    for (const auto& s : sizes)
        for (const char* gen : {"noise", "scene"}) {
            cv::Mat m = gen[0] == 'n' ? noise(s[0], s[1], ++seed) : scene(s[0], s[1], ++seed), padded;
            cv::copyMakeBorder(m, padded, 32, 32, 32, 32, cv::BORDER_REFLECT_101);
            cv::Mat level = padded(cv::Rect(32, 32, s[0], s[1]));
            cv::GaussianBlur(level, level, cv::Size(7, 7), 2, 2, cv::BORDER_REFLECT_101);
            std::fprintf(out, "blur,%s,%d,%d,%u,%016llx\n", gen, s[0], s[1], seed, (unsigned long long)fnv(level));
        }
}

int main(int argc, char** argv) {
    if (argc != 4) return 2;
    if (std::string(argv[1]) == "fuzz") {
        FILE* f = std::fopen(argv[3], "wb");
        CV_Assert(f);
        fuzz_cases(f, std::atoi(argv[2]));
        std::fclose(f);
        return 0;
    }
    const std::string images = argv[1], dir = argv[2], tag = argv[3];
    auto open = [&](const char* kind) {
        FILE* f = std::fopen((dir + "/" + kind + "_" + tag + ".csv").c_str(), "wb");
        CV_Assert(f);
        return f;
    };
    FILE* f = open("orb");
    orb_cases(f, images);
    std::fclose(f);
    f = open("retain");
    random_cases(f);
    adversary_cases(f);
    std::fclose(f);
    f = open("blur");
    blur_cases(f);
    std::fclose(f);
    std::puts(cv::getCPUFeaturesLine().c_str());
    return 0;
}
