// OpenCV side. `gate_cpp <data> <kernel> <WxH> <one|all>` prints one round of one cell as JSON.
// Sampling is the rule of the guide harness (gate.cpp / sample.rs).
#include <algorithm>
#include <chrono>
#include <thread>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <functional>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include <opencv2/opencv.hpp>

struct Digest { double w, h, mean; };
using Op = std::function<void(Digest*)>;

static std::string g_data, g_size;
static int W, H;

static cv::Mat load(const std::string& name, int channels) {
    cv::Mat m(H, W, CV_8UC(channels));
    std::ifstream f(g_data + "/" + name + "_" + g_size + ".raw", std::ios::binary);
    f.read(reinterpret_cast<char*>(m.data), static_cast<std::streamsize>(m.total() * m.elemSize()));
    if (!f) { std::cerr << "cannot read input " << name << "\n"; std::exit(2); }
    return m;
}

static Digest of_image(const cv::Mat& m) {
    cv::Scalar s = cv::mean(m);
    double sum = 0.0;
    for (int c = 0; c < m.channels(); ++c) sum += s[c];
    return {double(m.cols), double(m.rows), sum / m.channels()};
}
static Digest of_count(size_t n) { return {double(n), 1.0, 0.0}; }

template <class Fn> static Op image(Fn fn) {
    return [fn](Digest* d) { cv::Mat out; fn(out); if (d) *d = of_image(out); };
}

static double ssim_of(const cv::Mat& i1, const cv::Mat& i2) {
    const double C1 = 6.5025, C2 = 58.5225;
    cv::Mat I1, I2;
    i1.convertTo(I1, CV_32F);
    i2.convertTo(I2, CV_32F);
    cv::Mat I1_2 = I1.mul(I1), I2_2 = I2.mul(I2), I1_I2 = I1.mul(I2);
    cv::Mat mu1, mu2;
    cv::GaussianBlur(I1, mu1, cv::Size(11, 11), 1.5);
    cv::GaussianBlur(I2, mu2, cv::Size(11, 11), 1.5);
    cv::Mat mu1_2 = mu1.mul(mu1), mu2_2 = mu2.mul(mu2), mu1_mu2 = mu1.mul(mu2);
    cv::Mat sigma1_2, sigma2_2, sigma12;
    cv::GaussianBlur(I1_2, sigma1_2, cv::Size(11, 11), 1.5); sigma1_2 -= mu1_2;
    cv::GaussianBlur(I2_2, sigma2_2, cv::Size(11, 11), 1.5); sigma2_2 -= mu2_2;
    cv::GaussianBlur(I1_I2, sigma12, cv::Size(11, 11), 1.5); sigma12 -= mu1_mu2;
    cv::Mat t1 = 2 * mu1_mu2 + C1, t2 = 2 * sigma12 + C2;
    cv::Mat t3 = t1.mul(t2);
    t1 = mu1_2 + mu2_2 + C1;
    t2 = sigma1_2 + sigma2_2 + C2;
    t1 = t1.mul(t2);
    cv::Mat map;
    cv::divide(t3, t1, map);
    return cv::mean(map)[0];
}

// The inverse rotation by 30 degrees and scale 0.6, in float as in Rust.
static cv::Matx23f rotation() {
    float cx = W / 2.0f, cy = H / 2.0f, angle = -30.0f * static_cast<float>(CV_PI) / 180.0f;
    float s = std::sin(angle), c = std::cos(angle), k = 1.0f / 0.6f;
    return {c * k, -s * k, cx - (c * cx - s * cy) * k, s * k, c * k, cy - (s * cx + c * cy) * k};
}

static cv::Mat perspective() {
    float w = static_cast<float>(W - 1), h = static_cast<float>(H - 1);
    cv::Point2f page[4] = {{0, 0}, {w, 0}, {w, h}, {0, h}};
    cv::Point2f quad[4] = {{0.05f * w, 0.02f * h}, {0.97f * w, 0.0f}, {w, 0.98f * h}, {0.0f, h}};
    return cv::getPerspectiveTransform(page, quad);
}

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

static std::vector<std::string> split(const std::string& t, char at) {
    std::vector<std::string> p;
    std::stringstream in(t);
    for (std::string s; std::getline(in, s, at);) p.push_back(s);
    return p;
}

static Op build(const std::string& k) {
    auto p = split(k, '_');
    if (p[0] == "resize") {
        int n = std::stoi(p[2]), den = std::stoi(p[3]);
        cv::Size size(W * n / den, H * n / den);
        int interp = p[1] == "exact" ? cv::INTER_LINEAR_EXACT : cv::INTER_LINEAR;
        cv::Mat s = p[4] == "c1" ? load("gray", 1) : load("rgb", 3);
        return image([s, size, interp](cv::Mat& o) { cv::resize(s, o, size, 0, 0, interp); });
    }
    if (p[0] == "morph") {
        int r = std::stoi(p[2]);
        cv::Mat s = load("gray", 1), e = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(2 * r + 1, 2 * r + 1));
        if (p[1] == "erode") return image([s, e](cv::Mat& o) { cv::erode(s, o, e); });
        if (p[1] == "dilate") return image([s, e](cv::Mat& o) { cv::dilate(s, o, e); });
        int type = p[1] == "open" ? cv::MORPH_OPEN : p[1] == "close" ? cv::MORPH_CLOSE : p[1] == "tophat" ? cv::MORPH_TOPHAT
                   : p[1] == "blackhat" ? cv::MORPH_BLACKHAT : cv::MORPH_GRADIENT;
        return image([s, e, type](cv::Mat& o) { cv::morphologyEx(s, o, type, e); });
    }
    auto gray = [] { return load("gray", 1); };
    auto rgb = [] { return load("rgb", 3); };
    auto rgba = [] { return load("rgba", 4); };
    auto weighted = [&](double a, double b, double g) {
        cv::Mat x = rgb(), y = load("rgb2", 3);
        return image([x, y, a, b, g](cv::Mat& o) { cv::addWeighted(x, a, y, b, g, o); });
    };
    // oxipix takes its weights as f32.
    if (k == "add_weighted_general") return weighted(0.6f, 0.4f, -3.3f);
    if (k == "add_weighted_37") return weighted(0.3f, 0.7f, 0.0f);
    if (k == "add_weighted_half") return weighted(0.5, 0.5, 0.0);
    if (k == "convert_scale") { cv::Mat s = rgb(); return image([s](cv::Mat& o) { s.convertTo(o, -1, 1.3f, 40.0); }); }
    if (k == "contours_external") return contour("blobs", cv::RETR_EXTERNAL);
    if (k == "contours_tree") return contour("blobs", cv::RETR_TREE);
    if (k == "contours_dense") return contour("dense", cv::RETR_TREE);
    if (k == "approx_poly") return approx("blobs");
    if (k == "approx_poly_dense") return approx("dense");
    auto gauss = [](cv::Mat s, int side, double sigma) {
        return image([s, side, sigma](cv::Mat& o) { cv::GaussianBlur(s, o, cv::Size(side, side), sigma); });
    };
    if (k == "gaussian14_gray") return gauss(gray(), 7, 1.4f);
    if (k == "gaussian10_rgb") return gauss(rgb(), 5, 1.0);
    if (k == "gaussian11r2_rgb") return gauss(rgb(), 5, 1.1f);
    if (k == "canny") {
        cv::Mat s = gray();
        return image([s](cv::Mat& o) { cv::Mat b; cv::GaussianBlur(s, b, cv::Size(7, 7), 1.4); cv::Canny(b, o, 50, 150, 3, true); });
    }
    if (k == "hough_lines") {
        cv::Mat s = load("edges", 1);
        return [s](Digest* d) { std::vector<cv::Vec2f> l; cv::HoughLines(s, l, 1.0, CV_PI / 180.0, 150); if (d) *d = of_count(l.size()); };
    }
    if (k == "canny_hough") {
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
    if (k == "warp_affine" || k == "warp_blur") {
        cv::Mat s = rgba();
        cv::Matx23f m = rotation();
        bool blurred = k == "warp_blur";
        return image([s, m, blurred](cv::Mat& o) {
            cv::warpAffine(s, o, m, s.size(), cv::INTER_LINEAR | cv::WARP_INVERSE_MAP);
            if (blurred) { cv::Mat b; cv::GaussianBlur(o, b, cv::Size(7, 7), 1.4); o = b; }
        });
    }
    if (k == "warp_perspective") {
        cv::Mat s = rgba(), m = perspective();
        return image([s, m](cv::Mat& o) { cv::warpPerspective(s, o, m, s.size(), cv::INTER_LINEAR | cv::WARP_INVERSE_MAP); });
    }
    if (k == "remap") {
        cv::Mat s = rgba(), map(s.size(), CV_32FC2);
        cv::Matx23f m = rotation();
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) {
                float fx = static_cast<float>(x), fy = static_cast<float>(y);
                map.at<cv::Vec2f>(y, x) = {m(0, 0) * fx + m(0, 1) * fy + m(0, 2), m(1, 0) * fx + m(1, 1) * fy + m(1, 2)};
            }
        return image([s, map](cv::Mat& o) { cv::remap(s, o, map, cv::noArray(), cv::INTER_LINEAR); });
    }
    if (k == "equalize_hist") { cv::Mat s = gray(); return image([s](cv::Mat& o) { cv::equalizeHist(s, o); }); }
    if (k == "hough_circles") {
        cv::Mat s = load("coins", 1);
        return [s](Digest* d) {
            std::vector<cv::Vec3f> c;
            cv::HoughCircles(s, c, cv::HOUGH_GRADIENT, 1.0, 20.0, 150.0, 25.0, 15, 40);
            if (d) *d = of_count(c.size());
        };
    }
    if (k == "match_t40" || k == "match_t128") {
        int side = k == "match_t40" ? 40 : 128;
        cv::Mat s = gray(), t = s(cv::Rect(W / 3, H / 3, side, side)).clone();
        return image([s, t](cv::Mat& o) { cv::matchTemplate(s, t, o, cv::TM_SQDIFF); });
    }
    if (k == "otsu") { cv::Mat s = load("coins", 1); return image([s](cv::Mat& o) { cv::threshold(s, o, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU); }); }
    if (k == "in_range_hsv") {
        cv::Mat s = load("logo", 3);
        return image([s](cv::Mat& o) {
            cv::Mat hsv, a, b;
            cv::cvtColor(s, hsv, cv::COLOR_RGB2HSV_FULL);
            cv::inRange(hsv, cv::Scalar(244, 128, 102), cv::Scalar(255, 255, 255), a);
            cv::inRange(hsv, cv::Scalar(0, 128, 102), cv::Scalar(11, 255, 255), b);
            cv::bitwise_or(a, b, o);
        });
    }
    if (p[0] == "filter2d") {
        cv::Mat s = p[2] == "gray" ? gray() : rgb();
        cv::Mat kernel = p[1] == "box" ? cv::Mat(cv::Mat::ones(5, 5, CV_32F) / 25.0f)
                                       : cv::Mat(cv::Matx33f(0, -1, 0, -1, 5, -1, 0, -1, 0), true);
        return image([s, kernel](cv::Mat& o) { cv::filter2D(s, o, -1, kernel); });
    }
    if (k == "ssim") {
        cv::Mat a = gray(), b = load("gray2", 1);
        return [a, b](Digest* d) { double v = ssim_of(a, b); if (d) *d = {0.0, 0.0, v}; };
    }
    if (p[0] == "distance") {
        cv::Mat s = load(p[1] == "coins" ? "mask" : "blobs", 1);
        return image([s](cv::Mat& o) { cv::distanceTransform(s, o, cv::DIST_L2, cv::DIST_MASK_PRECISE); });
    }
    if (p[0] == "bilateral") { cv::Mat s = p[1] == "gray" ? gray() : rgb(); return image([s](cv::Mat& o) { cv::bilateralFilter(s, o, 5, 30.0, 2.0); }); }
    if (p[0] == "pyrdown") { cv::Mat s = p[1] == "c1" ? gray() : rgb(); return image([s](cv::Mat& o) { cv::pyrDown(s, o); }); }
    if (k == "pyrup_c3") { cv::Mat s = rgb(); return image([s](cv::Mat& o) { cv::pyrUp(s, o); }); }
    if (k == "median3_rgb") { cv::Mat s = rgb(); return image([s](cv::Mat& o) { cv::medianBlur(s, o, 3); }); }
    if (k == "median5_rgb") { cv::Mat s = rgb(); return image([s](cv::Mat& o) { cv::medianBlur(s, o, 5); }); }
    if (k == "sobel_x") { cv::Mat s = gray(); return image([s](cv::Mat& o) { cv::Mat g; cv::Sobel(s, g, CV_16S, 1, 0, 3); cv::convertScaleAbs(g, o); }); }
    if (k == "clahe") { cv::Mat s = gray(); return image([s](cv::Mat& o) { cv::createCLAHE(2.0, cv::Size(8, 8))->apply(s, o); }); }
    if (k == "unsharp") {
        cv::Mat s = gray();
        return image([s](cv::Mat& o) { cv::Mat b; cv::GaussianBlur(s, b, cv::Size(7, 7), 1.5); cv::addWeighted(s, 2.0, b, -1.0, 0.0, o); });
    }
    if (k == "laplaciansharpen") { cv::Mat s = gray(); return image([s](cv::Mat& o) { cv::filter2D(s, o, -1, cv::Matx33f(0, -1, 0, -1, 5, -1, 0, -1, 0)); }); }
    if (k == "fast") { cv::Mat s = gray(); return [s](Digest* d) { std::vector<cv::KeyPoint> c; cv::FAST(s, c, 30, true); if (d) *d = of_count(c.size()); }; }
    if (k == "undistort") {
        cv::Mat s = rgba();
        return image([s](cv::Mat& o) {
            cv::Matx33d m(W, 0, W / 2.0, 0, W, H / 2.0, 0, 0, 1);
            cv::undistort(s, o, m, cv::Vec<double, 5>(0.15, 0, 0, 0, 0));
        });
    }
    std::cerr << "unknown kernel " << k << "\n";
    std::exit(2);
}

static double wall_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static double cpu_ms() {
    timespec t{};
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t);
    return 1e3 * static_cast<double>(t.tv_sec) + 1e-6 * static_cast<double>(t.tv_nsec);
}
static double batch(double (*now)(), int calls, const Op& op) {
    double start = now();
    for (int i = 0; i < calls; ++i) op(nullptr);
    return (now() - start) / calls;
}
// The median wall time of one call when the calls are 2 ms apart.
static double spaced(const Op& op) {
    op(nullptr);
    std::vector<double> s;
    for (int i = 0; i < 30; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        double start = wall_ms();
        op(nullptr);
        s.push_back(wall_ms() - start);
    }
    std::sort(s.begin(), s.end());
    return s[s.size() / 2];
}

static double sample(double (*now)(), const Op& op) {
    op(nullptr);
    double first = batch(wall_ms, 1, op);
    int calls = static_cast<int>(std::clamp(std::ceil(2.0 / std::max(first, 1e-6)), 1.0, 10000.0));
    double started = wall_ms();
    std::vector<double> s;
    while (s.size() < 3 || (s.size() < 30 && wall_ms() - started < 60.0)) s.push_back(batch(now, calls, op));
    std::sort(s.begin(), s.end());
    return s[s.size() / 2];
}

int main(int argc, char** argv) {
    if (argc != 5) { std::cerr << "usage: gate_cpp <data> <kernel> <WxH> <one|all>\n"; return 2; }
    g_data = argv[1];
    g_size = argv[3];
    std::sscanf(argv[3], "%dx%d", &W, &H);
    bool one = std::string(argv[4]) == "one";
    if (one) cv::setNumThreads(1);
    Op op = build(argv[2]);
    Digest d{};
    op(&d);
    double ms = std::string(argv[4]) == "spaced" ? spaced(op) : sample(one ? cpu_ms : wall_ms, op);
    std::cout.precision(12);
    std::cout << "{\"ms\": " << ms << ", \"w\": " << d.w << ", \"h\": " << d.h << ", \"mean\": " << d.mean << "}\n";
    return 0;
}
