// The nearest OpenCV pipelines for page cropping, unwarping, registration, stitching and vectorising.
// Same names as `src/cases/mosaic.rs`.
#include <algorithm>
#include <cmath>
#include "common.hpp"

static cv::Mat page_rgba() { return load("page_rgba", 4); }

static Op crop() {
    cv::Mat s = page_rgba();
    cv::Rect box(s.cols / 10, s.rows / 10, s.cols * 4 / 5, s.rows * 4 / 5);
    return image([s, box](cv::Mat& o) { o = s(box).clone(); });
}

static Op unwarp() {
    cv::Mat s = page_rgba();
    float x = static_cast<float>(s.cols - 1), y = static_cast<float>(s.rows - 1);
    cv::Point2f page[4] = {{0, 0}, {x, 0}, {x, y}, {0, y}};
    cv::Point2f quad[4] = {{0.05f * x, 0.02f * y}, {0.97f * x, 0.0f}, {x, 0.98f * y}, {0.0f, y}};
    std::vector<cv::Point2f> from(page, page + 4), to(quad, quad + 4);
    return image([s, from, to](cv::Mat& o) {
        cv::Mat map = cv::getPerspectiveTransform(from, to);
        cv::warpPerspective(s, o, map, s.size(), cv::INTER_LINEAR | cv::WARP_INVERSE_MAP);
    });
}

// The box of the largest outer contour on the minority side of Otsu's level.
static cv::Rect page_box(const cv::Mat& s) {
    cv::Mat grey, mask;
    cv::cvtColor(s, grey, cv::COLOR_RGBA2GRAY);
    cv::threshold(grey, mask, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
    if (size_t(cv::countNonZero(mask)) * 2 > mask.total()) cv::bitwise_not(mask, mask);
    std::vector<std::vector<cv::Point>> found;
    cv::findContours(mask, found, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);
    double most = 0.2 * double(mask.total());
    cv::Rect box(0, 0, s.cols, s.rows);
    for (const auto& c : found) {
        double area = cv::contourArea(c);
        if (area >= most) { most = area; box = cv::boundingRect(c); }
    }
    return box;
}

static Op dewarp() {
    cv::Mat s = load("desk_rgba", 4);
    return image([s](cv::Mat& o) {
        // oxipix changes its picture in place, so its cell copies the input too.
        cv::Mat work = s.clone();
        o = work(page_box(work)).clone();
    });
}

static Op planes() {
    cv::Mat s = page_rgba();
    return [s](Digest* d) mutable {
        std::vector<cv::Mat> all;
        cv::split(s, all);
        for (int c = 0; c < 3; ++c) all[size_t(c)] = all[size_t(c)].clone();
        cv::merge(all, s);
        if (d) *d = of_image(s);
    };
}

struct Pair { cv::Mat a, b; int overlap; };

static Pair halves(int shift, const std::string& name = "page_rgba") {
    cv::Mat s = load(name, 4);
    int w = s.cols - shift, part = s.rows * 3 / 5, step = s.rows * 2 / 5;
    return {s(cv::Rect(0, 0, w, part)).clone(), s(cv::Rect(shift, step, w, part)).clone(), part - step};
}

// Finds the top strip of `b` in `a`; oxipix scores every overlap from 5 % to 60 % of the height on a sparse grid.
static Op overlap() {
    Pair p = halves(0);
    return [p](Digest* d) {
        cv::Mat a, b, score;
        cv::cvtColor(p.a, a, cv::COLOR_RGBA2GRAY);
        cv::cvtColor(p.b, b, cv::COLOR_RGBA2GRAY);
        int least = a.rows / 20, most = a.rows * 3 / 5;
        cv::matchTemplate(a.rowRange(a.rows - most, a.rows), b.rowRange(0, least), score, cv::TM_CCOEFF_NORMED);
        cv::Point best;
        cv::minMaxLoc(score, nullptr, nullptr, nullptr, &best);
        if (d) *d = of_values({double(most - best.y)});
    };
}

// The middle of the shared strip, at most 512x128 as in oxipix, by phase correlation.
static Op drift() {
    Pair p = halves(3);
    return [p](Digest* d) {
        int w = std::min(p.a.cols, 512), h = std::min(p.overlap, 128);
        int x = (p.a.cols - w) / 2, y = (p.overlap - h) / 2;
        cv::Mat a, b, window;
        cv::cvtColor(p.a(cv::Rect(x, p.a.rows - p.overlap + y, w, h)), a, cv::COLOR_RGBA2GRAY);
        cv::cvtColor(p.b(cv::Rect(x, y, w, h)), b, cv::COLOR_RGBA2GRAY);
        a.convertTo(a, CV_32F);
        b.convertTo(b, CV_32F);
        cv::createHanningWindow(window, a.size(), CV_32F);
        cv::Point2d shift = cv::phaseCorrelate(a, b, window);
        if (d) *d = of_values({std::round(-shift.x)});
    };
}

// A linear fade from `a` to `b` along rows (`down`) or columns.
static void fade(const cv::Mat& a, const cv::Mat& b, bool down, cv::Mat out) {
    cv::Mat second(a.size(), CV_32F);
    int n = down ? a.rows : a.cols;
    for (int i = 0; i < n; ++i) (down ? second.row(i) : second.col(i)).setTo(float(i) / float(n));
    cv::blendLinear(a, b, 1.0f - second, second, out);
}

static Op stitched(Pair p, bool down) {
    return image([p, down](cv::Mat& o) {
        int n = p.overlap;
        cv::Size size = down ? cv::Size(p.a.cols, p.a.rows + p.b.rows - n) : cv::Size(p.a.cols + p.b.cols - n, p.a.rows);
        o = cv::Mat(size, CV_8UC4, cv::Scalar::all(255));
        // A section's shared and own part, and the place of the second section.
        cv::Rect shared(0, 0, down ? p.b.cols : n, down ? n : p.b.rows);
        cv::Point at = down ? cv::Point(0, p.a.rows - n) : cv::Point(p.a.cols - n, 0);
        p.a.copyTo(o(cv::Rect(0, 0, p.a.cols, p.a.rows)));
        cv::Rect own = down ? cv::Rect(0, n, p.b.cols, p.b.rows - n) : cv::Rect(n, 0, p.b.cols - n, p.b.rows);
        p.b(own).copyTo(o(own + at));
        fade(p.a(shared + at), p.b(shared), down, o(shared + at));
    });
}

static Op stitch_across() {
    cv::Mat s = page_rgba();
    int part = s.cols * 3 / 5, step = s.cols * 2 / 5;
    Pair p{s(cv::Rect(0, 0, part, s.rows)).clone(), s(cv::Rect(step, 0, part, s.rows)).clone(), part - step};
    return stitched(p, false);
}

// Weights of the rows `first..first + rows` of a frame: the distance to its nearest edge, 1 from `blend` pixels in.
static cv::Mat edge_weights(cv::Size frame, int first, int rows, int blend) {
    cv::Mat out(rows, frame.width, CV_32F);
    for (int y = 0; y < rows; ++y) {
        int row = std::min({first + y + 1, frame.height - first - y, blend});
        float* line = out.ptr<float>(y);
        for (int x = 0; x < frame.width; ++x)
            line[x] = float(std::min({x + 1, frame.width - x, row})) / float(blend);
    }
    return out;
}

static Op stitch_frames() {
    Pair p = halves(0);
    return image([p](cv::Mat& o) {
        const int n = p.overlap, at = p.a.rows - n, blend = 24;
        o = cv::Mat(at + p.b.rows, p.a.cols, CV_8UC4, cv::Scalar::all(255));
        p.a.rowRange(0, at).copyTo(o.rowRange(0, at));
        p.b.rowRange(n, p.b.rows).copyTo(o.rowRange(at + n, o.rows));
        cv::Mat seam = o.rowRange(at, at + n);
        cv::blendLinear(p.a.rowRange(at, p.a.rows), p.b.rowRange(0, n), edge_weights(p.a.size(), at, n, blend),
                        edge_weights(p.b.size(), 0, n, blend), seam);
    });
}

struct Features { std::vector<cv::KeyPoint> points; cv::Mat descriptors; };

static Features features(const cv::Mat& s) {
    cv::Mat grey;
    Features f;
    cv::cvtColor(s, grey, cv::COLOR_RGBA2GRAY);
    cv::ORB::create(500)->detectAndCompute(grey, cv::noArray(), f.points, f.descriptors);
    return f;
}

// The homography that takes a point of `b` to `a`.
static cv::Mat align(const cv::Mat& a, const cv::Mat& b) {
    Features fa = features(a), fb = features(b);
    std::vector<cv::DMatch> matches;
    cv::BFMatcher(cv::NORM_HAMMING, true).match(fb.descriptors, fa.descriptors, matches);
    std::vector<cv::Point2f> from, to;
    for (const auto& m : matches) {
        if (m.distance > 64) continue;
        from.push_back(fb.points[size_t(m.queryIdx)].pt);
        to.push_back(fa.points[size_t(m.trainIdx)].pt);
    }
    return cv::findHomography(from, to, cv::RANSAC, 3.0);
}

// The canvas in the plane of `a` that holds both frames.
static cv::Rect canvas(const cv::Mat& a, const cv::Mat& b, const cv::Mat& map) {
    float x = float(b.cols - 1), y = float(b.rows - 1);
    std::vector<cv::Point2f> corners = {{0, 0}, {x, 0}, {x, y}, {0, y}}, placed;
    cv::perspectiveTransform(corners, placed, map);
    // Matching positions a hundredth of a pixel off must not add a row.
    int left = 0, top = 0, right = a.cols - 1, bottom = a.rows - 1;
    for (const auto& p : placed) {
        left = std::min(left, cvRound(p.x));
        top = std::min(top, cvRound(p.y));
        right = std::max(right, cvRound(p.x));
        bottom = std::max(bottom, cvRound(p.y));
    }
    return {left, top, right - left + 1, bottom - top + 1};
}

static Op panorama(const std::string& name) {
    Pair p = halves(0, name);
    return [p](Digest* d) {
        cv::Mat map = align(p.a, p.b);
        cv::Rect all = canvas(p.a, p.b, map);
        cv::Mat shift = cv::Mat(cv::Matx33d(1, 0, -all.x, 0, 1, -all.y, 0, 0, 1)), frames[2], weights[2], out;
        const cv::Mat inputs[2] = {p.a, p.b}, maps[2] = {shift, cv::Mat(shift * map)};
        for (int k = 0; k < 2; ++k) {
            cv::Mat edges = edge_weights(inputs[k].size(), 0, inputs[k].rows, std::min(inputs[k].cols, inputs[k].rows) / 8);
            cv::warpPerspective(inputs[k], frames[k], maps[k], all.size());
            cv::warpPerspective(edges, weights[k], maps[k], all.size());
        }
        cv::blendLinear(frames[0], frames[1], weights[0], weights[1], out);
        out.setTo(cv::Scalar::all(255), (weights[0] + weights[1]) == 0);
        if (d) *d = of_values({double(out.cols), double(out.rows), of_image(out).mean});
    };
}

static Op vectorize() {
    cv::Mat s = page_rgba();
    return [s](Digest* d) {
        cv::Mat grey, mask, grid;
        cv::cvtColor(s, grey, cv::COLOR_RGBA2GRAY);
        cv::threshold(grey, mask, 0, 255, cv::THRESH_BINARY_INV | cv::THRESH_OTSU);
        cv::resize(mask, grid, cv::Size((s.cols + 3) / 4, (s.rows + 3) / 4), 0, 0, cv::INTER_NEAREST);
        std::vector<std::vector<cv::Point>> found;
        cv::findContours(grid, found, cv::RETR_LIST, cv::CHAIN_APPROX_NONE);
        size_t paths = 0, points = 0;
        for (const auto& c : found) {
            std::vector<cv::Point> simple;
            cv::approxPolyDP(c, simple, 1.5 / 4.0, true);
            if (simple.size() < 3) continue;
            ++paths;
            points += simple.size();
        }
        if (d) *d = of_values({double(paths), double(points)});
    };
}

void add_mosaic(Registry& r) {
    r["page_crop"] = crop;
    r["page_unwarp"] = unwarp;
    r["page_dewarp"] = dewarp;
    r["page_planes"] = planes;
    r["page_overlap"] = overlap;
    r["page_drift"] = drift;
    r["page_stitch_down"] = [] { return stitched(halves(0), true); };
    r["page_stitch_across"] = stitch_across;
    r["page_stitch_frames"] = stitch_frames;
    r["page_panorama"] = [] { return panorama("page_rgba"); };
    r["page_panorama_scene"] = [] { return panorama("scene_rgba"); };
    r["page_vectorize"] = vectorize;
}
