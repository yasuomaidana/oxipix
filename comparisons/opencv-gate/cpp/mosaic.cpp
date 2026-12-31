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
        int least = p.a.rows / 20, most = p.a.rows * 3 / 5;
        cv::cvtColor(p.a.rowRange(p.a.rows - most, p.a.rows), a, cv::COLOR_RGBA2GRAY);
        cv::cvtColor(p.b.rowRange(0, least), b, cv::COLOR_RGBA2GRAY);
        cv::matchTemplate(a, b, score, cv::TM_CCOEFF_NORMED);
        cv::Point best;
        cv::minMaxLoc(score, nullptr, nullptr, nullptr, &best);
        if (d) *d = of_values({double(most - best.y)});
    };
}

// The same search with the shift across the page as well, up to a twentieth of the width to both sides. oxipix compares
// all lines of every overlap and says how sure it is; this looks for the top strip only.
static Op overlap_proof() {
    Pair p = halves(3);
    return [p](Digest* d) {
        cv::Mat a, b, score;
        int least = p.a.rows / 20, most = p.a.rows * 3 / 5, side = p.a.cols / 20;
        cv::cvtColor(p.a.rowRange(p.a.rows - most, p.a.rows), a, cv::COLOR_RGBA2GRAY);
        cv::cvtColor(p.b(cv::Rect(side, 0, p.b.cols - 2 * side, least)), b, cv::COLOR_RGBA2GRAY);
        cv::matchTemplate(a, b, score, cv::TM_CCOEFF_NORMED);
        cv::Point best;
        cv::minMaxLoc(score, nullptr, nullptr, nullptr, &best);
        if (d) *d = of_values({double(most - best.y), double(best.x - side)});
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

// A few stripes per thread, so that rows are not handed out one by one.
template <class Fn> static void each_row(int rows, Fn fn) {
    cv::parallel_for_(cv::Range(0, rows), [&](const cv::Range& r) {
        for (int y = r.start; y < r.end; ++y) fn(y);
    }, 4.0 * cv::getNumThreads());
}

// A linear fade from `a` to `b` along rows (`down`) or columns, row by row, so that no weight picture is needed.
static void fade(const cv::Mat& a, const cv::Mat& b, bool down, cv::Mat out) {
    if (down) {
        each_row(a.rows, [&](int y) {
            double second = double(y) / a.rows;
            cv::Mat line = out.row(y);
            cv::addWeighted(a.row(y), 1.0 - second, b.row(y), second, 0.0, line);
        });
        return;
    }
    cv::Mat second(1, a.cols, CV_32F);
    for (int x = 0; x < a.cols; ++x) second.at<float>(x) = float(x) / float(a.cols);
    cv::Mat first = 1.0f - second;
    each_row(a.rows, [&](int y) {
        cv::Mat line = out.row(y);
        cv::blendLinear(a.row(y), b.row(y), first, second, line);
    });
}

static Op stitched(Pair p, bool down) {
    return image([p, down](cv::Mat& o) {
        int n = p.overlap;
        cv::Size a = p.a.size(), b = p.b.size();
        // The first section's own part, the shared part and the second section's own part, each in its section.
        cv::Rect first = down ? cv::Rect(0, 0, a.width, a.height - n) : cv::Rect(0, 0, a.width - n, a.height);
        cv::Rect shared = down ? cv::Rect(0, 0, b.width, n) : cv::Rect(0, 0, n, b.height);
        cv::Rect last = down ? cv::Rect(0, n, b.width, b.height - n) : cv::Rect(n, 0, b.width - n, b.height);
        // The place of the second section.
        cv::Point at = down ? cv::Point(0, first.height) : cv::Point(first.width, 0);
        o.create(at.y + b.height, at.x + b.width, CV_8UC4);
        p.a(first).copyTo(o(first));
        p.b(last).copyTo(o(last + at));
        fade(p.a(shared + at), p.b(shared), down, o(shared + at));
    });
}

static Op stitch_across() {
    cv::Mat s = page_rgba();
    int part = s.cols * 3 / 5, step = s.cols * 2 / 5;
    Pair p{s(cv::Rect(0, 0, part, s.rows)).clone(), s(cv::Rect(step, 0, part, s.rows)).clone(), part - step};
    return stitched(p, false);
}

// 1 from `blend` pixels inside the left and right edge of a row, falling to the edge.
static cv::Mat column_weights(int width, int blend) {
    cv::Mat out(1, width, CV_32F);
    for (int x = 0; x < width; ++x) out.at<float>(x) = float(std::min({x + 1, width - x, blend})) / float(blend);
    return out;
}

static double row_weight(int y, int height, int blend) {
    return double(std::min({y + 1, height - y, blend})) / blend;
}

// The weights of a whole frame: the distance to its nearest edge, 1 from `blend` pixels in.
static cv::Mat edge_weights(cv::Size frame, int blend) {
    cv::Mat out(frame, CV_32F), columns = column_weights(frame.width, blend);
    each_row(frame.height, [&](int y) {
        cv::Mat line = out.row(y);
        cv::min(columns, row_weight(y, frame.height, blend), line);
    });
    return out;
}

static Op stitch_frames() {
    Pair p = halves(0);
    return image([p](cv::Mat& o) {
        const int n = p.overlap, at = p.a.rows - n, blend = 24;
        o.create(at + p.b.rows, p.a.cols, CV_8UC4);
        p.a.rowRange(0, at).copyTo(o.rowRange(0, at));
        p.b.rowRange(n, p.b.rows).copyTo(o.rowRange(at + n, o.rows));
        cv::Mat columns = column_weights(p.a.cols, blend);
        each_row(n, [&](int y) {
            cv::Mat first, second, line = o.row(at + y);
            cv::min(columns, row_weight(at + y, p.a.rows, blend), first);
            cv::min(columns, row_weight(y, p.b.rows, blend), second);
            cv::blendLinear(p.a.row(at + y), p.b.row(y), first, second, line);
        });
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

// The homography that takes a point of `b` to `a`, and how sure it is by the measure of `cv::Stitcher`, which refuses
// a pair below 1.
struct Alignment { cv::Mat map; double confidence; };

static Alignment align(const cv::Mat& a, const cv::Mat& b) {
    Features fa = features(a), fb = features(b);
    std::vector<cv::DMatch> matches;
    cv::BFMatcher(cv::NORM_HAMMING, true).match(fb.descriptors, fa.descriptors, matches);
    std::vector<cv::Point2f> from, to;
    for (const auto& m : matches) {
        if (m.distance > 64) continue;
        from.push_back(fb.points[size_t(m.queryIdx)].pt);
        to.push_back(fa.points[size_t(m.trainIdx)].pt);
    }
    if (from.size() < 4) return {{}, 0.0};
    cv::Mat inliers, map = cv::findHomography(from, to, cv::RANSAC, 3.0, inliers);
    double agree = inliers.empty() ? 0.0 : cv::countNonZero(inliers);
    return {map, map.empty() ? 0.0 : agree / (8.0 + 0.3 * double(from.size()))};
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

// The size as two CV_64F and then the pixels; the canvas of oxipix may have another size.
static Digest of_canvas(const cv::Mat& m) {
    Digest d = of_values({double(m.cols), double(m.rows), of_image(m).mean});
    d.out = packed({double(m.cols), double(m.rows)}, m);
    return d;
}

// Two halves of a page without overlap that repeat some text lines, see `src/cases/mosaic.rs`: 1 if they are taken
// for a pair.
static Op apart() {
    cv::Mat s = page_rgba();
    int half = s.rows / 2, repeated = s.rows * 5 / 64;
    cv::Mat a = s.rowRange(0, half).clone(), b = s.rowRange(half, 2 * half).clone();
    int from = half - s.rows * 8 / 64;
    a.rowRange(from, from + repeated).copyTo(b.rowRange(0, repeated));
    return [a, b](Digest* d) {
        double done = align(a, b).confidence >= 1.0 ? 1.0 : 0.0;
        if (d) *d = of_values({done});
    };
}

static Op panorama(const std::string& name) {
    Pair p = halves(0, name);
    return [p](Digest* d) {
        cv::Mat map = align(p.a, p.b).map;
        cv::Rect all = canvas(p.a, p.b, map);
        cv::Mat shift = cv::Mat(cv::Matx33d(1, 0, -all.x, 0, 1, -all.y, 0, 0, 1)), frames[2], weights[2], out;
        const cv::Mat inputs[2] = {p.a, p.b}, maps[2] = {shift, cv::Mat(shift * map)};
        for (int k = 0; k < 2; ++k) {
            cv::Mat edges = edge_weights(inputs[k].size(), std::min(inputs[k].cols, inputs[k].rows) / 8);
            cv::warpPerspective(inputs[k], frames[k], maps[k], all.size());
            cv::warpPerspective(edges, weights[k], maps[k], all.size());
        }
        cv::blendLinear(frames[0], frames[1], weights[0], weights[1], out);
        out.setTo(cv::Scalar::all(255), (weights[0] + weights[1]) == 0);
        if (d) *d = of_canvas(out);
    };
}

// 255 where every fourth pixel is at most `level`. `resize` would step 3.995 rows where the height is not a multiple
// of 4.
static cv::Mat every_fourth(const cv::Mat& grey, double level) {
    cv::Mat grid((grey.rows + 3) / 4, (grey.cols + 3) / 4, CV_8U);
    for (int y = 0; y < grid.rows; ++y)
        for (int x = 0; x < grid.cols; ++x) grid.at<uchar>(y, x) = grey.at<uchar>(4 * y, 4 * x) <= level ? 255 : 0;
    return grid;
}

static Op vectorize() {
    cv::Mat s = page_rgba();
    return [s](Digest* d) {
        cv::Mat grey, unused;
        cv::cvtColor(s, grey, cv::COLOR_RGBA2GRAY);
        double level = cv::threshold(grey, unused, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU | cv::THRESH_DRYRUN);
        cv::Mat grid = every_fourth(grey, level);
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
    r["page_overlap_proof"] = overlap_proof;
    r["page_drift"] = drift;
    r["page_stitch_down"] = [] { return stitched(halves(0), true); };
    r["page_stitch_across"] = stitch_across;
    r["page_stitch_frames"] = stitch_frames;
    r["page_panorama"] = [] { return panorama("page_rgba"); };
    r["page_panorama_scene"] = [] { return panorama("scene_rgba"); };
    r["page_panorama_apart"] = apart;
    r["page_vectorize"] = vectorize;
}
