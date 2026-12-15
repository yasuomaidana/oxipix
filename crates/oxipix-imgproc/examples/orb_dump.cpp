// Writes what cv::ORB::create()->detectAndCompute returns for a picture, for the `orb_parity` example.
//
//   c++ -std=c++17 -O2 orb_dump.cpp -o orb_dump $(pkg-config --cflags --libs opencv5)
//   ./orb_dump building.jpg > building.orb.csv
//
// One line per keypoint: x, y, size, angle, response (f32 bits in hex), octave, descriptor (hex).
#include <opencv2/features.hpp>
#include <opencv2/imgcodecs.hpp>

#include <cstdint>
#include <cstdio>
#include <cstring>

static uint32_t bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    cv::Mat image = cv::imread(argv[1], cv::IMREAD_GRAYSCALE), descriptors;
    if (image.empty()) return 1;
    std::vector<cv::KeyPoint> keypoints;
    cv::ORB::create()->detectAndCompute(image, cv::noArray(), keypoints, descriptors);
    for (size_t i = 0; i < keypoints.size(); i++) {
        const auto& k = keypoints[i];
        std::printf("%08x,%08x,%08x,%08x,%08x,%d,", bits(k.pt.x), bits(k.pt.y), bits(k.size), bits(k.angle),
                    bits(k.response), k.octave);
        for (int b = 0; b < 32; b++) std::printf("%02x", descriptors.at<uchar>((int)i, b));
        std::printf("\n");
    }
}
