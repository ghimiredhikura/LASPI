#pragma once
#include <opencv2/core.hpp>

namespace laspi {
struct Result {
    cv::Mat supports;          // CV_16U, 1/256 pixel units, zero = unavailable
    cv::Mat disparity;         // dense interpolation followed by median filtering
    int candidates = 0;
    int matched = 0;
    int retained = 0;
    double matchMs = 0;
    double refineMs = 0;
    double interpolateMs = 0;
};

Result estimate(const cv::Mat& left, const cv::Mat& right, int maxDisparity = 254);
Result estimateEnhanced(const cv::Mat& left, const cv::Mat& right, int maxDisparity = 254);
}
