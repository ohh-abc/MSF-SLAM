#ifndef VISUALIZATION_CONFIG_H
#define VISUALIZATION_CONFIG_H

#include <opencv2/core.hpp>

namespace ORB_SLAM3
{

// Shared style for the live viewer and exported frames (OpenCV BGR order).
constexpr bool kShowDynamicMaskOverlay = true;
constexpr double kDynamicMaskOverlayAlpha = 0.25;
const cv::Scalar kDynamicMaskOverlayColor(160, 160, 255);

} // namespace ORB_SLAM3

#endif // VISUALIZATION_CONFIG_H
