/**
 * IDynamicFilter.h
 *
 * Abstract interface for dynamic object detection / filtering.
 * Decouples Tracking from the concrete SAM2Detector implementation.
 *
 * Implementations:
 *   - SAM2Detector  : YOLO + SAM2 segmentation pipeline
 *   - (future)      : Pure optical-flow-only detector, learned detector, etc.
 */

#ifndef IDYNAMIC_FILTER_H
#define IDYNAMIC_FILTER_H

#include <opencv2/core/core.hpp>
#include "Frame.h"

namespace ORB_SLAM3 {

class IDynamicFilter
{
public:
    virtual ~IDynamicFilter() = default;

    /**
     * Compute a dynamic-object mask for the current frame (synchronous).
     *
     * @param curr_img   Current RGB/gray image
     * @param prev_img   Previous RGB/gray image (for optical-flow path)
     * @param curr_frame Current Frame (provides keypoints, pose)
     * @param prev_frame Previous Frame
     * @return           CV_8UC1 mask: 255 = dynamic region, 0 = static region.
     *                   Returns empty Mat if detection is suppressed this frame.
     */
    virtual cv::Mat GetDynamicMask(const cv::Mat& curr_img,
                                   const cv::Mat& prev_img,
                                   const Frame&   curr_frame,
                                   const Frame&   prev_frame) = 0;

    /**
     * Submit a frame for asynchronous GPU processing and return immediately.
     * Default implementation falls back to no-op (synchronous-only detectors
     * can ignore this).
     */
    virtual void SubmitAsync(const cv::Mat& /*image*/) {}

    /**
     * Retrieve the most recently completed async mask (non-blocking).
     * Returns an empty Mat if no result is available yet.
     */
    virtual cv::Mat GetLatestMask() { return cv::Mat(); }

    /** Clear internal state / temporal history. */
    virtual void Clear() = 0;
};

} // namespace ORB_SLAM3

#endif // IDYNAMIC_FILTER_H
