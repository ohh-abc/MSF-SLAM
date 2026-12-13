#ifndef SAM2DETECTOR_H
#define SAM2DETECTOR_H

#include <opencv2/opencv.hpp>
#include <vector>
#include <map>
#include <string>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include "SAM2.hpp"
#include "YoloDetect.h"
#include "OpticalFlowDetector.h"
#include "IDynamicFilter.h"
#include "Frame.h"

namespace ORB_SLAM3
{

class SAM2Detector : public IDynamicFilter
{
public:
    SAM2Detector(const std::string& yolo_model_path, 
                 const std::string& sam_encoder_path,
                 const std::string& sam_decoder_path,
                 const InferenceConfig& inference_config = {},
                 bool async_mode = false,
                 bool load_models = true);
    
    ~SAM2Detector();
    
    // ── IDynamicFilter interface (overrides) ─────────────────────────────────
    // Runs full YOLO+SAM2+OpticalFlow pipeline and returns the merged mask.
    cv::Mat GetDynamicMask(const cv::Mat& curr_img,
                           const cv::Mat& prev_img,
                           const Frame&   curr_frame,
                           const Frame&   prev_frame) override;

    // Async submit (GPU worker thread)
    void SubmitAsync(const cv::Mat& image) override { SubmitFrameAsync(image); }
    cv::Mat GetLatestMask() override { return GetLatestDynamicMask(); }
    void Clear() override;

    // ── Extended API (SAM2-specific) ──────────────────────────────────────────
    // 设置输入图像并进行检测（同步版本）
    bool DetectAndSegment(const cv::Mat& image);
    
    // 异步提交图像（GPU线程处理，CPU立即返回）
    void SubmitFrameAsync(const cv::Mat& image);

    // 获取最新的GPU处理结果
    cv::Mat GetLatestDynamicMask();

    // 旧版光流+SAM2联合接口（保留用于过渡）
    bool DetectAndSegmentWithOpticalFlow(const Frame& curr_frame, const Frame& prev_frame);
    bool DetectAndSegmentWithOpticalFlow(const cv::Mat& curr_img,
                                         const cv::Mat& prev_img,
                                         const Frame& curr_frame,
                                         const Frame& prev_frame);

    // ── Configuration setters ────────────────────────────────────────────────
    void SetSAM2Interval(int interval)           { mSAM2Interval = interval; }
    void SetMaxMaskCoverage(float max_coverage)  { mMaxMaskCoverage = max_coverage; }
    void EnableOpticalFlow(bool enable)          { mbEnableOpticalFlow = enable; }
    void SetMorphologyEnabled(bool enable)       { mbMorphology = enable; }
    void SetOpticalFlowParams(float deviation_threshold, int min_cluster_size, int temporal_window);

    struct BoxRecord {
        std::string class_name;
        cv::Rect box;
        float score = 0.f;
        int track_id = -1;
    };

    // ── Accessors ────────────────────────────────────────────────────────────
    // Bring the 4-argument IDynamicFilter::GetDynamicMask into scope
    using IDynamicFilter::GetDynamicMask;

    OpticalFlowDetector* GetOpticalFlowDetector() const             { return mpOpticalFlowDetector; }
    /** Returns the last computed dynamic mask (set after DetectAndSegment). */
    cv::Mat              GetDynamicMask()         const             { return mDynamicMask; }
    cv::Mat              GetCurrentDynamicMask()  const             { return mDynamicMask; }
    cv::Mat              GetRawMask()             const             { return mRawMask; }
    bool                 SemanticEnabled()        const             { return mbSemantic; }
    bool                 MorphologyEnabled()      const             { return mbMorphology; }
    bool                 PacLkEnabled()           const             { return mbEnableOpticalFlow; }
    bool                 RefreshedThisFrame()     const             { return mbRefreshedThisFrame; }
    bool                 CoverageRejected()       const             { return mbCoverageRejected; }
    void                 NoteMaskSourceTimestamp(const std::string& ts) { mMaskSourceTs = ts; }
    const std::string&   MaskSourceTimestamp()    const             { return mMaskSourceTs; }
    const std::vector<BoxRecord>& BoxRecords()    const             { return mBoxRecords; }
    std::map<std::string, std::vector<cv::Mat>>    GetSegmentationMasks() const { return mmSegmentMasks; }
    std::map<std::string, std::vector<cv::Rect2i>> GetDetectionBoxes()    const { return mmDetectMap; }

private:
    // YOLO 检测器
    YoloDetection* mpYoloDetector;
    
    // SAM2 分割器
    SAM2* mpSAM2;
    
    // 光流检测器（新增）
    OpticalFlowDetector* mpOpticalFlowDetector;
    
    // 光流检测开关
    bool mbEnableOpticalFlow;

    // 语义分支与形态学细化。默认开启，保持原有判决。
    bool mbSemantic;
    bool mbMorphology;
    bool mbRefreshedThisFrame;
    bool mbCoverageRejected;
    std::string mMaskSourceTs;
    cv::Mat mRawMask;
    cv::Mat mCachedRawMask;
    std::vector<BoxRecord> mBoxRecords;
    
    // 合并的动态物体掩码
    cv::Mat mDynamicMask;
    
    // 每个类别的分割掩码
    std::map<std::string, std::vector<cv::Mat>> mmSegmentMasks;
    
    // 检测框
    std::map<std::string, std::vector<cv::Rect2i>> mmDetectMap;
    
    // SAM2运行间隔（每N帧运行一次，默认5帧）
    int mSAM2Interval;
    
    // 最大允许的掩膜覆盖率（百分比）
    float mMaxMaskCoverage;
    
    // 当前帧计数
    int mFrameCount;
    
    // 掩膜缓存（用于非SAM2帧）
    cv::Mat mCachedMask;
    bool mbHasCachedMask;
    
    // === SAM2记忆机制（时序平滑）===
    struct TrackedObject {
        cv::Rect last_box;          // 上一帧的box
        cv::Mat last_mask;           // 上一帧的mask
        int track_id;                // 跟踪ID
        int lost_frames;             // 丢失帧数
        std::string class_name;      // 类别名称
    };
    std::vector<TrackedObject> mTrackedObjects;  // 当前跟踪的目标
    int mNextTrackID;                             // 下一个跟踪ID
    
    // 目标匹配和跟踪
    int MatchOrCreateTrack(const cv::Rect& box, const std::string& class_name);
    void UpdateTrackedObject(int track_id, const cv::Rect& box, const cv::Mat& mask);
    void CleanLostTracks();  // 清理丢失的跟踪目标
    cv::Mat BlendMaskWithHistory(const cv::Mat& current_mask, const cv::Mat& history_mask, float alpha = 0.3f);
    
    // === 光流掩膜融合策略 ===
    cv::Mat FuseDynamicMasks(const cv::Mat& yolo_sam_mask, const cv::Mat& optical_flow_mask);
    
    // === 异步GPU并行处理相关 ===
    bool mbAsyncMode;
    std::atomic<bool> mbStopRequested;
    std::thread mGPUThread;
    
    // 双缓冲：输入队列
    cv::Mat mAsyncInputImage;
    std::mutex mInputMutex;
    std::condition_variable mInputCV;
    bool mbNewFrameAvailable;
    
    // 双缓冲：输出队列
    cv::Mat mAsyncOutputMask;
    std::mutex mOutputMutex;
    
    // GPU后台线程函数
    void GPUThreadFunc();
};

} // namespace ORB_SLAM3

#endif // SAM2DETECTOR_H
