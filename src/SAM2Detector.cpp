#include "SAM2Detector.h"
#include <iostream>
#include <algorithm>
#include <chrono>
#include <cmath>

namespace ORB_SLAM3
{

// COCO class names
static std::vector<std::string> COCO_CLASSES = {
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard",
    "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush"
};

// Dynamic object classes
// 当前只检测人（针对Bonn数据集的person tracking场景）
static std::vector<std::string> DYNAMIC_CLASSES = {
    "person"
    // 其他动态物体暂时注释（可根据场景需要启用）
    // "bicycle", "car", "motorcycle", "bus", "train", "truck", "boat", 
    // "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe",
    // "backpack", "umbrella", "handbag", "suitcase", "frisbee", "sports ball", 
    // "chair", "couch", "potted plant", "dining table"
};

SAM2Detector::SAM2Detector(const std::string& yolo_model_path, 
                           const std::string& sam_encoder_path,
                           const std::string& sam_decoder_path,
                           bool use_gpu,
                           bool async_mode)
    : mSAM2Interval(5), mFrameCount(0), mbHasCachedMask(false),
      mbAsyncMode(async_mode), mbStopRequested(false), mbNewFrameAvailable(false),
      mNextTrackID(0),  // 初始化跟踪ID
      mbEnableOpticalFlow(true),  // 默认启用光流检测
      mMaxMaskCoverage(85.0f)  // 提高默认最大掩膜覆盖率到85%（Bonn数据集人体占比大）
{
    // 初始化 YOLO 检测器 (ONNX Runtime)
    mpYoloDetector = new YoloDetection(yolo_model_path, use_gpu, COCO_CLASSES);
    
    // 初始化 SAM2 分割器
    try {
        mpSAM2 = new SAM2(sam_encoder_path, sam_decoder_path, use_gpu);
    } catch (const std::exception& e) {
        std::cerr << "Failed to initialize SAM2: " << e.what() << std::endl;
        mpSAM2 = nullptr;
    }
    
    // 初始化光流检测器
    mpOpticalFlowDetector = new OpticalFlowDetector();
    
    // 启动异步GPU线程
    if (mbAsyncMode) {
        mGPUThread = std::thread(&SAM2Detector::GPUThreadFunc, this);
    }
}

SAM2Detector::~SAM2Detector()
{
    // 停止异步GPU线程（优雅退出）
    if (mbAsyncMode && mGPUThread.joinable()) {
        mbStopRequested = true;
        {
            std::lock_guard<std::mutex> lock(mInputMutex);
            mbNewFrameAvailable = false;
        }
        mInputCV.notify_all();
        
        // 等待GPU线程退出，最多等待2秒
        auto start = std::chrono::steady_clock::now();
        while (mGPUThread.joinable()) {
            auto now = std::chrono::steady_clock::now();
            auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(now - start).count();
            if (elapsed > 2000) {
                std::cerr << "警告: GPU线程2秒内未退出，强制detach" << std::endl;
                mGPUThread.detach();
                break;
            }
            if (mGPUThread.joinable()) {
                mGPUThread.join();
            }
        }
        // GPU thread stopped
    }
    
    if (mpYoloDetector)
        delete mpYoloDetector;
    if (mpSAM2)
        delete mpSAM2;
    if (mpOpticalFlowDetector)
        delete mpOpticalFlowDetector;
}

bool SAM2Detector::DetectAndSegment(const cv::Mat& image)
{
    if (!mpYoloDetector || !mpSAM2) {
        std::cerr << "Detector not initialized!" << std::endl;
        return false;
    }
    
    // 帧计数
    mFrameCount++;
    bool should_run_detection = (mSAM2Interval == 0) || (mFrameCount % mSAM2Interval == 0);
    
    // 如果不需要运行检测，直接复用缓存
    if (!should_run_detection && mbHasCachedMask) {
        mDynamicMask = mCachedMask.clone();
        return true;
    }
    
    // 清除上一帧的结果
    Clear();
    
    // 确保图像是彩色 BGR 格式
    cv::Mat image_bgr;
    if (image.channels() == 1) {
        cv::cvtColor(image, image_bgr, cv::COLOR_GRAY2BGR);
    } else if (image.channels() == 4) {
        cv::cvtColor(image, image_bgr, cv::COLOR_BGRA2BGR);
    } else {
        image_bgr = image.clone();
    }
    
    // YOLO检测（ONNX Runtime会自动创建副本）
    // 降低置信度阈值以减少漏检 (0.25f -> 0.15f)
    auto detections = mpYoloDetector->detect(image_bgr, 0.15f, 0.45f);
    
    // Detection results available in detections vector
    
    if (detections.empty()) {
        mDynamicMask = cv::Mat::zeros(image_bgr.size(), CV_8U);
        return true;
    }
    
    // 筛选动态物体（只保留person，过滤其他所有类别）
    std::vector<Detection> dynamic_detections;
    for (const auto& d : detections) {
        std::string class_name = COCO_CLASSES[d.class_id];
        // 只保留person类别的检测结果
        if (class_name == "person") {
            dynamic_detections.push_back(d);
            mmDetectMap[class_name].push_back(d.box);
        }
    }
    
    if (dynamic_detections.empty()) {
        mDynamicMask = cv::Mat::zeros(image_bgr.size(), CV_8U);
        return true;
    }
    
    // 创建空的总掩码
    mDynamicMask = cv::Mat::zeros(image_bgr.size(), CV_8U);
    
    // 运行SAM2分割
    if (!mpSAM2->setImage(image_bgr)) {
        std::cerr << "SAM2 setImage failed!" << std::endl;
        return false;
    }
    
    // 标记所有跟踪目标为"丢失"状态（后续匹配到的会重置）
    for (auto& track : mTrackedObjects) {
        track.lost_frames++;
    }
    
    for (const auto& d : dynamic_detections) {
        std::string class_name = COCO_CLASSES[d.class_id];
        cv::Rect valid_box = d.box & cv::Rect(0, 0, image_bgr.cols, image_bgr.rows);
                
                if (valid_box.width < 5 || valid_box.height < 5) {
                    continue;
                }
                
        // 🎯 记忆跟踪：匹配或创建跟踪目标
        int track_id = MatchOrCreateTrack(valid_box, class_name);
        
        // 获取历史mask（如果存在）
        cv::Mat history_mask;
        for (const auto& track : mTrackedObjects) {
            if (track.track_id == track_id && !track.last_mask.empty()) {
                history_mask = track.last_mask;
                break;
            }
        }
        
        try {
            // 获取二值掩膜
            cv::Mat mask = mpSAM2->predict(valid_box);
            
            if (!mask.empty()) {
                // ===== 🔧 智能掩膜对齐检测 =====
                // 检查掩膜与YOLO bbox的对齐情况
                cv::Rect mask_bbox = cv::boundingRect(mask);
                
                // 计算掩膜bbox与YOLO bbox的IoU
                int intersection_x1 = std::max(mask_bbox.x, valid_box.x);
                int intersection_y1 = std::max(mask_bbox.y, valid_box.y);
                int intersection_x2 = std::min(mask_bbox.x + mask_bbox.width, valid_box.x + valid_box.width);
                int intersection_y2 = std::min(mask_bbox.y + mask_bbox.height, valid_box.y + valid_box.height);
                
                int intersection_area = std::max(0, intersection_x2 - intersection_x1) * 
                                       std::max(0, intersection_y2 - intersection_y1);
                int union_area = mask_bbox.area() + valid_box.area() - intersection_area;
                float iou = (union_area > 0) ? (float)intersection_area / union_area : 0.0f;
                
                // Low IoU alignment check (silent)
                
                // ===== 保存SAM2原始分割结果（用于调试）=====
                static int save_frame_id = 0;
                static bool save_enabled = false;  // 禁用调试保存
                if (save_enabled) {
                    // 创建保存目录
                    static bool dir_created = false;
                    if (!dir_created) {
                        system("mkdir -p sam2_debug_masks");
                        dir_created = true;
                    }
                    
                    // 保存原始掩膜（白色区域为分割结果）
                    std::string mask_filename = "sam2_debug_masks/frame_" + std::to_string(save_frame_id) + "_raw_mask.png";
//                     // cv::imwrite(mask_filename, mask);
                    
                    // 保存掩膜叠加在原图上的可视化结果
                    cv::Mat vis_overlay = image_bgr.clone();
                    cv::Mat mask_colored;
                    cv::cvtColor(mask, mask_colored, cv::COLOR_GRAY2BGR);
                    mask_colored.setTo(cv::Scalar(0, 0, 255), mask);  // 红色
                    cv::addWeighted(vis_overlay, 0.7, mask_colored, 0.3, 0, vis_overlay);
                    // 绘制YOLO检测框（蓝色）
                    cv::rectangle(vis_overlay, valid_box, cv::Scalar(255, 0, 0), 2);
                    // 绘制SAM2掩膜bbox（绿色）
                    cv::rectangle(vis_overlay, mask_bbox, cv::Scalar(0, 255, 0), 2);
                    // 添加IoU信息
                    cv::putText(vis_overlay, "IoU: " + std::to_string(iou).substr(0,5), 
                               cv::Point(10, 30), cv::FONT_HERSHEY_SIMPLEX, 1.0, 
                               cv::Scalar(0, 255, 0), 2);
                    
                    std::string overlay_filename = "sam2_debug_masks/frame_" + std::to_string(save_frame_id) + "_overlay.png";
//                     // cv::imwrite(overlay_filename, vis_overlay);
                    
                    // Debug save info suppressed
                    
                    save_frame_id++;
                }
                // ===== 保存结束 =====
                
                // 🔧 根本修复：移除上下分割平移的临时方案
                // YOLO和SAM2坐标系已对齐（都基于原图640x480），无需手动偏移
                
                // 形态学处理：增强边缘膨胀（覆盖动态物体边界的ORB特征点）
                // ORB特征点的PATCH_SIZE=31，需要足够的膨胀确保边界处的特征点被过滤
                cv::Mat dilated;
                // 先用较大的核膨胀以覆盖边缘不确定区域
                cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(11, 11));
                cv::dilate(mask, dilated, kernel);
                
                // 🎯 记忆融合：与历史mask混合，提高时序稳定性
                cv::Mat final_mask;
                if (!history_mask.empty()) {
                    final_mask = BlendMaskWithHistory(dilated, history_mask, 0.3f);
                } else {
                    final_mask = dilated.clone();
                }
                
                // 更新跟踪目标的历史信息
                UpdateTrackedObject(track_id, valid_box, final_mask);
                
                // 保存分割掩码
                mmSegmentMasks[class_name].push_back(final_mask.clone());
                
                // 合并到总掩码中
                cv::bitwise_or(mDynamicMask, final_mask, mDynamicMask);
            }
        } catch (const std::exception& e) {
            std::cerr << "[SAM2] Segmentation error: " << e.what() << std::endl;
        }
    }
    
    // 清理丢失超过5帧的跟踪目标
    CleanLostTracks();
    
    // 检查掩膜覆盖率，如果过高则丢弃
    if (!mDynamicMask.empty()) {
        int totalPixels = mDynamicMask.rows * mDynamicMask.cols;
        int dynamicPixels = cv::countNonZero(mDynamicMask);
        float coverage = (float)dynamicPixels / totalPixels * 100.0f;
        
        if (coverage > mMaxMaskCoverage) {
            mDynamicMask = cv::Mat::zeros(mDynamicMask.size(), CV_8U);
            mbHasCachedMask = false;
            return true;
        }
    }
    
    mbHasCachedMask = true;
    mCachedMask = mDynamicMask.clone();
    
    return true;
}

// IDynamicFilter interface implementation
cv::Mat SAM2Detector::GetDynamicMask(const cv::Mat& curr_img,
                                      const cv::Mat& prev_img,
                                      const Frame&   curr_frame,
                                      const Frame&   prev_frame)
{
    DetectAndSegment(curr_img);
    if (mbEnableOpticalFlow && mpOpticalFlowDetector && !prev_img.empty()) {
        DetectAndSegmentWithOpticalFlow(curr_img, prev_img, curr_frame, prev_frame);
    }
    return mDynamicMask.empty() ? cv::Mat() : mDynamicMask.clone();
}

void SAM2Detector::Clear()
{
    mmDetectMap.clear();
    mmSegmentMasks.clear();
    mDynamicMask = cv::Mat();
}

// ========== 异步GPU并行处理 ==========

void SAM2Detector::SubmitFrameAsync(const cv::Mat& image)
{
    if (!mbAsyncMode) {
        std::cerr << "警告: 未启用异步模式，SubmitFrameAsync()无效" << std::endl;
        return;
    }
    
    // 将新帧放入输入队列（非阻塞）
    {
        std::lock_guard<std::mutex> lock(mInputMutex);
        mAsyncInputImage = image.clone();
        mbNewFrameAvailable = true;
    }
    mInputCV.notify_one();  // 唤醒GPU线程
}

cv::Mat SAM2Detector::GetLatestDynamicMask()
{
    if (!mbAsyncMode) {
        return mDynamicMask;  // 同步模式，直接返回
    }
    
    // 从输出队列获取最新掩膜（非阻塞）
    std::lock_guard<std::mutex> lock(mOutputMutex);
    return mAsyncOutputMask.clone();
}

void SAM2Detector::GPUThreadFunc()
{
    // GPU thread started
    
    while (!mbStopRequested) {
        cv::Mat input_image;
        
        // 等待新帧到来
        {
            std::unique_lock<std::mutex> lock(mInputMutex);
            mInputCV.wait(lock, [this]() { 
                return mbNewFrameAvailable || mbStopRequested; 
            });
            
            if (mbStopRequested) break;
            
            if (mbNewFrameAvailable) {
                input_image = mAsyncInputImage.clone();
                mbNewFrameAvailable = false;
            }
        }
        
        // GPU推理（YOLO + SAM2）
        if (!input_image.empty()) {
            auto t_start = std::chrono::steady_clock::now();
            
            bool success = DetectAndSegment(input_image);
            
            auto t_end = std::chrono::steady_clock::now();
            double time_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
            
            if (success) {
                // 将结果放入输出队列
                {
                    std::lock_guard<std::mutex> lock(mOutputMutex);
                    mAsyncOutputMask = mDynamicMask.clone();
                }
                
                // GPU frame stats suppressed
            }
        }
    }
    
    // GPU thread exited
}

// ========== SAM2记忆机制（时序跟踪） ==========

int SAM2Detector::MatchOrCreateTrack(const cv::Rect& box, const std::string& class_name)
{
    // 寻找最匹配的跟踪目标（基于IoU）
    float best_iou = 0.0f;
    int best_track_id = -1;
    
    for (auto& track : mTrackedObjects) {
        // 只匹配同类别
        if (track.class_name != class_name) continue;
        
        // 计算IoU
        cv::Rect intersection = box & track.last_box;
        cv::Rect union_rect = box | track.last_box;
        float iou = (float)intersection.area() / (float)union_rect.area();
        
        if (iou > best_iou && iou > 0.3f) {  // IoU阈值0.3
            best_iou = iou;
            best_track_id = track.track_id;
        }
    }
    
    // 如果找到匹配，返回track_id
    if (best_track_id >= 0) {
        return best_track_id;
    }
    
    // 否则创建新的跟踪目标
    TrackedObject new_track;
    new_track.track_id = mNextTrackID++;
    new_track.last_box = box;
    new_track.lost_frames = 0;
    new_track.class_name = class_name;
    mTrackedObjects.push_back(new_track);
    
    return new_track.track_id;
}

void SAM2Detector::UpdateTrackedObject(int track_id, const cv::Rect& box, const cv::Mat& mask)
{
    for (auto& track : mTrackedObjects) {
        if (track.track_id == track_id) {
            track.last_box = box;
            track.last_mask = mask.clone();
            track.lost_frames = 0;
            return;
        }
    }
}

void SAM2Detector::CleanLostTracks()
{
    // 移除丢失超过5帧的目标
    mTrackedObjects.erase(
        std::remove_if(mTrackedObjects.begin(), mTrackedObjects.end(),
            [](const TrackedObject& track) { return track.lost_frames > 5; }),
        mTrackedObjects.end()
    );
    
    // 所有未更新的目标丢失帧数+1
    for (auto& track : mTrackedObjects) {
        track.lost_frames++;
    }
}

cv::Mat SAM2Detector::BlendMaskWithHistory(const cv::Mat& current_mask, const cv::Mat& history_mask, float alpha)
{
    if (history_mask.empty() || history_mask.size() != current_mask.size()) {
        return current_mask.clone();
    }
    
    // 时序平滑：当前帧70% + 历史帧30%
    cv::Mat blended;
    cv::addWeighted(current_mask, 1.0f - alpha, history_mask, alpha, 0.0, blended);
    
    // 二值化
    cv::threshold(blended, blended, 127, 255, cv::THRESH_BINARY);
    
    return blended;
}

// ========== 光流检测相关函数 ==========

void SAM2Detector::SetOpticalFlowParams(float deviation_threshold, int min_cluster_size, int temporal_window)
{
    if (mpOpticalFlowDetector) {
        mpOpticalFlowDetector->SetDeviationThreshold(deviation_threshold);
        mpOpticalFlowDetector->SetMinClusterSize(min_cluster_size);
        mpOpticalFlowDetector->SetTemporalWindow(temporal_window);
    }
}

bool SAM2Detector::DetectAndSegmentWithOpticalFlow(const Frame& curr_frame, const Frame& prev_frame)
{
    // 注意：这个函数现在只做光流补充检测
    // YOLO+SAM2的基础检测应该在Frame创建前已经完成
    
    if (!mpOpticalFlowDetector) {
        return false;
    }
    
    // 这个函数不应该被调用，因为我们需要原始图像
    // 实际调用应该在Tracking.cc中，那里有访问原始图像的权限
    std::cerr << "[SAM2Detector] 警告: DetectAndSegmentWithOpticalFlow(Frame, Frame) 已废弃!" << std::endl;
    std::cerr << "  请使用 DetectAndSegmentWithOpticalFlow(cv::Mat, cv::Mat, Frame, Frame)" << std::endl;
    return false;
}

bool SAM2Detector::DetectAndSegmentWithOpticalFlow(const cv::Mat& curr_img, 
                                                    const cv::Mat& prev_img,
                                                    const Frame& curr_frame, 
                                                    const Frame& prev_frame)
{
    if (!mbEnableOpticalFlow || !mpOpticalFlowDetector) {
        return false;
    }
    
    // ========== 🔧 修复: 重新启用LK光流法融合 ==========
    // 光流法包含4项核心改进，可以显著提升动态检测准确性
    
    if (!prev_img.empty() && !curr_img.empty()) {
        cv::Mat yolo_sam_mask = mDynamicMask.clone();
        
        // 运行改进的LK光流检测
        cv::Mat optical_flow_mask = mpOpticalFlowDetector->DetectDynamicRegions(
            curr_img, prev_img, curr_frame, prev_frame, yolo_sam_mask);
        
        int optical_pixels = cv::countNonZero(optical_flow_mask);
        
        // OpticalFlow stats suppressed
        
        // 融合YOLO+SAM2和光流检测的掩膜
        if (optical_pixels > 0) {
            cv::Mat fused_mask = FuseDynamicMasks(yolo_sam_mask, optical_flow_mask);
            
            // 安全检查：如果融合后掩膜覆盖率超过阈值，只使用YOLO+SAM2结果
            int total_pixels = fused_mask.rows * fused_mask.cols;
            int fused_pixels = cv::countNonZero(fused_mask);
            float coverage = 100.0f * fused_pixels / total_pixels;
            
            if (coverage < mMaxMaskCoverage) {
                mDynamicMask = fused_mask;
            }
        }
    }
    
    return true;
}

cv::Mat SAM2Detector::FuseDynamicMasks(const cv::Mat& yolo_sam_mask, const cv::Mat& optical_flow_mask)
{
    // 策略：分级融合（平衡准确性和召回率）
    
    cv::Mat final_mask = cv::Mat::zeros(yolo_sam_mask.size(), CV_8UC1);
    
    // 1. YOLO+SAM2掩膜：高置信度，适度扩展边缘
    cv::Mat kernel_expand = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(3, 3));
    cv::Mat expanded_yolo;
    cv::dilate(yolo_sam_mask, expanded_yolo, kernel_expand);  // 扩展3像素（适度）
    final_mask |= expanded_yolo;
    
    // 2. 光流掩膜：需要过滤
    if (cv::countNonZero(optical_flow_mask) == 0) {
        // 光流没有检测到任何动态，直接返回YOLO结果
        return final_mask;
    }
    
    cv::Mat filtered_optical_flow = optical_flow_mask.clone();
    
    // 2.1 去除与YOLO重叠的部分（避免重复）
    filtered_optical_flow &= ~yolo_sam_mask;
    
    if (cv::countNonZero(filtered_optical_flow) == 0) {
        // 光流检测的都被YOLO覆盖了，没有新增
        return final_mask;
    }
    
    // 2.2 连通域分析
    cv::Mat labels, stats, centroids;
    int n_components = cv::connectedComponentsWithStats(
        filtered_optical_flow, labels, stats, centroids, 8, CV_32S);
    
    // 2.3 过滤小区域（噪声）
    for (int i = 1; i < n_components; i++) {
        int area = stats.at<int>(i, cv::CC_STAT_AREA);
        
        if (area < 500) {  // 小于500像素的区域认为是噪声
            filtered_optical_flow.setTo(0, labels == i);
        } else {
            // 大于阈值的区域保留，添加到最终掩膜
            final_mask.setTo(255, labels == i);
        }
    }
    
    // 3. 形态学闭操作（填补空洞）
    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(7, 7));
    cv::morphologyEx(final_mask, final_mask, cv::MORPH_CLOSE, kernel);
    
    // 统计信息
    int yolo_pixels = cv::countNonZero(yolo_sam_mask);
    int optical_pixels = cv::countNonZero(optical_flow_mask);
    int final_pixels = cv::countNonZero(final_mask);
    int added_pixels = final_pixels - yolo_pixels;
    
    // MaskFusion stats suppressed
    
    return final_mask;
}

} // namespace ORB_SLAM3
