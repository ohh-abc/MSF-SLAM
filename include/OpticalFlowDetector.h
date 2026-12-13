/**
 * OpticalFlowDetector.h
 * 
 * LK光流法动态目标检测器
 * 用于检测YOLO无法识别的潜在动态目标（如移动的桌子、椅子等）
 * 
 * 核心特性：
 * 1. 复用ORB-SLAM3特征点（无需重复提取）
 * 2. 利用SLAM位姿补偿相机运动（高精度）
 * 3. 多层噪声过滤（空间+时序+几何）
 * 4. 选择性特征跟踪（只跟踪可疑点）
 */

#ifndef OPTICAL_FLOW_DETECTOR_H
#define OPTICAL_FLOW_DETECTOR_H

#include <opencv2/opencv.hpp>
#include <opencv2/video/tracking.hpp>
#include <vector>
#include <deque>
#include <string>
#include "Frame.h"

namespace ORB_SLAM3
{

class OpticalFlowDetector
{
public:
    /**
     * 构造函数
     */
    OpticalFlowDetector();
    
    /**
     * 主要接口：检测动态区域
     * @param curr_img 当前帧灰度图像
     * @param prev_img 上一帧灰度图像
     * @param curr_frame 当前帧（Frame对象，包含ORB特征点和位姿）
     * @param prev_frame 上一帧
     * @param yolo_mask YOLO+SAM2掩膜（用于选择性跟踪）
     * @return 动态区域掩膜（CV_8UC1）
     */
    cv::Mat DetectDynamicRegions(const cv::Mat& curr_img,
                                  const cv::Mat& prev_img,
                                  const Frame& curr_frame, 
                                  const Frame& prev_frame,
                                  const cv::Mat& yolo_mask);
    
    /**
     * 【新增】直接过滤特征点（不生成掩膜）
     * 用于对YOLO+SAM2未剔除的残留动态特征点进行二次过滤
     * @param curr_img 当前帧灰度图像
     * @param prev_img 上一帧灰度图像
     * @param curr_frame 当前帧（Frame对象，包含ORB特征点和位姿）
     * @param prev_frame 上一帧
     * @param yolo_mask YOLO+SAM2掩膜（用于选择性跟踪）
     * @return 被标记为动态点的特征点索引列表
     */
    std::vector<int> FilterDynamicFeaturePoints(const cv::Mat& curr_img,
                                                 const cv::Mat& prev_img,
                                                 Frame& curr_frame, 
                                                 const Frame& prev_frame,
                                                 const cv::Mat& yolo_mask);
    
    /**
     * 设置参数
     */
    void SetDeviationThreshold(float threshold) { mDeviationThreshold = threshold; }
    void SetMinClusterSize(int size) { mMinClusterSize = size; }
    void SetTemporalWindow(int window) { mTemporalWindow = window; }
    
    /**
     * 获取调试信息
     */
    int GetTrackedPointsCount() const { return mTrackedPointsCount; }
    int GetDynamicPointsCount() const { return mDynamicPointsCount; }

    struct FlowObservation {
        int point_id = -1;
        float x = 0.f;
        float y = 0.f;
        float prev_x = -1.f;
        float prev_y = -1.f;
        float back_x = -1.f;
        float back_y = -1.f;
        float fb_error = -1.f;
        float decision_error = -1.f;
        int fwd_ok = 0;
        int back_ok = 0;
        int rejected = 0;
        int pyramid_level = 0;
        std::string reason;
    };

    void EnableFlowLog(bool enable) { mbLogFlow = enable; }
    void EnableGeometricConsistency(bool enable) { mbGeometricConsistency = enable; }
    bool GeometricConsistencyEnabled() const { return mbGeometricConsistency; }
    const std::vector<FlowObservation>& FlowLog() const { return mFlowLog; }
    int LastPyramidLevel() const { return mLastPyramidLevel; }
    
private:
    // ============ 核心算法 ============
    
    /**
     * 从ORB特征中选择性提取需要跟踪的点
     * 策略：重点检测YOLO掩膜边缘区域（关键改进！）
     */
    void SelectiveExtractPoints(const Frame& frame,
                               const cv::Mat& yolo_mask,
                               std::vector<cv::Point2f>& points,
                               std::vector<int>& point_indices);
    
    /**
     * LK光流跟踪（带前后向误差校验）
     * @param prev_img 上一帧灰度图像
     * @param curr_img 当前帧灰度图像
     * @param prev_pts 上一帧特征点
     * @param curr_pts 当前帧跟踪得到的特征点（输出）
     * @param status 跟踪状态（输出，经过前后向校验）
     * @param pyramid_level 金字塔层数（自适应）
     */
    void TrackOpticalFlow(const cv::Mat& prev_img,
                         const cv::Mat& curr_img,
                         const std::vector<cv::Point2f>& prev_pts,
                         std::vector<cv::Point2f>& curr_pts,
                         std::vector<uchar>& status,
                         int pyramid_level = -1);
    
    /**
     * 前后向误差校验
     * 原理：计算 t 帧点 Pt 到 t+1 帧的轨迹 Pt+1（前向光流）
     *       反过来，计算 t+1 帧点 Pt+1 回到 t 帧的位置 P't（后向光流）
     *       计算距离 d = ||Pt - P't||，如果 d 大于阈值，说明光流跟踪不可靠
     * @param prev_img 上一帧灰度图像
     * @param curr_img 当前帧灰度图像
     * @param prev_pts 上一帧特征点（原始）
     * @param curr_pts 当前帧跟踪得到的特征点
     * @param status 跟踪状态（输入输出，不可靠的点会被标记为0）
     * @param pyramid_level 金字塔层数
     */
    void ForwardBackwardCheck(const cv::Mat& prev_img,
                              const cv::Mat& curr_img,
                              const std::vector<cv::Point2f>& prev_pts,
                              const std::vector<cv::Point2f>& curr_pts,
                              std::vector<uchar>& status,
                              int pyramid_level);
    
    /**
     * 自适应金字塔层数策略
     * 基于检测模块得到的跨帧目标位移作为运动速度估计量v
     * 依据速度阈值集合{v1,v2,v3}动态调节金字塔层数L∈[Lmin,Lmax]
     * @param yolo_mask YOLO掩膜（用于分析动态物体速度）
     * @return 推荐的金字塔层数
     */
    int AdaptivePyramidLevel(const cv::Mat& yolo_mask);
    
    /**
     * 运动一致性约束 (公式11)
     * 基于刚体局部一致性假设，对每个候选点计算K=5邻域点的平均光流f̄_i
     * 计算一致性误差: e_MC^i = ||f_i - f̄_i||_2
     * 当误差超过阈值τ_MC=2.0时，该点被视为运动离群点并剔除
     * @param prev_pts 上一帧特征点
     * @param curr_pts 当前帧特征点
     * @param status 跟踪状态（输入输出）
     * @param threshold 运动一致性阈值τ_MC（像素），默认2.0
     */
    void MotionConsistencyCheck(const std::vector<cv::Point2f>& prev_pts,
                                const std::vector<cv::Point2f>& curr_pts,
                                std::vector<uchar>& status,
                                float threshold = 2.0f);
    
    /**
     * 时序光流预测机制 (公式9)
     * 系统在每个跟踪点维持长度为H=3的光流滑动窗口
     * 通过对历史光流矢量进行线性外推估计平均速度v_i
     * 预测模型: p_{t+1}^i = p_t^i + α * v_i
     * 其中α为预测增益系数
     * @param prev_pts 上一帧特征点
     * @return 预测的当前帧初始位置
     */
    std::vector<cv::Point2f> PredictInitialPoints(const std::vector<cv::Point2f>& prev_pts);
    
    /**
     * 更新光流历史（用于时序平滑）
     * @param prev_pts 上一帧特征点
     * @param curr_pts 当前帧特征点
     * @param status 跟踪状态
     */
    void UpdateFlowHistory(const std::vector<cv::Point2f>& prev_pts,
                           const std::vector<cv::Point2f>& curr_pts,
                           const std::vector<uchar>& status);
    
    /**
     * 利用SLAM位姿分析运动（核心算法）
     * 计算每个点的"期望位置"，与光流跟踪位置对比
     */
    cv::Mat AnalyzeMotionWithSLAM(const Frame& curr_frame,
                                   const Frame& prev_frame,
                                   const std::vector<cv::Point2f>& prev_pts,
                                   const std::vector<cv::Point2f>& curr_pts,
                                   const std::vector<uchar>& status,
                                   const std::vector<int>& point_indices);
    
    /**
     * 空间聚类过滤（去除孤立点噪声）
     */
    cv::Mat SpatialClusterFilter(const cv::Mat& motion_mask);
    
    /**
     * 时序一致性过滤（需要连续多帧）
     */
    cv::Mat TemporalConsistencyFilter(const cv::Mat& motion_mask);
    
    /**
     * 更新运动历史
     */
    void UpdateMotionHistory(const cv::Mat& motion_mask);
    
    // ============ 辅助函数 ============
    
    /**
     * 计算3D点投影到当前帧的期望位置
     */
    cv::Point2f ProjectPoint(const Eigen::Vector3f& P3D_world,
                            const Frame& frame);
    
    /**
     * 计算两点距离
     */
    float Distance(const cv::Point2f& p1, const cv::Point2f& p2) {
        float dx = p1.x - p2.x;
        float dy = p1.y - p2.y;
        return std::sqrt(dx * dx + dy * dy);
    }
    
    /**
     * 检查点是否在图像范围内
     */
    bool IsInImage(const cv::Point2f& pt, const cv::Size& img_size) {
        return pt.x >= 0 && pt.x < img_size.width && 
               pt.y >= 0 && pt.y < img_size.height;
    }
    
private:
    // ============ LK光流参数 ============
    cv::Size mWinSize;              // 搜索窗口大小
    int mMaxLevel;                  // 金字塔层数（基础值）
    int mMinLevel;                  // 金字塔最小层数 L_min
    int mMaxAdaptiveLevel;          // 金字塔最大层数 L_max（自适应上限）
    cv::TermCriteria mCriteria;     // 迭代终止条件
    float mFBErrorThreshold;        // 前后向误差阈值τ_FB（像素），公式10
    
    // ============ 动态检测参数 ============
    float mDeviationThreshold;      // 位姿偏差阈值（像素）
    
    // ============ 速度阈值集合（用于自适应金字塔）============
    cv::Rect mLastYoloBBox;         // 上一帧YOLO检测框
    bool mHasLastBBox;              // 是否有上一帧检测框
    float mEstimatedVelocity;       // 估计的动态物体速度v（像素/帧）
    float mVelocityThreshold1;      // 速度阈值v1（低速/中速边界）
    float mVelocityThreshold2;      // 速度阈值v2（中速/高速边界）
    float mVelocityThreshold3;      // 速度阈值v3（高速/极高速边界）
    int mMinClusterSize;            // 最小聚类尺寸（像素）
    int mTemporalWindow;            // 时序一致性窗口（帧数）
    float mTemporalIoUThreshold;    // 时序IoU阈值
    
    // ============ 历史数据 ============
    std::deque<cv::Mat> mMotionHistory;  // 运动掩膜历史（多帧）
    
    // ============ 时序光流预测相关（公式9）============
    std::deque<std::vector<cv::Point2f>> mFlowHistory;  // 光流滑动窗口，长度H=3
    std::deque<std::vector<cv::Point2f>> mPointHistory; // 特征点位置历史
    int mFlowHistorySize;                               // 光流历史窗口大小H
    float mPredictionGain;                              // 预测增益系数α
    
    // ============ 运动一致性约束相关（公式11）============
    float mMotionConsistencyThreshold;                  // 运动一致性阈值τ_MC
    int mMotionConsistencyNeighbors;                    // 邻域点数量K
    
    // ============ 调试信息 ============
    int mTrackedPointsCount;        // 跟踪的点数
    int mDynamicPointsCount;        // 检测到的动态点数
    bool mbLogFlow = false;
    bool mbGeometricConsistency = true;
    int mLastPyramidLevel = 0;
    std::vector<FlowObservation> mFlowLog;
    
    // ============ 图像尺寸 ============
    cv::Size mImageSize;            // 当前图像尺寸
};

} // namespace ORB_SLAM3

#endif // OPTICAL_FLOW_DETECTOR_H

