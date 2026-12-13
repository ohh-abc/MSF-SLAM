/**
 * OpticalFlowDetector.cpp
 * 
 * 改进的LK光流法动态目标检测器实现
 * 
 * 核心改进：
 * 1. 时序光流预测机制 (公式9): p_{t+1}^i = p_t^i + α * v_i
 * 2. 金字塔层数自适应策略: 基于速度阈值集合{v1,v2,v3}动态调节L∈[Lmin,Lmax]
 * 3. 前后向一致性检验 (公式10): e_FB = ||p_t - (p_t + f_{t→t+1} + f_{t+1→t})||_2, τ_FB=1.0
 * 4. 运动一致性约束 (公式11): e_MC^i = ||f_i - f̄_i||_2, K=5, τ_MC=2.0
 */

#include "OpticalFlowDetector.h"
#include "MapPoint.h"
#include <iostream>
#include <algorithm>

namespace ORB_SLAM3
{

OpticalFlowDetector::OpticalFlowDetector()
    : mWinSize(21, 21)              // 光流搜索窗口
    , mMaxLevel(3)                   // 金字塔基础层数
    , mMinLevel(2)                   // 金字塔最小层数 L_min
    , mMaxAdaptiveLevel(5)           // 金字塔最大层数 L_max
    , mCriteria(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 30, 0.01)
    , mFBErrorThreshold(1.0f)        // 前后向误差阈值 τ_FB = 1.0 像素 (公式10)
    , mDeviationThreshold(2.0f)      // 位姿偏差阈值
    , mMinClusterSize(200)           // 最小聚类尺寸
    , mTemporalWindow(3)             // 时序一致性窗口
    , mTemporalIoUThreshold(0.3f)    // 时序IoU阈值
    , mTrackedPointsCount(0)
    , mDynamicPointsCount(0)
    , mHasLastBBox(false)            // 初始化无上一帧检测框
    , mEstimatedVelocity(0.0f)       // 初始化速度为0
    // ====== 速度阈值集合 {v1, v2, v3} ======
    , mVelocityThreshold1(10.0f)     // v1: 低速/中速边界
    , mVelocityThreshold2(30.0f)     // v2: 中速/高速边界  
    , mVelocityThreshold3(60.0f)     // v3: 高速/极高速边界
    // ====== 时序光流预测参数 (公式9) ======
    , mFlowHistorySize(3)            // 光流滑动窗口长度 H = 3
    , mPredictionGain(1.0f)          // 预测增益系数 α = 1.0
    // ====== 运动一致性约束参数 (公式11) ======
    , mMotionConsistencyThreshold(2.0f)  // 运动一致性阈值 τ_MC = 2.0 像素
    , mMotionConsistencyNeighbors(5)     // 邻域点数量 K = 5
{
    // OpticalFlowDetector initialized with 4 improvements
}

cv::Mat OpticalFlowDetector::DetectDynamicRegions(
    const cv::Mat& curr_img,
    const cv::Mat& prev_img,
    const Frame& curr_frame, 
    const Frame& prev_frame,
    const cv::Mat& yolo_mask)
{
    // 初始化
    cv::Mat motion_mask = cv::Mat::zeros(yolo_mask.size(), CV_8UC1);
    mImageSize = yolo_mask.size();
    
    // 检查位姿是否有效
    if (!curr_frame.HasPose() || !prev_frame.HasPose()) {
        // Frame pose invalid, skip detection
        return motion_mask;
    }
    
    // 检查图像是否可用
    if (curr_img.empty() || prev_img.empty()) {
        // Gray image empty, skip detection
        return motion_mask;
    }
    
    // 1. 选择性提取特征点（复用ORB点）
    std::vector<cv::Point2f> prev_pts, curr_pts;
    std::vector<int> point_indices;
    
    SelectiveExtractPoints(prev_frame, yolo_mask, prev_pts, point_indices);
    
    if (prev_pts.size() < 20) {
        // 点太少，无法可靠检测
        return motion_mask;
    }
    
    mTrackedPointsCount = prev_pts.size();
    
    // 2. 自适应金字塔层数（根据动态物体速度）
    int adaptiveLevel = AdaptivePyramidLevel(yolo_mask);
    
    // 3. LK光流跟踪（带前后向误差校验）
    std::vector<uchar> status;
    TrackOpticalFlow(prev_img, curr_img, 
                    prev_pts, curr_pts, status, adaptiveLevel);
    
    // 4. 利用SLAM位姿分析运动（核心算法）
    motion_mask = AnalyzeMotionWithSLAM(curr_frame, prev_frame, 
                                        prev_pts, curr_pts, status, point_indices);
    
    // 5. 空间聚类过滤（去除孤立噪声）
    motion_mask = SpatialClusterFilter(motion_mask);
    
    // 6. 时序一致性过滤（需要连续多帧）
    motion_mask = TemporalConsistencyFilter(motion_mask);
    
    // 7. 更新历史
    UpdateMotionHistory(motion_mask);
    
    // 统计动态点数
    mDynamicPointsCount = cv::countNonZero(motion_mask);
    
    return motion_mask;
}

void OpticalFlowDetector::SelectiveExtractPoints(
    const Frame& frame,
    const cv::Mat& yolo_mask,
    std::vector<cv::Point2f>& points,
    std::vector<int>& point_indices)
{
    points.clear();
    point_indices.clear();
    
    // 遍历ORB特征点
    for (size_t i = 0; i < frame.mvKeysUn.size(); i++) {
        const cv::KeyPoint& kp = frame.mvKeysUn[i];
        cv::Point2f pt = kp.pt;
        
        // 检查点是否在图像范围内
        if (!IsInImage(pt, yolo_mask.size())) {
            continue;
        }
        
        // 跳过YOLO掩膜区域内的点（已知动态区域）
        if (!yolo_mask.empty() && yolo_mask.at<uchar>(pt) > 0) {
            continue;
        }
        
        // 优先选择非稳定地图点（可能的动态点）
        MapPoint* pMP = frame.mvpMapPoints[i];
        bool is_stable = (pMP && !pMP->isBad() && pMP->Observations() > 5);
        
        if (!is_stable) {
            points.push_back(pt);
            point_indices.push_back(i);
        }
    }
}

void OpticalFlowDetector::TrackOpticalFlow(
    const cv::Mat& prev_img,
    const cv::Mat& curr_img,
    const std::vector<cv::Point2f>& prev_pts,
    std::vector<cv::Point2f>& curr_pts,
    std::vector<uchar>& status,
    int pyramid_level)
{
    if (prev_pts.empty()) {
        return;
    }
    
    // 如果未指定金字塔层数，使用默认值
    int level = (pyramid_level > 0) ? pyramid_level : mMaxLevel;
    
    std::vector<float> err;
    
    // ====== 改进1: 时序光流预测机制 (公式9) ======
    // p_{t+1}^i = p_t^i + α * v_i
    // 系统在每个跟踪点维持长度为H=3的光流滑动窗口
    // 通过对历史光流矢量进行线性外推估计平均速度v_i
    std::vector<cv::Point2f> initial_pts = PredictInitialPoints(prev_pts);
    
    // 检查是否有有效的预测初始位置
    bool use_initial_flow = !initial_pts.empty() && initial_pts.size() == prev_pts.size();
    
    if (use_initial_flow) {
        // 使用预测的初始位置作为起点，为LK迭代提供更优的初始点
        // 使有效搜索区域显著缩小，从而在高速运动场景下显著提升收敛速度与稳定性
        curr_pts = initial_pts;
        cv::calcOpticalFlowPyrLK(
            prev_img, curr_img,
            prev_pts, curr_pts,
            status, err,
            mWinSize,
            level,
            mCriteria,
            cv::OPTFLOW_USE_INITIAL_FLOW,  // 使用初始估计
            0.001  // minEigThreshold
        );
    } else {
        // 没有历史信息，使用标准光流计算
        cv::calcOpticalFlowPyrLK(
            prev_img, curr_img,
            prev_pts, curr_pts,
            status, err,
            mWinSize,
            level,
            mCriteria,
            0,  // 不使用初始估计
            0.001
        );
    }
    
    // ====== 改进3: 前后向一致性检验 (公式10) ======
    // e_FB = ||p_t - (p_t + f_{t→t+1} + f_{t+1→t})||_2
    // 仅保留往返闭环误差较小的点，以剔除因光照突变、遮挡或局部纹理退化造成的不可靠匹配
    ForwardBackwardCheck(prev_img, curr_img, prev_pts, curr_pts, status, level);
    
    // ====== 改进4: 运动一致性约束 (公式11) ======
    // e_MC^i = ||f_i - f̄_i||_2
    // 基于刚体局部一致性假设，对每个候选点计算K=5邻域点的平均光流
    MotionConsistencyCheck(prev_pts, curr_pts, status, mMotionConsistencyThreshold);
    
    // 更新光流历史（用于下一帧的时序预测）
    UpdateFlowHistory(prev_pts, curr_pts, status);
}

void OpticalFlowDetector::ForwardBackwardCheck(
    const cv::Mat& prev_img,
    const cv::Mat& curr_img,
    const std::vector<cv::Point2f>& prev_pts,
    const std::vector<cv::Point2f>& curr_pts,
    std::vector<uchar>& status,
    int pyramid_level)
{
    /**
     * 前后向一致性检验 (公式10)
     * 
     * 通过计算前向光流 f_{t→t+1} 与后向光流 f_{t+1→t} 的往返一致性误差：
     * e_FB = ||p_t - (p_t + f_{t→t+1} + f_{t+1→t})||_2
     *      = ||p_t - p'_t||_2
     * 
     * 其中 p'_t 是从 curr_pts 通过后向光流回推得到的位置
     * 
     * 设定阈值 τ_FB = 1.0 像素，仅保留往返闭环误差较小的点
     * 以剔除因光照突变、遮挡或局部纹理退化造成的不可靠匹配
     */
    
    if (curr_pts.empty()) {
        return;
    }
    
    // 后向光流：curr -> prev，计算 f_{t+1→t}
    std::vector<cv::Point2f> back_pts;
    std::vector<uchar> back_status;
    std::vector<float> back_err;
    
    cv::calcOpticalFlowPyrLK(
        curr_img, prev_img,
        curr_pts, back_pts,
        back_status, back_err,
        mWinSize,
        pyramid_level,
        mCriteria,
        0,
        0.001
    );
    
    int rejected_count = 0;
    
    // 检查前后向一致性
    for (size_t i = 0; i < prev_pts.size(); i++) {
        if (!status[i] || !back_status[i]) {
            status[i] = 0;
            continue;
        }
        
        // 计算前后向误差 (公式10)
        // e_FB = ||p_t - p'_t||_2
        // 其中 p'_t = back_pts[i] 是从 curr_pts 通过后向光流回推的位置
        float dx = prev_pts[i].x - back_pts[i].x;
        float dy = prev_pts[i].y - back_pts[i].y;
        float e_FB = std::sqrt(dx * dx + dy * dy);
        
        // 如果误差超过阈值 τ_FB = 1.0，认为跟踪不可靠
        if (e_FB > mFBErrorThreshold) {
            status[i] = 0;
            rejected_count++;
        }
    }
    
    // if (rejected_count > 0) {
    //     std::cout << "[FB-Check] 剔除不可靠点: " << rejected_count 
    //               << " (τ_FB=" << mFBErrorThreshold << "px)" << std::endl;
    // }
}

int OpticalFlowDetector::AdaptivePyramidLevel(const cv::Mat& yolo_mask)
{
    /**
     * 金字塔层数自适应策略
     * 
     * 在处理运动速度差异显著的目标时，固定层数的图像金字塔无法兼顾
     * 高速大位移与低速小位移场景。
     * 
     * 系统利用检测模块得到的跨帧目标位移作为运动速度估计量v，
     * 并依据速度阈值集合{v1, v2, v3}动态调节金字塔层数L∈[Lmin, Lmax]：
     * - v < v1: 低速运动，L = Lmin（精度优先，避免冗余尺度带来的噪声放大）
     * - v1 ≤ v < v2: 中速运动，L = Lbase
     * - v2 ≤ v < v3: 高速运动，L = Lbase + 1
     * - v ≥ v3: 极高速运动，L = Lmax（增强大位移搜索能力）
     * 
     * 该策略本质上根据场景运动强度自适配LK的尺度收敛路径，
     * 使得光流估计在多尺度结构下保持更高的收敛效率与精度。
     */
    
    // 默认使用基础金字塔层数
    int level = mMaxLevel;
    
    if (yolo_mask.empty()) {
        mHasLastBBox = false;
        return level;
    }
    
    // 从YOLO掩膜中提取边界框
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(yolo_mask.clone(), contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    
    if (contours.empty()) {
        mHasLastBBox = false;
        return level;
    }
    
    // 找到最大的轮廓（假设是主要动态物体）
    double max_area = 0;
    int max_idx = 0;
    for (size_t i = 0; i < contours.size(); i++) {
        double area = cv::contourArea(contours[i]);
        if (area > max_area) {
            max_area = area;
            max_idx = i;
        }
    }
    
    cv::Rect curr_bbox = cv::boundingRect(contours[max_idx]);
    
    // 如果有上一帧的检测框，计算跨帧目标位移作为运动速度估计量v
    if (mHasLastBBox) {
        // 计算中心点位移
        cv::Point2f curr_center(curr_bbox.x + curr_bbox.width / 2.0f,
                                curr_bbox.y + curr_bbox.height / 2.0f);
        cv::Point2f last_center(mLastYoloBBox.x + mLastYoloBBox.width / 2.0f,
                                mLastYoloBBox.y + mLastYoloBBox.height / 2.0f);
        
        float dx = curr_center.x - last_center.x;
        float dy = curr_center.y - last_center.y;
        mEstimatedVelocity = std::sqrt(dx * dx + dy * dy);  // 运动速度估计量v
        
        // 依据速度阈值集合{v1, v2, v3}动态调节金字塔层数L
        if (mEstimatedVelocity < mVelocityThreshold1) {
            // v < v1: 低速运动，使用较少的金字塔层数（精度优先）
            // 避免冗余尺度带来的噪声放大与额外计算负担
            level = mMinLevel;
        } else if (mEstimatedVelocity < mVelocityThreshold2) {
            // v1 ≤ v < v2: 中速运动，使用标准金字塔层数
            level = mMaxLevel;
        } else if (mEstimatedVelocity < mVelocityThreshold3) {
            // v2 ≤ v < v3: 高速运动，增加金字塔层数
            level = mMaxLevel + 1;
        } else {
            // v ≥ v3: 极高速运动，使用最大金字塔层数
            // 增强大位移搜索能力
            level = mMaxAdaptiveLevel;
        }
        
        // 限制在有效范围 L ∈ [Lmin, Lmax]
        level = std::max(mMinLevel, std::min(level, mMaxAdaptiveLevel));
        
        // std::cout << "[Adaptive Pyramid] v=" << mEstimatedVelocity 
        //           << " px/frame, L=" << level 
        //           << " (thresholds: {" << mVelocityThreshold1 << "," 
        //           << mVelocityThreshold2 << "," << mVelocityThreshold3 << "})" << std::endl;
    }
    
    // 更新上一帧检测框
    mLastYoloBBox = curr_bbox;
    mHasLastBBox = true;
    
    return level;
}

cv::Mat OpticalFlowDetector::AnalyzeMotionWithSLAM(
    const Frame& curr_frame,
    const Frame& prev_frame,
    const std::vector<cv::Point2f>& prev_pts,
    const std::vector<cv::Point2f>& curr_pts,
    const std::vector<uchar>& status,
    const std::vector<int>& point_indices)
{
    cv::Mat motion_mask = cv::Mat::zeros(mImageSize, CV_8UC1);
    
    if (prev_pts.empty()) {
        return motion_mask;
    }
    
    // 获取相机位姿（世界到相机）
    Sophus::SE3f T_curr_world = curr_frame.GetPose();  // T_cw
    Sophus::SE3f T_prev_world = prev_frame.GetPose();  // T_pw
    
    // 计算相对运动（从上一帧到当前帧）
    Sophus::SE3f T_curr_prev = T_curr_world * T_prev_world.inverse();
    
    int dynamic_count = 0;
    
    // 遍历每个跟踪点
    for (size_t i = 0; i < prev_pts.size(); i++) {
        // 检查光流跟踪是否成功
        if (!status[i]) {
            continue;
        }
        
        // 检查当前点是否在图像范围内
        if (!IsInImage(curr_pts[i], mImageSize)) {
            continue;
        }
        
        int point_idx = point_indices[i];
        cv::Point2f expected_pt;
        bool has_expected = false;
        
        // 策略1: 使用深度信息（RGB-D）
        if (point_idx < prev_frame.mvDepth.size() && prev_frame.mvDepth[point_idx] > 0) {
            float depth = prev_frame.mvDepth[point_idx];
            
            // 反投影到3D（上一帧相机坐标系）
            float x = (prev_pts[i].x - prev_frame.cx) * depth * prev_frame.invfx;
            float y = (prev_pts[i].y - prev_frame.cy) * depth * prev_frame.invfy;
            float z = depth;
            Eigen::Vector3f P3D_prev(x, y, z);
            
            // 变换到当前帧相机坐标系
            Eigen::Vector3f P3D_curr = T_curr_prev * P3D_prev;
            
            // 投影到当前帧图像
            if (P3D_curr(2) > 0) {  // 在相机前方
                float u = curr_frame.fx * P3D_curr(0) / P3D_curr(2) + curr_frame.cx;
                float v = curr_frame.fy * P3D_curr(1) / P3D_curr(2) + curr_frame.cy;
                expected_pt = cv::Point2f(u, v);
                has_expected = true;
            }
        }
        
        // 策略2: 使用地图点3D坐标
        else if (point_idx < prev_frame.mvpMapPoints.size() && prev_frame.mvpMapPoints[point_idx]) {
            MapPoint* pMP = prev_frame.mvpMapPoints[point_idx];
            if (pMP && !pMP->isBad()) {
                // 地图点在世界坐标系下的3D坐标
                Eigen::Vector3f P3D_world = pMP->GetWorldPos();
                
                // 变换到当前帧相机坐标系
                Eigen::Vector3f P3D_curr = T_curr_world * P3D_world;
                
                // 投影到当前帧图像
                if (P3D_curr(2) > 0) {
                    float u = curr_frame.fx * P3D_curr(0) / P3D_curr(2) + curr_frame.cx;
                    float v = curr_frame.fy * P3D_curr(1) / P3D_curr(2) + curr_frame.cy;
                    expected_pt = cv::Point2f(u, v);
                    has_expected = true;
                }
            }
        }
        
        // 如果有期望位置，计算偏差
        if (has_expected && IsInImage(expected_pt, mImageSize)) {
            float deviation = Distance(curr_pts[i], expected_pt);
            
            // 如果偏差超过阈值 → 动态点
            if (deviation > mDeviationThreshold) {
                // 在该点周围绘制圆形掩膜（半径与偏差相关）
                int radius = std::min(20, static_cast<int>(deviation));
                cv::circle(motion_mask, curr_pts[i], radius, 255, -1);
                dynamic_count++;
            }
        }
    }
    
    return motion_mask;
}

cv::Mat OpticalFlowDetector::SpatialClusterFilter(const cv::Mat& motion_mask)
{
    if (cv::countNonZero(motion_mask) == 0) {
        return motion_mask.clone();
    }
    
    cv::Mat filtered = motion_mask.clone();
    
    // 连通域分析
    cv::Mat labels, stats, centroids;
    int n_components = cv::connectedComponentsWithStats(
        filtered, labels, stats, centroids, 8, CV_32S);
    
    // 过滤小区域（噪声）
    for (int i = 1; i < n_components; i++) {
        int area = stats.at<int>(i, cv::CC_STAT_AREA);
        
        if (area < mMinClusterSize) {
            // 小于阈值 → 噪声，移除
            filtered.setTo(0, labels == i);
        }
    }
    
    return filtered;
}

cv::Mat OpticalFlowDetector::TemporalConsistencyFilter(const cv::Mat& motion_mask)
{
    // 如果历史不足，直接返回
    if (mMotionHistory.size() < static_cast<size_t>(mTemporalWindow - 1)) {
        return motion_mask.clone();
    }
    
    // 创建累积掩膜
    cv::Mat accumulated = cv::Mat::zeros(motion_mask.size(), CV_32F);
    
    // 累加历史掩膜
    for (const auto& hist_mask : mMotionHistory) {
        cv::Mat hist_float;
        hist_mask.convertTo(hist_float, CV_32F, 1.0 / 255.0);
        accumulated += hist_float;
    }
    
    // 加上当前掩膜
    cv::Mat curr_float;
    motion_mask.convertTo(curr_float, CV_32F, 1.0 / 255.0);
    accumulated += curr_float;
    
    // 归一化（除以窗口大小）
    accumulated /= static_cast<float>(mTemporalWindow);
    
    // 阈值化（需要在至少30%的帧中出现）
    cv::Mat filtered;
    cv::threshold(accumulated, filtered, mTemporalIoUThreshold, 255, cv::THRESH_BINARY);
    filtered.convertTo(filtered, CV_8UC1);
    
    return filtered;
}

void OpticalFlowDetector::UpdateMotionHistory(const cv::Mat& motion_mask)
{
    // 添加到历史队列
    mMotionHistory.push_back(motion_mask.clone());
    
    // 保持队列大小
    while (mMotionHistory.size() > static_cast<size_t>(mTemporalWindow - 1)) {
        mMotionHistory.pop_front();
    }
}

cv::Point2f OpticalFlowDetector::ProjectPoint(
    const Eigen::Vector3f& P3D_world,
    const Frame& frame)
{
    // 变换到相机坐标系
    Sophus::SE3f T_cw = frame.GetPose();
    Eigen::Vector3f P3D_cam = T_cw * P3D_world;
    
    // 投影到图像平面
    float u = frame.fx * P3D_cam(0) / P3D_cam(2) + frame.cx;
    float v = frame.fy * P3D_cam(1) / P3D_cam(2) + frame.cy;
    
    return cv::Point2f(u, v);
}

void OpticalFlowDetector::MotionConsistencyCheck(
    const std::vector<cv::Point2f>& prev_pts,
    const std::vector<cv::Point2f>& curr_pts,
    std::vector<uchar>& status,
    float threshold)
{
    /**
     * 运动一致性约束 (公式11)
     * 
     * 在通过前后向检查后，为进一步剔除局部异常点，
     * 基于刚体局部一致性假设构建运动一致性约束。
     * 
     * 对于每个候选点i，计算其K=5个邻域点的平均光流 f̄_i，
     * 并以此评估当前光流 f_i 的一致性误差：
     * e_MC^i = ||f_i - f̄_i||_2
     * 
     * 当一致性误差超过阈值 τ_MC = 2.0 时，该点被视为运动离群点并从结果中剔除。
     * 
     * 由于动态物体区域内部常包含不规则、高梯度差异的局部运动，
     * 该筛选策略可有效避免由局部噪声带来的结构性误匹配，
     * 提升整体光流场的几何一致性。
     */
    
    if (prev_pts.size() != curr_pts.size() || prev_pts.empty()) {
        return;
    }
    
    int n = prev_pts.size();
    int rejected_count = 0;
    
    // 计算每个点的光流向量 f_i = curr_pts[i] - prev_pts[i]
    std::vector<cv::Point2f> flows(n);
    for (int i = 0; i < n; i++) {
        if (status[i]) {
            flows[i] = curr_pts[i] - prev_pts[i];
        }
    }
    
    // 对每个点检查运动一致性
    for (int i = 0; i < n; i++) {
        if (!status[i]) continue;
        
        // 找到最近的K个邻居
        std::vector<std::pair<float, int>> distances;
        for (int j = 0; j < n; j++) {
            if (i != j && status[j]) {
                float dist = Distance(prev_pts[i], prev_pts[j]);
                distances.push_back({dist, j});
            }
        }
        
        // 按距离排序
        std::sort(distances.begin(), distances.end());
        
        // 取最近的K=5个邻居计算平均光流 f̄_i
        int K = std::min(mMotionConsistencyNeighbors, (int)distances.size());
        if (K < 2) continue;  // 邻居太少，跳过
        
        cv::Point2f avg_flow(0, 0);  // f̄_i
        int valid_neighbors = 0;
        for (int j = 0; j < K; j++) {
            int neighbor_idx = distances[j].second;
            avg_flow += flows[neighbor_idx];
            valid_neighbors++;
        }
        
        if (valid_neighbors > 0) {
            avg_flow.x /= valid_neighbors;
            avg_flow.y /= valid_neighbors;
            
            // 计算一致性误差 (公式11)
            // e_MC^i = ||f_i - f̄_i||_2
            float diff_x = flows[i].x - avg_flow.x;
            float diff_y = flows[i].y - avg_flow.y;
            float e_MC = std::sqrt(diff_x * diff_x + diff_y * diff_y);
            
            // 当误差超过阈值 τ_MC = 2.0 时，该点被视为运动离群点
            if (e_MC > threshold) {
                status[i] = 0;
                rejected_count++;
            }
        }
    }
    
    // if (rejected_count > 0) {
    //     std::cout << "[MotionConsistency] 剔除离群点: " << rejected_count 
    //               << " (K=" << mMotionConsistencyNeighbors << ", τ_MC=" << threshold << "px)" << std::endl;
    // }
}

std::vector<cv::Point2f> OpticalFlowDetector::PredictInitialPoints(
    const std::vector<cv::Point2f>& prev_pts)
{
    /**
     * 时序光流预测机制 (公式9)
     * 
     * 针对传统LK在大位移场景下迭代收敛速度慢、初始点偏差导致的失败问题，
     * 提出基于短时历史的时序光流预测机制。
     * 
     * 系统在每个跟踪点维持长度为 H=3 的光流滑动窗口，
     * 通过对历史光流矢量进行线性外推估计平均速度 v_i，
     * 并据此生成下一帧位置的初始预测值 p_{t+1}^i。
     * 
     * 预测模型定义为：
     * p_{t+1}^i = p_t^i + α * v_i   (公式9)
     * 
     * 其中 α 为预测增益系数。
     * 
     * 该预测对全局优化并不直接产生偏置，但为LK迭代提供了更优的初始点，
     * 使有效搜索区域显著缩小，从而在高速运动场景下显著提升了收敛速度与稳定性。
     */
    
    std::vector<cv::Point2f> predicted;
    
    // 如果历史数据不足（窗口长度 < 2），返回空（使用默认光流计算）
    if (mFlowHistory.size() < 2 || mPointHistory.size() < 2) {
        return predicted;
    }
    
    predicted.resize(prev_pts.size());
    
    // 获取历史光流信息用于速度估计
    // 使用滑动窗口内的所有历史光流进行平均速度估计
    
    for (size_t i = 0; i < prev_pts.size(); i++) {
        cv::Point2f v_i(0, 0);  // 平均速度 v_i
        float min_dist = std::numeric_limits<float>::max();
        bool found = false;
        int history_count = 0;
        
        // 遍历历史窗口，对匹配点的光流进行累加
        for (size_t h = 0; h < mFlowHistory.size() && h < mPointHistory.size(); h++) {
            const std::vector<cv::Point2f>& hist_pts = mPointHistory[h];
            const std::vector<cv::Point2f>& hist_flows = mFlowHistory[h];
            
            // 在历史点中找最近的点
            for (size_t j = 0; j < hist_pts.size() && j < hist_flows.size(); j++) {
                float dist = Distance(prev_pts[i], hist_pts[j]);
                // 在50像素内认为是同一个跟踪点
                if (dist < 50.0f) {
                    // 累加历史光流向量
                    v_i += hist_flows[j];
                    history_count++;
                    if (dist < min_dist) {
                        min_dist = dist;
                        found = true;
                    }
                }
            }
        }
        
        // 计算平均速度 v_i
        if (found && history_count > 0) {
            v_i.x /= history_count;
            v_i.y /= history_count;
            
            // 应用预测模型 (公式9)
            // p_{t+1}^i = p_t^i + α * v_i
            predicted[i].x = prev_pts[i].x + mPredictionGain * v_i.x;
            predicted[i].y = prev_pts[i].y + mPredictionGain * v_i.y;
        } else {
            // 没有找到匹配的历史点，使用原始位置
            predicted[i] = prev_pts[i];
        }
        
        // 确保预测点在图像范围内
        if (!IsInImage(predicted[i], mImageSize)) {
            predicted[i] = prev_pts[i];
        }
    }
    
    return predicted;
}

void OpticalFlowDetector::UpdateFlowHistory(
    const std::vector<cv::Point2f>& prev_pts,
    const std::vector<cv::Point2f>& curr_pts,
    const std::vector<uchar>& status)
{
    /**
     * 更新光流滑动窗口
     * 
     * 维护长度为 H=3 的光流历史窗口，用于时序光流预测机制 (公式9)
     */
    
    if (prev_pts.size() != curr_pts.size()) {
        return;
    }
    
    // 计算有效的光流向量 f_i = curr_pts[i] - prev_pts[i]
    std::vector<cv::Point2f> valid_flows;
    std::vector<cv::Point2f> valid_pts;
    
    for (size_t i = 0; i < prev_pts.size(); i++) {
        if (status[i]) {
            cv::Point2f flow = curr_pts[i] - prev_pts[i];
            valid_flows.push_back(flow);
            valid_pts.push_back(curr_pts[i]);
        }
    }
    
    // 添加到光流滑动窗口
    mFlowHistory.push_back(valid_flows);
    mPointHistory.push_back(valid_pts);
    
    // 保持窗口大小为 H=3
    while (mFlowHistory.size() > static_cast<size_t>(mFlowHistorySize)) {
        mFlowHistory.pop_front();
    }
    while (mPointHistory.size() > static_cast<size_t>(mFlowHistorySize)) {
        mPointHistory.pop_front();
    }
}

std::vector<int> OpticalFlowDetector::FilterDynamicFeaturePoints(
    const cv::Mat& curr_img,
    const cv::Mat& prev_img,
    Frame& curr_frame,
    const Frame& prev_frame,
    const cv::Mat& yolo_mask)
{
    std::vector<int> dynamic_indices;
    mImageSize = curr_img.size();
    if (mbLogFlow)
        mFlowLog.clear();
    mLastPyramidLevel = 0;
    
    // 检查图像是否可用
    if (curr_img.empty() || prev_img.empty()) {
        return dynamic_indices;
    }
    
    // 确保当前帧有足够的特征点
    if (curr_frame.mvKeysUn.size() < 50) {
        return dynamic_indices;
    }
    
    // 判断是否有位姿可用（用于更精确的动态点检测）
    bool hasPose = curr_frame.HasPose() && prev_frame.HasPose();
    
    Sophus::SE3f T_curr_prev;
    Sophus::SE3f T_prev_world;
    if (hasPose) {
        Sophus::SE3f T_curr_world = curr_frame.GetPose();
        T_prev_world = prev_frame.GetPose();
        T_curr_prev = T_curr_world * T_prev_world.inverse();
    }
    
    // 从当前帧特征点中选择需要跟踪的点
    // 策略：跳过YOLO掩膜区域内的点（已知动态），只检查掩膜外的点
    std::vector<cv::Point2f> curr_pts;
    std::vector<int> candidate_indices;
    
    for (size_t i = 0; i < curr_frame.mvKeysUn.size(); i++) {
        const cv::KeyPoint& kp = curr_frame.mvKeysUn[i];
        cv::Point2f pt = kp.pt;
        
        // 检查点是否在图像范围内
        if (!IsInImage(pt, curr_img.size())) {
            continue;
        }
        
        // 跳过YOLO掩膜区域内的点（已知动态区域，已被SAM2处理）
        if (!yolo_mask.empty() && yolo_mask.at<uchar>(pt) > 0) {
            continue;
        }
        
        // 如果有位姿，只检查未关联稳定地图点的特征点
        if (hasPose) {
            MapPoint* pMP = nullptr;
            if (i < curr_frame.mvpMapPoints.size()) {
                pMP = curr_frame.mvpMapPoints[i];
            }
            
            bool is_stable = (pMP && !pMP->isBad() && pMP->Observations() > 5);
            
            // 对于已稳定的地图点，跳过检测（信任已建立的地图点）
            if (is_stable) {
                continue;
            }
        }
        
        curr_pts.push_back(pt);
        candidate_indices.push_back(i);
    }
    
    if (curr_pts.size() < 20) {
        return dynamic_indices;
    }
    
    mTrackedPointsCount = curr_pts.size();
    
    // 反向光流跟踪：从当前帧到上一帧
    std::vector<cv::Point2f> prev_pts_tracked;
    std::vector<uchar> status;
    std::vector<float> err;
    
    int adaptiveLevel = AdaptivePyramidLevel(yolo_mask);
    mLastPyramidLevel = adaptiveLevel;
    
    cv::calcOpticalFlowPyrLK(
        curr_img, prev_img,
        curr_pts, prev_pts_tracked,
        status, err,
        mWinSize,
        adaptiveLevel,
        mCriteria,
        0,
        0.001
    );
    
    // 前后向误差校验
    std::vector<cv::Point2f> curr_pts_back;
    std::vector<uchar> status_back;
    std::vector<float> err_back;
    
    cv::calcOpticalFlowPyrLK(
        prev_img, curr_img,
        prev_pts_tracked, curr_pts_back,
        status_back, err_back,
        mWinSize,
        adaptiveLevel,
        mCriteria,
        0,
        0.001
    );
    
    // 统计通过前后向校验的点
    int valid_count = 0;
    int dynamic_count = 0;

    // GCC：邻域光流不一致的跟踪不进入后续动态判决。默认开启。
    std::vector<uchar> gcc_status(curr_pts.size(), 0);
    for (size_t i = 0; i < curr_pts.size(); i++) {
        if (!status[i] || !status_back[i])
            continue;
        float fb_error = Distance(curr_pts[i], curr_pts_back[i]);
        if (fb_error <= mFBErrorThreshold && IsInImage(prev_pts_tracked[i], prev_img.size()))
            gcc_status[i] = 1;
    }
    if (mbGeometricConsistency)
        MotionConsistencyCheck(curr_pts, prev_pts_tracked, gcc_status, mMotionConsistencyThreshold);
    
    // 计算所有有效光流向量的中值（代表相机运动的主光流）
    std::vector<cv::Point2f> flow_vectors;
    for (size_t i = 0; i < curr_pts.size(); i++) {
        if (gcc_status[i]) {
            cv::Point2f flow = prev_pts_tracked[i] - curr_pts[i];
            flow_vectors.push_back(flow);
        }
    }
    
    // 计算光流向量的中值（鲁棒估计相机运动）
    cv::Point2f median_flow(0, 0);
    if (flow_vectors.size() > 10) {
        std::vector<float> flow_x, flow_y;
        for (const auto& f : flow_vectors) {
            flow_x.push_back(f.x);
            flow_y.push_back(f.y);
        }
        std::sort(flow_x.begin(), flow_x.end());
        std::sort(flow_y.begin(), flow_y.end());
        median_flow.x = flow_x[flow_x.size() / 2];
        median_flow.y = flow_y[flow_y.size() / 2];
    }
    
    for (size_t i = 0; i < curr_pts.size(); i++) {
        auto log_early = [&](float fb, const std::string& reason) {
            if (!mbLogFlow)
                return;
            FlowObservation obs;
            obs.point_id = candidate_indices[i];
            obs.x = curr_pts[i].x;
            obs.y = curr_pts[i].y;
            obs.prev_x = prev_pts_tracked[i].x;
            obs.prev_y = prev_pts_tracked[i].y;
            obs.back_x = curr_pts_back[i].x;
            obs.back_y = curr_pts_back[i].y;
            obs.fb_error = fb;
            obs.fwd_ok = status[i] ? 1 : 0;
            obs.back_ok = status_back[i] ? 1 : 0;
            obs.rejected = 0;
            obs.pyramid_level = adaptiveLevel;
            obs.reason = reason;
            mFlowLog.push_back(obs);
        };
        // 检查光流跟踪是否成功
        if (!status[i] || !status_back[i]) {
            log_early(-1.f, "track_fail");
            continue;
        }
        
        // 前后向误差校验
        float fb_error = Distance(curr_pts[i], curr_pts_back[i]);
        if (fb_error > mFBErrorThreshold) {
            log_early(fb_error, "fb_fail");
            continue;
        }
        
        // 检查跟踪到的点是否在图像范围内
        if (!IsInImage(prev_pts_tracked[i], prev_img.size())) {
            log_early(fb_error, "out_of_image");
            continue;
        }

        if (mbGeometricConsistency && !gcc_status[i]) {
            log_early(fb_error, "gcc_fail");
            continue;
        }
        
        valid_count++;
        int curr_idx = candidate_indices[i];
        
        bool is_dynamic = false;
        std::string dyn_reason;
        float decision_error = -1.f;
        
        // 如果有位姿信息，使用几何一致性检测
        if (mbGeometricConsistency && hasPose) {
            // 计算期望位置（基于SLAM位姿）
            cv::Point2f expected_pt;
            bool has_expected = false;
            
            // 策略1: 使用当前帧的深度信息反投影到上一帧
            if (curr_idx < (int)curr_frame.mvDepth.size() && curr_frame.mvDepth[curr_idx] > 0) {
                float depth = curr_frame.mvDepth[curr_idx];
                
                // 反投影到3D（当前帧相机坐标系）
                float x = (curr_pts[i].x - curr_frame.cx) * depth * curr_frame.invfx;
                float y = (curr_pts[i].y - curr_frame.cy) * depth * curr_frame.invfy;
                float z = depth;
                Eigen::Vector3f P3D_curr(x, y, z);
                
                // 变换到上一帧相机坐标系
                Sophus::SE3f T_prev_curr = T_curr_prev.inverse();
                Eigen::Vector3f P3D_prev = T_prev_curr * P3D_curr;
                
                // 投影到上一帧图像
                if (P3D_prev(2) > 0) {
                    float u = prev_frame.fx * P3D_prev(0) / P3D_prev(2) + prev_frame.cx;
                    float v = prev_frame.fy * P3D_prev(1) / P3D_prev(2) + prev_frame.cy;
                    expected_pt = cv::Point2f(u, v);
                    has_expected = true;
                }
            }
            
            // 策略2: 使用地图点3D坐标
            else if (curr_idx < (int)curr_frame.mvpMapPoints.size() && curr_frame.mvpMapPoints[curr_idx]) {
                MapPoint* pMP = curr_frame.mvpMapPoints[curr_idx];
                if (pMP && !pMP->isBad()) {
                    Eigen::Vector3f P3D_world = pMP->GetWorldPos();
                    Eigen::Vector3f P3D_prev = T_prev_world * P3D_world;
                    
                    if (P3D_prev(2) > 0) {
                        float u = prev_frame.fx * P3D_prev(0) / P3D_prev(2) + prev_frame.cx;
                        float v = prev_frame.fy * P3D_prev(1) / P3D_prev(2) + prev_frame.cy;
                        expected_pt = cv::Point2f(u, v);
                        has_expected = true;
                    }
                }
            }
            
            // 如果有期望位置，比较光流跟踪位置与期望位置
            if (has_expected && IsInImage(expected_pt, prev_img.size())) {
                float deviation = Distance(prev_pts_tracked[i], expected_pt);
                float dynamic_threshold = mDeviationThreshold * 1.5f;  // 3.0像素
                decision_error = deviation;
                
                if (deviation > dynamic_threshold) {
                    is_dynamic = true;
                    dyn_reason = "pose_deviation";
                }
            }
        }
        
        // 策略3: 无位姿时使用光流异常检测
        // 如果该点的光流向量与整体中值光流差异过大，认为是动态点
        if (!is_dynamic && flow_vectors.size() > 10) {
            cv::Point2f flow = prev_pts_tracked[i] - curr_pts[i];
            cv::Point2f diff = flow - median_flow;
            float flow_deviation = std::sqrt(diff.x * diff.x + diff.y * diff.y);
            
            // 阈值：如果偏离中值光流超过5像素，认为是动态点
            float flow_threshold = 5.0f;
            decision_error = flow_deviation;
            if (flow_deviation > flow_threshold) {
                is_dynamic = true;
                dyn_reason = "median_flow";
            }
        }

        if (mbLogFlow) {
            FlowObservation obs;
            obs.point_id = curr_idx;
            obs.x = curr_pts[i].x;
            obs.y = curr_pts[i].y;
            obs.prev_x = prev_pts_tracked[i].x;
            obs.prev_y = prev_pts_tracked[i].y;
            obs.back_x = curr_pts_back[i].x;
            obs.back_y = curr_pts_back[i].y;
            obs.fb_error = fb_error;
            obs.decision_error = decision_error;
            obs.fwd_ok = status[i] ? 1 : 0;
            obs.back_ok = status_back[i] ? 1 : 0;
            obs.rejected = is_dynamic ? 1 : 0;
            obs.pyramid_level = adaptiveLevel;
            obs.reason = is_dynamic ? dyn_reason : "kept";
            mFlowLog.push_back(obs);
        }
        
        if (is_dynamic) {
            dynamic_indices.push_back(curr_idx);
            
            // 将该点标记为 outlier
            if (curr_idx < (int)curr_frame.mvbOutlier.size()) {
                curr_frame.mvbOutlier[curr_idx] = true;
            }
            
            dynamic_count++;
        }
    }
    
    mDynamicPointsCount = dynamic_count;
    
    // dynamic point filtering stats suppressed
    
    return dynamic_indices;
}

} // namespace ORB_SLAM3

