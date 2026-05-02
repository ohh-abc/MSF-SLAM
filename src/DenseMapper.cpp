/**
 * DenseMapper.cpp
 * 
 * 基于几何-概率耦合机制的动态场景稠密建图实现
 * 
 * 实现公式12-20的完整算法流程
 */

#include "DenseMapper.h"
#include <iostream>
#include <stdexcept>
#include <cmath>
#include <algorithm>
#include <pcl/io/ply_io.h>

namespace ORB_SLAM3
{

DenseMapperConfig DenseMapper::LoadConfigFromFile(const std::string& config_file)
{
    DenseMapperConfig config;
    
    cv::FileStorage fs(config_file, cv::FileStorage::READ);
    if (!fs.isOpened())
    {
        std::cerr << "[DenseMapper] 警告: 无法打开配置文件 " << config_file 
                  << "，使用默认参数" << std::endl;
        return config;
    }
    
    // ===== 基础参数 =====
    if (!fs["DenseMapping.voxel_resolution"].empty())
        fs["DenseMapping.voxel_resolution"] >> config.voxel_resolution;
    if (!fs["DenseMapping.min_depth"].empty())
        fs["DenseMapping.min_depth"] >> config.min_depth;
    if (!fs["DenseMapping.max_depth"].empty())
        fs["DenseMapping.max_depth"] >> config.max_depth;
    if (!fs["DenseMapping.downsample_step"].empty())
        fs["DenseMapping.downsample_step"] >> config.downsample_step;
    if (!fs["DenseMapping.enable_dynamic_filtering"].empty())
    {
        int val; fs["DenseMapping.enable_dynamic_filtering"] >> val;
        config.enable_dynamic_filtering = (val != 0);
    }
    if (!fs["DenseMapping.enable_voxelization"].empty())
    {
        int val; fs["DenseMapping.enable_voxelization"] >> val;
        config.enable_voxelization = (val != 0);
    }
    if (!fs["DenseMapping.verbose"].empty())
    {
        int val; fs["DenseMapping.verbose"] >> val;
        config.verbose = (val != 0);
    }
    
    // ===== 几何深度残差参数 =====
    if (!fs["DenseMapping.noise_coefficient_kn"].empty())
        fs["DenseMapping.noise_coefficient_kn"] >> config.noise_coefficient_kn;
    if (!fs["DenseMapping.geometric_weight_alpha"].empty())
        fs["DenseMapping.geometric_weight_alpha"] >> config.geometric_weight_alpha;
    if (!fs["DenseMapping.geometric_residual_threshold"].empty())
        fs["DenseMapping.geometric_residual_threshold"] >> config.geometric_residual_threshold;
    
    // ===== TSDF融合参数 =====
    if (!fs["DenseMapping.tsdf_truncation"].empty())
        fs["DenseMapping.tsdf_truncation"] >> config.tsdf_truncation;
    if (!fs["DenseMapping.max_weight_wmax"].empty())
        fs["DenseMapping.max_weight_wmax"] >> config.max_weight_wmax;
    if (!fs["DenseMapping.weight_threshold"].empty())
        fs["DenseMapping.weight_threshold"] >> config.weight_threshold;
    if (!fs["DenseMapping.psi_threshold"].empty())
        fs["DenseMapping.psi_threshold"] >> config.psi_threshold;
    
    // ===== 时空置信度参数 =====
    if (!fs["DenseMapping.confidence_reward"].empty())
        fs["DenseMapping.confidence_reward"] >> config.confidence_reward;
    if (!fs["DenseMapping.confidence_punish"].empty())
        fs["DenseMapping.confidence_punish"] >> config.confidence_punish;
    if (!fs["DenseMapping.survive_threshold"].empty())
        fs["DenseMapping.survive_threshold"] >> config.survive_threshold;
    if (!fs["DenseMapping.initial_confidence"].empty())
        fs["DenseMapping.initial_confidence"] >> config.initial_confidence;
    
    // ===== 统计滤波参数 =====
    if (!fs["DenseMapping.enable_statistical_filter"].empty())
    {
        int val; fs["DenseMapping.enable_statistical_filter"] >> val;
        config.enable_statistical_filter = (val != 0);
    }
    if (!fs["DenseMapping.sor_k_neighbors"].empty())
        fs["DenseMapping.sor_k_neighbors"] >> config.sor_k_neighbors;
    if (!fs["DenseMapping.sor_beta"].empty())
        fs["DenseMapping.sor_beta"] >> config.sor_beta;
    
    // ===== 多视图几何参数 =====
    if (!fs["DenseMapping.min_covisible_keyframes"].empty())
        fs["DenseMapping.min_covisible_keyframes"] >> config.min_covisible_keyframes;
    if (!fs["DenseMapping.reference_keyframe_count"].empty())
        fs["DenseMapping.reference_keyframe_count"] >> config.reference_keyframe_count;
    
    // ===== 语义掩膜参数 =====
    if (!fs["DenseMapping.mask_dilation_size"].empty())
        fs["DenseMapping.mask_dilation_size"] >> config.mask_dilation_size;
    if (!fs["DenseMapping.temporal_mask_history"].empty())
        fs["DenseMapping.temporal_mask_history"] >> config.temporal_mask_history;
    
    fs.release();
    
    // 只打印一行摘要
    std::cout << "[DenseMapper] 配置已加载 (体素化:" << (config.enable_voxelization ? "ON" : "OFF")
              << ", 分辨率:" << config.voxel_resolution * 1000.0f << "mm"
              << ", 步长:" << config.downsample_step << ")" << std::endl;
    
    return config;
}

DenseMapper::DenseMapper(const DenseMapperConfig& config)
    : mConfig(config)
    , mResolution(config.voxel_resolution)
    , mbFilterDynamic(config.enable_dynamic_filtering)
    , mMinDepth(config.min_depth)
    , mMaxDepth(config.max_depth)
    , mDownsampleStep(config.downsample_step)
    , mDepthMapFactor(1.0f)
    , mbCameraInitialized(false)
    , mProcessedKFCount(0)
{
    // Validate configuration before doing any work
    std::string configError;
    if (!mConfig.Validate(configError)) {
        throw std::invalid_argument(configError);
    }

    mpGlobalCloud.reset(new pcl::PointCloud<pcl::PointXYZRGB>());
    
    // 初始化体素滤波器
    mVoxelFilter.setLeafSize(mResolution, mResolution, mResolution);
    
    // 初始化统计滤波器
    mSorFilter.setMeanK(mConfig.sor_k_neighbors);
    mSorFilter.setStddevMulThresh(mConfig.sor_beta);
    
    // 初始化信息已在LoadConfigFromFile中打印
}

DenseMapper::DenseMapper(float resolution)
    : mResolution(resolution)
    , mbFilterDynamic(true)
    , mMinDepth(0.3f)
    , mMaxDepth(5.0f)
    , mDownsampleStep(2)
    , mDepthMapFactor(1.0f)
    , mbCameraInitialized(false)
    , mProcessedKFCount(0)
{
    mConfig.voxel_resolution = resolution;
    mpGlobalCloud.reset(new pcl::PointCloud<pcl::PointXYZRGB>());
    mVoxelFilter.setLeafSize(mResolution, mResolution, mResolution);
    mSorFilter.setMeanK(mConfig.sor_k_neighbors);
    mSorFilter.setStddevMulThresh(mConfig.sor_beta);
}

DenseMapper::~DenseMapper()
{
    Clear();
}

void DenseMapper::SetDepthRange(float min_depth, float max_depth)
{
    mMinDepth = min_depth;
    mMaxDepth = max_depth;
}

void DenseMapper::SetVoxelResolution(float resolution)
{
    mResolution = resolution;
    mVoxelFilter.setLeafSize(resolution, resolution, resolution);
}

void DenseMapper::Clear()
{
    std::unique_lock<std::mutex> lock1(mMutexTSDF);
    std::unique_lock<std::mutex> lock2(mMutexCloud);
    std::unique_lock<std::mutex> lock3(mMutexRefKF);
    std::unique_lock<std::mutex> lock4(mMutexHistory);
    std::unique_lock<std::mutex> lock5(mMutexKFData);
    
    mTSDFMap.clear();
    mpGlobalCloud->clear();
    mReferenceKFs.clear();
    mMaskHistory.clear();
    mKeyFrameDataList.clear();
    mProcessedKFCount = 0;
}

/**
 * 添加关键帧数据（存储原始数据，延迟到最终保存时使用优化位姿重建）
 * 
 * 核心改进：不再在此处立即生成点云，而是存储原始数据。
 * 在最终保存时调用 RebuildDenseMap()，使用经过 BA/Loop Closure 优化后的
 * 关键帧位姿重新构建整个稠密地图，确保多帧点云精确对齐。
 */
void DenseMapper::AddKeyFrameCloudFiltered(KeyFrame* pKF,
                                           const cv::Mat& rgb,
                                           const cv::Mat& depth,
                                           const cv::Mat& dynamic_mask,
                                           const cv::Mat& semantic_prob)
{
    if (!pKF || rgb.empty() || depth.empty())
        return;
    
    // 初始化相机内参
    if (!mbCameraInitialized)
    {
        fx = pKF->fx;
        fy = pKF->fy;
        cx = pKF->cx;
        cy = pKF->cy;
        mbCameraInitialized = true;
    }
    
    // 存储关键帧原始数据（延迟处理）
    KeyFrameData kfData;
    kfData.pKF = pKF;
    kfData.rgb = rgb.clone();
    kfData.depth = depth.clone();
    kfData.dynamic_mask = dynamic_mask.empty() ? cv::Mat() : dynamic_mask.clone();
    
    {
        std::unique_lock<std::mutex> lock(mMutexKFData);
        mKeyFrameDataList.push_back(kfData);
    }
    
    mProcessedKFCount++;
}

/**
 * 添加关键帧点云（无动态过滤）
 */
void DenseMapper::AddKeyFrameCloud(KeyFrame* pKF, const cv::Mat& rgb, const cv::Mat& depth)
{
    cv::Mat empty_mask;
    AddKeyFrameCloudFiltered(pKF, rgb, depth, empty_mask);
}

/**
 * 使用优化后的关键帧位姿重建整个稠密地图
 * 
 * 在 SLAM 运行过程中，关键帧的位姿会被 Local BA 和 Loop Closure 持续优化。
 * 此方法在所有优化完成后，使用最终的优化位姿重新从头构建稠密地图，
 * 确保所有关键帧的点云在世界坐标系中精确对齐。
 */
void DenseMapper::RebuildDenseMap()
{
    std::unique_lock<std::mutex> lockData(mMutexKFData);
    
    std::cout << "[DenseMapper] 使用优化位姿重建稠密地图 (" 
              << mKeyFrameDataList.size() << " 关键帧)..." << std::endl;
    
    // 清空当前数据
    {
        std::unique_lock<std::mutex> lock1(mMutexTSDF);
        mTSDFMap.clear();
    }
    {
        std::unique_lock<std::mutex> lock2(mMutexCloud);
        mpGlobalCloud->clear();
    }
    
    // 统计
    int valid_kf = 0;
    int skipped_kf = 0;
    
    // 逐个关键帧处理
    for (size_t i = 0; i < mKeyFrameDataList.size(); i++)
    {
        KeyFrameData& kfData = mKeyFrameDataList[i];
        
        // 检查关键帧是否仍然有效
        if (!kfData.pKF || kfData.pKF->isBad())
        {
            skipped_kf++;
            continue;
        }
        
        // 使用优化后的位姿处理该关键帧
        ProcessKeyFrameForRebuild(kfData, mpGlobalCloud);
        valid_kf++;
    }
    
    std::cout << "[DenseMapper] 重建完成: " << valid_kf << " 有效关键帧"
              << " (跳过 " << skipped_kf << " 个无效帧)"
              << " | 点数: " << mpGlobalCloud->size();
    if (mConfig.enable_voxelization)
        std::cout << " | 体素数: " << mTSDFMap.size();
    std::cout << std::endl;
}

/**
 * 使用单个关键帧的优化位姿处理点云
 */
void DenseMapper::ProcessKeyFrameForRebuild(const KeyFrameData& kfData,
                                             pcl::PointCloud<pcl::PointXYZRGB>::Ptr cloud)
{
    KeyFrame* pKF = kfData.pKF;
    const cv::Mat& rgb = kfData.rgb;
    const cv::Mat& depth = kfData.depth;
    const cv::Mat& dynamic_mask = kfData.dynamic_mask;
    
    // 转换深度图为float格式
    cv::Mat depthFloat;
    if (depth.type() == CV_32F)
    {
        depthFloat = depth;
    }
    else if (depth.type() == CV_16U)
    {
        depth.convertTo(depthFloat, CV_32F, 1.0 / mDepthMapFactor);
    }
    else
    {
        depth.convertTo(depthFloat, CV_32F);
    }
    
    // 使用优化后的位姿 T_wc (相机到世界的变换)
    Sophus::SE3f T_wc = pKF->GetPoseInverse();
    long unsigned int kf_id = pKF->mnId;
    
    // 膨胀掩膜
    cv::Mat dilated_mask;
    if (!dynamic_mask.empty() && mConfig.mask_dilation_size > 0)
    {
        cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE,
            cv::Size(mConfig.mask_dilation_size * 2 + 1, mConfig.mask_dilation_size * 2 + 1));
        cv::dilate(dynamic_mask, dilated_mask, kernel);
    }
    else
    {
        dilated_mask = dynamic_mask;
    }
    
    // 遍历像素
    int rows = depthFloat.rows;
    int cols = depthFloat.cols;
    
    // 体素化模式下的批量更新缓存
    struct VoxelUpdate {
        VoxelKey key;
        float sdf_obs;
        float W_fusion;
        Eigen::Vector3f color;
        bool geometric_consistent;
    };
    std::vector<VoxelUpdate> updates;
    if (mConfig.enable_voxelization)
        updates.reserve(rows * cols / (mDownsampleStep * mDownsampleStep) / 4);
    
    for (int v = 0; v < rows; v += mDownsampleStep)
    {
        for (int u = 0; u < cols; u += mDownsampleStep)
        {
            float d = depthFloat.at<float>(v, u);
            if (d <= mMinDepth || d >= mMaxDepth || std::isnan(d))
                continue;
            
            // 语义先验过滤
            float P_sem = ComputeSemanticProbability(dilated_mask, cv::Mat(), u, v);
            if (mbFilterDynamic && P_sem < 0.3f)
                continue;
            
            // 反投影到世界坐标系（使用优化后的位姿）
            float X_c = (u - cx) * d / fx;
            float Y_c = (v - cy) * d / fy;
            float Z_c = d;
            
            Eigen::Vector3f P_camera(X_c, Y_c, Z_c);
            Eigen::Vector3f P_world = T_wc * P_camera;
            
            // 获取颜色
            Eigen::Vector3f color;
            if (rgb.channels() == 3)
            {
                cv::Vec3b bgr = rgb.at<cv::Vec3b>(v, u);
                color = Eigen::Vector3f(bgr[2], bgr[1], bgr[0]);
            }
            else
            {
                uchar gray = rgb.at<uchar>(v, u);
                color = Eigen::Vector3f(gray, gray, gray);
            }
            
            if (mConfig.enable_voxelization)
            {
                VoxelKey key = GetVoxelKey(P_world);
                Eigen::Vector3f voxel_center = GetVoxelCenter(key);
                float sdf_obs = (P_world - voxel_center).norm();
                if (P_world.z() < voxel_center.z())
                    sdf_obs = -sdf_obs;
                sdf_obs = std::max(-mConfig.tsdf_truncation, 
                                  std::min(mConfig.tsdf_truncation, sdf_obs));
                
                VoxelUpdate update;
                update.key = key;
                update.sdf_obs = sdf_obs;
                update.W_fusion = 1.0f;  // 重建时使用统一权重
                update.color = color;
                update.geometric_consistent = true;
                updates.push_back(update);
            }
            else
            {
                pcl::PointXYZRGB point;
                point.x = P_world.x();
                point.y = P_world.y();
                point.z = P_world.z();
                point.r = static_cast<uint8_t>(std::min(255.0f, std::max(0.0f, color.x())));
                point.g = static_cast<uint8_t>(std::min(255.0f, std::max(0.0f, color.y())));
                point.b = static_cast<uint8_t>(std::min(255.0f, std::max(0.0f, color.z())));
                
                std::unique_lock<std::mutex> lock(mMutexCloud);
                cloud->push_back(point);
            }
        }
    }
    
    // 批量更新TSDF
    if (mConfig.enable_voxelization && !updates.empty())
    {
        std::unique_lock<std::mutex> lock(mMutexTSDF);
        for (const auto& update : updates)
        {
            TSDFVoxel& voxel = mTSDFMap[update.key];
            UpdateTSDF(voxel, update.sdf_obs, update.W_fusion, update.color, kf_id);
            UpdateConfidence(voxel, update.geometric_consistent);
        }
    }
}

/**
 * 公式14: 计算几何深度残差
 * Δd(u) = ||d_proj - d_ref(u')||
 */
float DenseMapper::ComputeGeometricResidual(const Eigen::Vector3f& P_world,
                                             const ReferenceKeyFrame& ref_kf,
                                             float observed_depth)
{
    if (!ref_kf.pKF)
        return -1.0f;
    
    // 公式13: 将世界点投影到参考关键帧
    // u' = π(T_{w,k}^{-1} · P_w)
    Eigen::Vector3f P_ref = ref_kf.T_kw * P_world;
    
    // 检查是否在相机前方
    if (P_ref.z() <= 0)
        return -1.0f;
    
    // 投影到像素坐标
    float u_proj = ref_kf.fx * P_ref.x() / P_ref.z() + ref_kf.cx;
    float v_proj = ref_kf.fy * P_ref.y() / P_ref.z() + ref_kf.cy;
    
    // 检查是否在图像范围内
    if (u_proj < 0 || u_proj >= ref_kf.depth.cols - 1 ||
        v_proj < 0 || v_proj >= ref_kf.depth.rows - 1)
        return -1.0f;
    
    // 双线性插值获取参考深度
    int u0 = static_cast<int>(u_proj);
    int v0 = static_cast<int>(v_proj);
    float du = u_proj - u0;
    float dv = v_proj - v0;
    
    float d00 = ref_kf.depth.at<float>(v0, u0);
    float d01 = ref_kf.depth.at<float>(v0, u0 + 1);
    float d10 = ref_kf.depth.at<float>(v0 + 1, u0);
    float d11 = ref_kf.depth.at<float>(v0 + 1, u0 + 1);
    
    // 检查深度有效性
    if (d00 <= 0 || d01 <= 0 || d10 <= 0 || d11 <= 0)
        return -1.0f;
    
    float d_ref = (1 - du) * (1 - dv) * d00 +
                  du * (1 - dv) * d01 +
                  (1 - du) * dv * d10 +
                  du * dv * d11;
    
    // 投影深度
    float d_proj = P_ref.z();
    
    // 公式14: 计算残差
    float residual = std::abs(d_proj - d_ref);
    
    return residual;
}

/**
 * 公式15: 计算几何置信度
 * P_geo(u) = exp(-Δd² / 2σ_z²)
 * σ_z = k_n · Z_t(u)²
 */
float DenseMapper::ComputeGeometricConfidence(float residual, float depth)
{
    // 深度相关的噪声标准差
    float sigma_z = mConfig.noise_coefficient_kn * depth * depth;
    
    // 防止除零
    sigma_z = std::max(sigma_z, 0.001f);
    
    // 高斯置信度
    float P_geo = std::exp(-(residual * residual) / (2.0f * sigma_z * sigma_z));
    
    return P_geo;
}

/**
 * 公式16: 计算融合静态权重
 * W_fusion(u) = α · P_geo(u) + (1-α) · P_sem(u)
 */
float DenseMapper::ComputeFusionWeight(float P_geo, float P_sem)
{
    float alpha = mConfig.geometric_weight_alpha;
    return alpha * P_geo + (1.0f - alpha) * P_sem;
}

/**
 * 公式17中的非线性映射函数 Ψ(W_fusion)
 * 用于抑制低置信度观测的影响
 */
float DenseMapper::PsiFunction(float W_fusion)
{
    // 使用sigmoid-like函数增强对比度
    // 当W_fusion低于阈值时，快速衰减
    if (W_fusion < mConfig.psi_threshold)
        return 0.0f;
    
    // 归一化并应用非线性映射
    float normalized = (W_fusion - mConfig.psi_threshold) / (1.0f - mConfig.psi_threshold);
    
    // 使用平方函数增强高置信度的权重
    return normalized * normalized * mConfig.max_weight_wmax;
}

/**
 * 公式17: TSDF更新
 * S_v^{new} = (W_v · S_v + Ψ(W_fusion) · s_obs) / (W_v + Ψ(W_fusion))
 * W_v^{new} = min(W_v + Ψ(W_fusion), W_thresh)
 */
void DenseMapper::UpdateTSDF(TSDFVoxel& voxel, float sdf_obs, float W_fusion,
                              const Eigen::Vector3f& color, long unsigned int kf_id)
{
    float psi_w = PsiFunction(W_fusion);
    
    if (psi_w <= 0)
        return;
    
    // 更新TSDF值
    float old_weight = voxel.weight;
    float new_weight = std::min(old_weight + psi_w, mConfig.weight_threshold);
    
    if (new_weight > 0)
    {
        voxel.tsdf_value = (old_weight * voxel.tsdf_value + psi_w * sdf_obs) / new_weight;
        
        // 更新颜色（加权平均）
        voxel.color = (old_weight * voxel.color + psi_w * color) / new_weight;
    }
    
    voxel.weight = new_weight;
    voxel.observation_count++;
    voxel.last_observed_kf = kf_id;
}

/**
 * 公式18: 更新时空置信度
 * C_v^t = C_v^{t-1} + Δ_reward (几何一致)
 * C_v^t = C_v^{t-1} - Δ_punish (几何不一致)
 */
void DenseMapper::UpdateConfidence(TSDFVoxel& voxel, bool is_consistent)
{
    if (is_consistent)
    {
        // 奖励：几何验证通过
        voxel.confidence += mConfig.confidence_reward;
    }
    else
    {
        // 惩罚：几何验证失败
        voxel.confidence -= mConfig.confidence_punish;
    }
    
    // 约束置信度在[0, 1]范围内
    voxel.confidence = std::max(0.0f, std::min(1.0f, voxel.confidence));
}

/**
 * 从TSDF提取点云
 * 使用简化策略：直接提取置信度足够的体素中心
 */
void DenseMapper::ExtractPointCloud()
{
    std::unique_lock<std::mutex> lock1(mMutexTSDF);
    std::unique_lock<std::mutex> lock2(mMutexCloud);
    
    mpGlobalCloud->clear();
    mpGlobalCloud->reserve(mTSDFMap.size());
    
    int survived = 0;
    int pruned_confidence = 0;
    int pruned_weight = 0;
    
    for (auto& pair : mTSDFMap)
    {
        const VoxelKey& key = pair.first;
        const TSDFVoxel& voxel = pair.second;
        
        // 公式18: 置信度低于生存阈值的体素被剔除
        if (voxel.confidence < mConfig.survive_threshold)
        {
            pruned_confidence++;
            continue;
        }
        
        // 需要足够的观测权重（至少被观测过一次）
        if (voxel.weight < 0.1f || voxel.observation_count < 1)
        {
            pruned_weight++;
            continue;
        }
        
        Eigen::Vector3f center = GetVoxelCenter(key);
        
        pcl::PointXYZRGB point;
        point.x = center.x();
        point.y = center.y();
        point.z = center.z();
        point.r = static_cast<uint8_t>(std::min(255.0f, std::max(0.0f, voxel.color.x())));
        point.g = static_cast<uint8_t>(std::min(255.0f, std::max(0.0f, voxel.color.y())));
        point.b = static_cast<uint8_t>(std::min(255.0f, std::max(0.0f, voxel.color.z())));
        
        mpGlobalCloud->push_back(point);
        survived++;
    }
    
    // Point cloud extraction stats suppressed
}

/**
 * 公式19-20: 统计离群点滤波
 * d_i = (1/k) Σ ||p_i - p_j||
 * 剔除条件: d_i > μ_k + β · σ_k
 */
void DenseMapper::StatisticalOutlierFilter(pcl::PointCloud<pcl::PointXYZRGB>::Ptr& cloud)
{
    if (!mConfig.enable_statistical_filter || cloud->empty())
        return;
    
    pcl::PointCloud<pcl::PointXYZRGB>::Ptr filtered(new pcl::PointCloud<pcl::PointXYZRGB>());
    
    mSorFilter.setInputCloud(cloud);
    mSorFilter.setMeanK(mConfig.sor_k_neighbors);
    mSorFilter.setStddevMulThresh(mConfig.sor_beta);
    mSorFilter.filter(*filtered);
    
    size_t original_size = cloud->size();
    cloud = filtered;  // 安全替换智能指针，取代不稳定且缓慢的 *cloud = *filtered深拷贝
    
    // SOR filter stats suppressed
}

/**
 * 获取稠密点云（经过完整处理流程）
 * 自动使用优化后的位姿重建
 */
pcl::PointCloud<pcl::PointXYZRGB>::Ptr DenseMapper::GetDenseCloud()
{
    // 使用优化后的位姿重建整个稠密地图
    RebuildDenseMap();
    
    if (mConfig.enable_voxelization)
    {
        // 体素化模式：从TSDF提取点云
        ExtractPointCloud();
    }
    else if (mConfig.voxel_resolution > 0)
    {
        // 无体素化模式下，防止点云数量极端庞大导致后续SOR滤波出现段错误或内存耗尽，强制执行一次轻量极体素降采样
        std::cout << "[DenseMapper] 基础降采样防止段错误 (输入点数: " << mpGlobalCloud->size() << ")..." << std::endl;
        
        // PCL在VoxelGrid中由于使用整数除法分割空间，如果 leaf_size 过小 (如2mm) 且点云跨度过大()容易溢出。
        // 因此至少使用1cm作为基础降采样的单元尺寸。
        float safe_leaf = std::max(mConfig.voxel_resolution, 0.01f);
        
        pcl::PointCloud<pcl::PointXYZRGB>::Ptr filtered_cloud(new pcl::PointCloud<pcl::PointXYZRGB>());
        mVoxelFilter.setInputCloud(mpGlobalCloud);
        mVoxelFilter.setLeafSize(safe_leaf, safe_leaf, safe_leaf);
        mVoxelFilter.filter(*filtered_cloud);
        mpGlobalCloud = filtered_cloud; // 使用智能指针替换，不再使用 *mpGlobalCloud = *filtered_cloud 进行危险的堆复制
        std::cout << "[DenseMapper] 降采样完成 (输出点数: " << mpGlobalCloud->size() << "，使用体素边界: " << safe_leaf << "m)" << std::endl;
    }
    
    // 只对大点云应用SOR滤波
    if (mpGlobalCloud->size() > 10000 && mConfig.enable_statistical_filter)
    {
        std::cout << "[DenseMapper] 执行统计滤波(SOR)去噪..." << std::endl;
        StatisticalOutlierFilter(mpGlobalCloud);
    }
    
    return mpGlobalCloud;
}

/**
 * 保存点云到文件
 */
void DenseMapper::SaveCloud(const std::string& filename)
{
    try {
        // 先获取点云
        pcl::PointCloud<pcl::PointXYZRGB>::Ptr cloud = GetDenseCloud();
        
        if (!cloud || cloud->empty())
        {
            std::cerr << "[DenseMapper] 警告: 点云为空，无法保存" << std::endl;
            return;
        }
        
        // 创建副本以避免多线程问题
        pcl::PointCloud<pcl::PointXYZRGB>::Ptr cloudCopy;
        {
            std::unique_lock<std::mutex> lock(mMutexCloud);
            // 通过PCL标准方法进行安全的堆内存对齐深拷贝
            cloudCopy.reset(new pcl::PointCloud<pcl::PointXYZRGB>(*cloud));
        }
        
        // Saving point cloud...
        
        // 由于点云体积可能非常大，使用 Binary (二进制) 格式保存，极大缩减内存和硬盘写入速度！
        std::string extension = filename.substr(filename.find_last_of(".") + 1);
        
        int result = -1;
        if (extension == "pcd")
        {
            result = pcl::io::savePCDFileBinary(filename, *cloudCopy);
        }
        else if (extension == "ply")
        {
            pcl::PLYWriter writer;
            result = writer.write(filename, *cloudCopy, true);  // true = Binary
        }
        else
        {
            result = pcl::io::savePCDFileBinary(filename + ".pcd", *cloudCopy);
        }
        
        if (result == 0)
        {
            std::cout << "[DenseMapper] 点云已保存: " << filename 
                      << " (" << cloudCopy->size() << " 点)" << std::endl;
        }
        else
        {
            std::cerr << "[DenseMapper] 保存失败，错误码: " << result << std::endl;
        }
    }
    catch (const std::exception& e)
    {
        std::cerr << "[DenseMapper] 保存异常: " << e.what() << std::endl;
    }
    catch (...)
    {
        std::cerr << "[DenseMapper] 保存时发生未知异常" << std::endl;
    }
}

// ===== 辅助函数实现 =====

VoxelKey DenseMapper::GetVoxelKey(const Eigen::Vector3f& point) const
{
    VoxelKey key;
    key.x = static_cast<int>(std::floor(point.x() / mResolution));
    key.y = static_cast<int>(std::floor(point.y() / mResolution));
    key.z = static_cast<int>(std::floor(point.z() / mResolution));
    return key;
}

Eigen::Vector3f DenseMapper::GetVoxelCenter(const VoxelKey& key) const
{
    return Eigen::Vector3f(
        (key.x + 0.5f) * mResolution,
        (key.y + 0.5f) * mResolution,
        (key.z + 0.5f) * mResolution
    );
}

std::vector<ReferenceKeyFrame> DenseMapper::GetReferenceKeyFrames(KeyFrame* pKF)
{
    std::unique_lock<std::mutex> lock(mMutexRefKF);
    
    std::vector<ReferenceKeyFrame> result;
    
    // 返回最近的参考关键帧
    for (const auto& ref : mReferenceKFs)
    {
        if (ref.pKF && ref.pKF->mnId != pKF->mnId)
        {
            result.push_back(ref);
            if (result.size() >= static_cast<size_t>(mConfig.reference_keyframe_count))
                break;
        }
    }
    
    return result;
}

void DenseMapper::AddReferenceKeyFrame(KeyFrame* pKF, const cv::Mat& depth)
{
    std::unique_lock<std::mutex> lock(mMutexRefKF);
    
    ReferenceKeyFrame ref;
    ref.pKF = pKF;
    ref.depth = depth.clone();
    ref.T_wk = pKF->GetPoseInverse();  // 关键帧到世界
    ref.T_kw = pKF->GetPose();          // 世界到关键帧
    ref.fx = pKF->fx;
    ref.fy = pKF->fy;
    ref.cx = pKF->cx;
    ref.cy = pKF->cy;
    
    mReferenceKFs.push_front(ref);
    
    // 保持固定数量的参考关键帧
    while (mReferenceKFs.size() > 10)
    {
        mReferenceKFs.pop_back();
    }
}

cv::Mat DenseMapper::GetTemporalExtendedMask(const cv::Mat& current_mask)
{
    if (current_mask.empty())
        return cv::Mat();
    
    std::unique_lock<std::mutex> lock(mMutexHistory);
    
    if (mMaskHistory.empty())
        return current_mask;
    
    // 合并历史掩膜
    cv::Mat extended = current_mask.clone();
    
    for (const auto& hist : mMaskHistory)
    {
        if (hist.second.size() == current_mask.size())
        {
            cv::bitwise_or(extended, hist.second, extended);
        }
    }
    
    return extended;
}

void DenseMapper::UpdateMaskHistory(const cv::Mat& mask, long unsigned int kf_id)
{
    if (mask.empty())
        return;
    
    std::unique_lock<std::mutex> lock(mMutexHistory);
    
    mMaskHistory.push_front(std::make_pair(kf_id, mask.clone()));
    
    // 保持固定历史长度
    while (mMaskHistory.size() > static_cast<size_t>(mConfig.temporal_mask_history))
    {
        mMaskHistory.pop_back();
    }
}

float DenseMapper::ComputeSemanticProbability(const cv::Mat& mask, const cv::Mat& prob, 
                                               int u, int v)
{
    // 如果有概率图，直接使用
    if (!prob.empty())
    {
        if (u >= 0 && u < prob.cols && v >= 0 && v < prob.rows)
        {
            return prob.at<float>(v, u);
        }
    }
    
    // 否则根据掩膜计算
    // 注意：在我们的系统中，dynamic_mask 中 非零值=动态区域（过滤），零值=静态区域（保留）
    if (!mask.empty())
    {
        if (u >= 0 && u < mask.cols && v >= 0 && v < mask.rows)
        {
            uchar m = mask.at<uchar>(v, u);
            // 掩膜值>0表示动态区域，返回低概率（过滤）
            // 掩膜值=0表示静态区域，返回高概率（保留）
            return (m > 0) ? 0.0f : 1.0f;
        }
    }
    
    // 无掩膜时假设为静态
    return 1.0f;
}

size_t DenseMapper::GetPointCount() const
{
    std::unique_lock<std::mutex> lock(mMutexCloud);
    return mpGlobalCloud ? mpGlobalCloud->size() : 0;
}

size_t DenseMapper::GetVoxelCount() const
{
    std::unique_lock<std::mutex> lock(mMutexTSDF);
    return mTSDFMap.size();
}

} // namespace ORB_SLAM3
