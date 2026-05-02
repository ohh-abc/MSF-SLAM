/**
 * DenseMapper.h
 * 
 * 基于几何-概率耦合机制的动态场景稠密建图
 * 
 * 核心创新：
 * 1. 基于几何深度残差与语义先验的残影抑制 (公式12-16)
 * 2. 基于概率场的TSDF深度融合 (公式17)
 * 3. 时空置信度场的全局优化 (公式18)
 * 4. 统计离群点滤波器 (公式19-20)
 */

#ifndef DENSE_MAPPER_H
#define DENSE_MAPPER_H

#include <opencv2/opencv.hpp>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/filters/statistical_outlier_removal.h>
#include <pcl/io/pcd_io.h>
#include <mutex>
#include <vector>
#include <deque>
#include <unordered_map>
#include <unordered_set>
#include "KeyFrame.h"

namespace ORB_SLAM3
{

/**
 * 稠密建图配置参数
 */
struct DenseMapperConfig
{
    // ===== 基础参数 =====
    float voxel_resolution = 0.002f;     // 体素分辨率（米）= 2mm，更精细
    float min_depth = 0.3f;              // 最小深度（米）
    float max_depth = 5.0f;              // 最大深度（米）
    int downsample_step = 1;             // 降采样步长（像素），1=不降采样
    bool enable_dynamic_filtering = true; // 动态过滤开关
    bool enable_voxelization = false;    // 体素化开关，false=禁用体素滤波
    bool verbose = true;                 // 调试输出
    
    // ===== 几何深度残差参数 (公式14-15) =====
    float noise_coefficient_kn = 0.001f; // 传感器噪声系数 k_n
    float geometric_weight_alpha = 0.6f; // 几何-语义平衡因子 α (公式16)
    float geometric_residual_threshold = 0.05f; // 几何残差安全阈值（米）
    
    // ===== TSDF融合参数 (公式17) =====
    float tsdf_truncation = 0.04f;       // TSDF截断距离（米）
    float max_weight_wmax = 10.0f;       // 单次观测最大权重上限 w_max
    float weight_threshold = 100.0f;     // 累积权重阈值 W_thresh
    float psi_threshold = 0.3f;          // Ψ函数阈值（低于此值不更新）
    
    // ===== 时空置信度参数 (公式18) =====
    float confidence_reward = 0.1f;      // 置信度奖励 Δ_reward
    float confidence_punish = 0.3f;      // 置信度惩罚 Δ_punish
    float survive_threshold = 0.3f;      // 生存阈值 τ_survive
    float initial_confidence = 0.5f;     // 初始置信度
    
    // ===== 统计滤波参数 (公式19-20) =====
    bool enable_statistical_filter = false;  // 暂时禁用，避免内存问题
    int sor_k_neighbors = 50;            // SOR邻域点数 k
    float sor_beta = 1.0f;               // 标准差倍率因子 β
    
    // ===== 多视图几何参数 =====
    int min_covisible_keyframes = 2;     // 最少共视关键帧数
    int reference_keyframe_count = 3;    // 参考关键帧数量
    
    // ===== 语义掩膜参数 =====
    int mask_dilation_size = 5;          // 掩膜膨胀大小
    int temporal_mask_history = 10;      // 时序掩膜历史帧数

    // ─────────────────────────────────────────────────────────────────────────
    // Validate all parameters; populates error_msg and returns false on failure.
    bool Validate(std::string& error_msg) const {
        if (voxel_resolution <= 0.f || voxel_resolution > 1.f) {
            error_msg = "[DenseMapper] voxel_resolution must be in (0, 1] m"; return false;
        }
        if (min_depth >= max_depth) {
            error_msg = "[DenseMapper] min_depth must be < max_depth"; return false;
        }
        if (geometric_weight_alpha < 0.f || geometric_weight_alpha > 1.f) {
            error_msg = "[DenseMapper] geometric_weight_alpha must be in [0, 1]"; return false;
        }
        if (tsdf_truncation <= 0.f) {
            error_msg = "[DenseMapper] tsdf_truncation must be > 0"; return false;
        }
        if (confidence_reward < 0.f || confidence_punish < 0.f) {
            error_msg = "[DenseMapper] confidence_reward and confidence_punish must be >= 0"; return false;
        }
        if (survive_threshold < 0.f || survive_threshold > 1.f) {
            error_msg = "[DenseMapper] survive_threshold must be in [0, 1]"; return false;
        }
        if (downsample_step < 1) {
            error_msg = "[DenseMapper] downsample_step must be >= 1"; return false;
        }
        return true;
    }
};

/**
 * TSDF体素结构 (公式17)
 * 存储截断符号距离值、累积权重和时空置信度
 */
struct TSDFVoxel
{
    float tsdf_value;           // 截断符号距离值 S_v
    float weight;               // 累积权重 W_v
    float confidence;           // 时空置信度 C_v ∈ [0,1] (公式18)
    Eigen::Vector3f color;      // 颜色
    int observation_count;      // 观测次数
    long unsigned int last_observed_kf; // 最后观测的关键帧ID
    
    TSDFVoxel() 
        : tsdf_value(1.0f)
        , weight(0.0f)
        , confidence(0.5f)
        , color(0, 0, 0)
        , observation_count(0)
        , last_observed_kf(0) {}
};

/**
 * 体素键值（用于哈希表）
 */
struct VoxelKey
{
    int x, y, z;
    
    bool operator==(const VoxelKey& other) const {
        return x == other.x && y == other.y && z == other.z;
    }
};

struct VoxelKeyHash
{
    std::size_t operator()(const VoxelKey& k) const {
        // 改进的哈希函数，减少碰撞
        std::size_t h1 = std::hash<int>()(k.x);
        std::size_t h2 = std::hash<int>()(k.y);
        std::size_t h3 = std::hash<int>()(k.z);
        return h1 ^ (h2 << 1) ^ (h3 << 2);
    }
};

/**
 * 参考关键帧信息（用于多视图几何验证）
 */
struct ReferenceKeyFrame
{
    KeyFrame* pKF;
    cv::Mat depth;
    Sophus::SE3f T_wk;  // 世界到关键帧的位姿逆（关键帧到世界）
    Sophus::SE3f T_kw;  // 关键帧到世界的位姿逆（世界到关键帧）
    float fx, fy, cx, cy;
    
    ReferenceKeyFrame() : pKF(nullptr) {}
};

/**
 * 基于几何-概率耦合机制的稠密建图器
 */
class DenseMapper
{
public:
    static DenseMapperConfig LoadConfigFromFile(const std::string& config_file);

    DenseMapper(const DenseMapperConfig& config = DenseMapperConfig());
    DenseMapper(float resolution);
    ~DenseMapper();
    
    // ===== 主要接口 =====
    
    /**
     * 添加关键帧点云（带动态过滤）
     * @param pKF 关键帧
     * @param rgb RGB图像
     * @param depth 深度图
     * @param dynamic_mask 动态掩膜（语义先验）
     * @param semantic_prob 语义概率图 P_sem(u)（可选）
     */
    void AddKeyFrameCloudFiltered(KeyFrame* pKF, 
                                   const cv::Mat& rgb, 
                                   const cv::Mat& depth,
                                   const cv::Mat& dynamic_mask,
                                   const cv::Mat& semantic_prob = cv::Mat());
    
    /**
     * 添加关键帧点云（无动态过滤）
     */
    void AddKeyFrameCloud(KeyFrame* pKF, const cv::Mat& rgb, const cv::Mat& depth);
    
    /**
     * 获取稠密点云（经过完整处理流程）
     */
    pcl::PointCloud<pcl::PointXYZRGB>::Ptr GetDenseCloud();
    
    /**
     * 保存点云到文件
     */
    void SaveCloud(const std::string& filename);
    
    /**
     * 清空所有数据
     */
    void Clear();

    /**
     * 使用优化后的关键帧位姿重建整个稠密地图
     */
    void RebuildDenseMap();
    
    // ===== 参数设置 =====
    void EnableDynamicFiltering(bool enable) { mbFilterDynamic = enable; }
    void SetDepthRange(float min_depth, float max_depth);
    void SetDownsampleStep(int step) { mDownsampleStep = step; }
    void SetDepthMapFactor(float factor) { mDepthMapFactor = factor; }
    void SetVoxelResolution(float resolution);
    
    // ===== 统计信息 =====
    size_t GetPointCount() const;
    size_t GetVoxelCount() const;
    size_t GetKeyFrameCount() const { return mProcessedKFCount; }
    DenseMapperConfig GetConfig() const { return mConfig; }

private:
    struct KeyFrameData
    {
        KeyFrame* pKF;
        cv::Mat rgb;
        cv::Mat depth;
        cv::Mat dynamic_mask;

        KeyFrameData() : pKF(nullptr) {}
    };

    // ===== 核心算法实现 =====
    
    /**
     * 计算几何深度残差 Δd(u) (公式14)
     * @param P_world 世界坐标系下的3D点
     * @param ref_kf 参考关键帧
     * @param observed_depth 当前观测深度
     * @return 几何深度残差，-1表示无效
     */
    float ComputeGeometricResidual(const Eigen::Vector3f& P_world,
                                    const ReferenceKeyFrame& ref_kf,
                                    float observed_depth);
    
    /**
     * 计算几何置信度 P_geo(u) (公式15)
     * @param residual 几何深度残差 Δd(u)
     * @param depth 观测深度 Z_t(u)
     * @return 几何置信度
     */
    float ComputeGeometricConfidence(float residual, float depth);
    
    /**
     * 计算融合静态权重 W_fusion(u) (公式16)
     * @param P_geo 几何置信度
     * @param P_sem 语义概率
     * @return 融合权重
     */
    float ComputeFusionWeight(float P_geo, float P_sem);
    
    /**
     * 非线性映射函数 Ψ(W_fusion) (公式17)
     * 用于抑制低置信度观测的影响
     */
    float PsiFunction(float W_fusion);
    
    /**
     * TSDF更新 (公式17)
     * @param voxel 体素
     * @param sdf_obs 观测的SDF值
     * @param W_fusion 融合静态权重
     * @param color 颜色
     */
    void UpdateTSDF(TSDFVoxel& voxel, float sdf_obs, float W_fusion, 
                    const Eigen::Vector3f& color, long unsigned int kf_id);
    
    /**
     * 更新时空置信度 C_v (公式18)
     * @param voxel 体素
     * @param is_consistent 是否几何一致
     */
    void UpdateConfidence(TSDFVoxel& voxel, bool is_consistent);
    
    /**
     * 从TSDF提取点云（等值面提取）
     */
    void ExtractPointCloud();
    
    /**
     * 统计离群点滤波 (公式19-20)
     */
    void StatisticalOutlierFilter(pcl::PointCloud<pcl::PointXYZRGB>::Ptr& cloud);

    /**
     * 使用单个关键帧的优化位姿处理点云
     */
    void ProcessKeyFrameForRebuild(const KeyFrameData& kfData,
                                   pcl::PointCloud<pcl::PointXYZRGB>::Ptr cloud);
    
    // ===== 辅助函数 =====
    VoxelKey GetVoxelKey(const Eigen::Vector3f& point) const;
    Eigen::Vector3f GetVoxelCenter(const VoxelKey& key) const;
    std::vector<ReferenceKeyFrame> GetReferenceKeyFrames(KeyFrame* pKF);
    void AddReferenceKeyFrame(KeyFrame* pKF, const cv::Mat& depth);
    cv::Mat GetTemporalExtendedMask(const cv::Mat& current_mask);
    void UpdateMaskHistory(const cv::Mat& mask, long unsigned int kf_id);
    float ComputeSemanticProbability(const cv::Mat& mask, const cv::Mat& prob, int u, int v);
    
    // ===== 数据成员 =====
    
    // 全局TSDF体素哈希表
    std::unordered_map<VoxelKey, TSDFVoxel, VoxelKeyHash> mTSDFMap;
    
    // 输出点云
    pcl::PointCloud<pcl::PointXYZRGB>::Ptr mpGlobalCloud;
    
    // 参考关键帧缓存
    std::deque<ReferenceKeyFrame> mReferenceKFs;
    
    // 动态掩膜历史
    std::deque<std::pair<long unsigned int, cv::Mat>> mMaskHistory;

    // 关键帧原始数据缓存（用于最终优化位姿重建）
    std::vector<KeyFrameData> mKeyFrameDataList;
    
    // PCL滤波器
    pcl::VoxelGrid<pcl::PointXYZRGB> mVoxelFilter;
    pcl::StatisticalOutlierRemoval<pcl::PointXYZRGB> mSorFilter;
    
    // 配置参数
    DenseMapperConfig mConfig;
    float mResolution;
    bool mbFilterDynamic;
    float mMinDepth, mMaxDepth;
    int mDownsampleStep;
    float mDepthMapFactor;
    
    // 相机内参
    float fx, fy, cx, cy;
    bool mbCameraInitialized;
    
    // 统计
    size_t mProcessedKFCount;
    
    // 线程安全
    mutable std::mutex mMutexTSDF;
    mutable std::mutex mMutexCloud;
    mutable std::mutex mMutexRefKF;
    mutable std::mutex mMutexHistory;
    mutable std::mutex mMutexKFData;
};

} // namespace ORB_SLAM3

#endif // DENSE_MAPPER_H






