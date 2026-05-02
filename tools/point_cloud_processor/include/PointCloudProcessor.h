/**
 * PointCloudProcessor.h
 * 
 * 点云后处理器 - SOR滤波去除离群点
 */

#ifndef POINT_CLOUD_PROCESSOR_H
#define POINT_CLOUD_PROCESSOR_H

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/io/pcd_io.h>
#include <pcl/filters/statistical_outlier_removal.h>
#include <string>

/**
 * SOR滤波配置
 */
struct ProcessorConfig
{
    int sor_mean_k = 50;              // 邻域点数
    float sor_stddev_thresh = 1.0f;   // 标准差阈值
};

/**
 * 点云处理器
 */
class PointCloudProcessor
{
public:
    using PointT = pcl::PointXYZRGB;
    using PointCloudT = pcl::PointCloud<PointT>;
    
    PointCloudProcessor(const ProcessorConfig& config = ProcessorConfig());
    
    // 加载点云
    bool LoadCloud(const std::string& filename);
    
    // SOR滤波处理
    void Process();
    
    // 保存点云
    bool SaveCloud(const std::string& filename);
    
    // 获取点数
    size_t GetInputSize() const { return mpInputCloud ? mpInputCloud->size() : 0; }
    size_t GetOutputSize() const { return mpOutputCloud ? mpOutputCloud->size() : 0; }

private:
    ProcessorConfig mConfig;
    PointCloudT::Ptr mpInputCloud;
    PointCloudT::Ptr mpOutputCloud;
};

#endif // POINT_CLOUD_PROCESSOR_H
