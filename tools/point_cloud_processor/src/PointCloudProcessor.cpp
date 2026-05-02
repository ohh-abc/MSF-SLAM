/**
 * PointCloudProcessor.cpp
 * 
 * SOR滤波实现
 */

#include "../include/PointCloudProcessor.h"
#include <iostream>
#include <chrono>

PointCloudProcessor::PointCloudProcessor(const ProcessorConfig& config)
    : mConfig(config)
{
    mpInputCloud.reset(new PointCloudT());
    mpOutputCloud.reset(new PointCloudT());
}

bool PointCloudProcessor::LoadCloud(const std::string& filename)
{
    std::cout << "[加载] " << filename << std::endl;
    
    if (pcl::io::loadPCDFile<PointT>(filename, *mpInputCloud) == -1)
    {
        std::cerr << "[错误] 无法读取文件: " << filename << std::endl;
        return false;
    }
    
    std::cout << "[加载] 成功，点数: " << mpInputCloud->size() << std::endl;
    return true;
}

void PointCloudProcessor::Process()
{
    if (!mpInputCloud || mpInputCloud->empty())
    {
        std::cerr << "[错误] 输入点云为空" << std::endl;
        return;
    }
    
    std::cout << "\n[SOR滤波] K=" << mConfig.sor_mean_k 
              << ", std=" << mConfig.sor_stddev_thresh << std::endl;
    
    auto start = std::chrono::steady_clock::now();
    
    pcl::StatisticalOutlierRemoval<PointT> sor;
    sor.setInputCloud(mpInputCloud);
    sor.setMeanK(mConfig.sor_mean_k);
    sor.setStddevMulThresh(mConfig.sor_stddev_thresh);
    sor.filter(*mpOutputCloud);
    
    auto end = std::chrono::steady_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
    
    size_t removed = mpInputCloud->size() - mpOutputCloud->size();
    std::cout << "[SOR滤波] " << mpInputCloud->size() << " -> " << mpOutputCloud->size() 
              << " (移除 " << removed << " 点, 耗时 " << duration << "ms)" << std::endl;
}

bool PointCloudProcessor::SaveCloud(const std::string& filename)
{
    if (!mpOutputCloud || mpOutputCloud->empty())
    {
        std::cerr << "[错误] 输出点云为空" << std::endl;
        return false;
    }
    
    std::cout << "[保存] " << filename << std::endl;
    
    if (pcl::io::savePCDFileASCII(filename, *mpOutputCloud) == -1)
    {
        std::cerr << "[错误] 无法保存文件" << std::endl;
        return false;
    }
    
    std::cout << "[保存] 成功，点数: " << mpOutputCloud->size() << std::endl;
    return true;
}
