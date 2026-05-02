/**
 * main.cpp
 * 
 * 点云SOR滤波工具
 * 
 * 用法: ./process_pointcloud <输入.pcd> <输出.pcd> [--sor-k 50] [--sor-std 1.0]
 */

#include "../include/PointCloudProcessor.h"
#include <iostream>
#include <cstring>

void PrintUsage(const char* name)
{
    std::cout << "\n点云SOR滤波工具\n" << std::endl;
    std::cout << "用法: " << name << " <输入.pcd> <输出.pcd> [选项]\n" << std::endl;
    std::cout << "选项:" << std::endl;
    std::cout << "  --sor-k <int>      邻域点数，默认50" << std::endl;
    std::cout << "  --sor-std <float>  标准差阈值，默认1.0" << std::endl;
    std::cout << "  --help             显示帮助" << std::endl;
    std::cout << "\n示例:" << std::endl;
    std::cout << "  " << name << " DenseMap.pcd DenseMap_filtered.pcd" << std::endl;
    std::cout << "  " << name << " DenseMap.pcd output.pcd --sor-k 30 --sor-std 1.5" << std::endl;
    std::cout << std::endl;
}

int main(int argc, char** argv)
{
    if (argc < 3)
    {
        PrintUsage(argv[0]);
        return 1;
    }
    
    // 检查帮助
    for (int i = 1; i < argc; ++i)
    {
        if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0)
        {
            PrintUsage(argv[0]);
            return 0;
        }
    }
    
    std::string input_file = argv[1];
    std::string output_file = argv[2];
    
    // 解析参数
    ProcessorConfig config;
    for (int i = 3; i < argc; ++i)
    {
        if (strcmp(argv[i], "--sor-k") == 0 && i + 1 < argc)
        {
            config.sor_mean_k = std::stoi(argv[++i]);
        }
        else if (strcmp(argv[i], "--sor-std") == 0 && i + 1 < argc)
        {
            config.sor_stddev_thresh = std::stof(argv[++i]);
        }
    }
    
    std::cout << "\n========== SOR滤波处理 ==========" << std::endl;
    std::cout << "输入: " << input_file << std::endl;
    std::cout << "输出: " << output_file << std::endl;
    std::cout << "参数: K=" << config.sor_mean_k << ", std=" << config.sor_stddev_thresh << std::endl;
    std::cout << "==================================" << std::endl;
    
    // 处理
    PointCloudProcessor processor(config);
    
    if (!processor.LoadCloud(input_file))
        return 1;
    
    processor.Process();
    
    if (!processor.SaveCloud(output_file))
        return 1;
    
    // 统计
    float ratio = 100.0f * processor.GetOutputSize() / processor.GetInputSize();
    std::cout << "\n========== 完成 ==========" << std::endl;
    std::cout << "输入: " << processor.GetInputSize() << " 点" << std::endl;
    std::cout << "输出: " << processor.GetOutputSize() << " 点" << std::endl;
    std::cout << "保留: " << ratio << "%" << std::endl;
    std::cout << "===========================" << std::endl;
    
    return 0;
}
