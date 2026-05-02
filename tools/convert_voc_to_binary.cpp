/**
 * 词典转换工具：将 ORBvoc.txt 转换为二进制格式 ORBvoc.bin
 * 用法：./convert_voc_to_binary ORBvoc.txt ORBvoc.bin
 */

#include <iostream>
#include <string>
#include <chrono>
#include "ORBVocabulary.h"

using namespace std;

int main(int argc, char **argv)
{
    if(argc != 3)
    {
        cerr << endl << "用法: ./convert_voc_to_binary <input_vocab.txt> <output_vocab.bin>" << endl;
        cerr << "示例: ./convert_voc_to_binary Vocabulary/ORBvoc.txt Vocabulary/ORBvoc.bin" << endl;
        return 1;
    }

    string input_file = argv[1];
    string output_file = argv[2];

    cout << "=====================================" << endl;
    cout << "ORB 词典转换工具" << endl;
    cout << "=====================================" << endl;
    cout << "输入文件: " << input_file << endl;
    cout << "输出文件: " << output_file << endl;
    cout << endl;

    // 创建词典对象
    ORB_SLAM3::ORBVocabulary voc;

    // 加载文本格式词典
    cout << "正在加载文本格式词典..." << endl;
    auto start_load = chrono::steady_clock::now();
    
    bool bVocLoad = voc.loadFromTextFile(input_file);
    
    auto end_load = chrono::steady_clock::now();
    double load_time = chrono::duration_cast<chrono::duration<double>>(end_load - start_load).count();

    if(!bVocLoad)
    {
        cerr << "错误: 无法加载词典文件 " << input_file << endl;
        return 1;
    }
    
    cout << "✅ 文本格式词典加载成功! 耗时: " << load_time << " 秒" << endl;
    cout << "词典大小: " << voc.size() << " 个视觉单词" << endl;
    cout << endl;

    // 保存为二进制格式（真正的二进制序列化）
    cout << "正在保存为二进制格式..." << endl;
    auto start_save = chrono::steady_clock::now();
    
    voc.saveToBinaryFile(output_file);  // 自定义二进制格式
    
    auto end_save = chrono::steady_clock::now();
    double save_time = chrono::duration_cast<chrono::duration<double>>(end_save - start_save).count();
    
    cout << "✅ 二进制格式词典保存成功! 耗时: " << save_time << " 秒" << endl;
    cout << endl;

    // 验证：重新加载二进制格式
    cout << "验证二进制格式..." << endl;
    ORB_SLAM3::ORBVocabulary voc_bin;
    
    auto start_verify = chrono::steady_clock::now();
    bool bBinLoad = voc_bin.loadFromBinaryFile(output_file);
    auto end_verify = chrono::steady_clock::now();
    double verify_time = chrono::duration_cast<chrono::duration<double>>(end_verify - start_verify).count();
    
    if (!bBinLoad) {
        cerr << "错误: 二进制格式验证失败!" << endl;
        return 1;
    }
    
    cout << "✅ 二进制格式验证成功! 耗时: " << verify_time << " 秒" << endl;
    cout << "词典大小: " << voc_bin.size() << " 个视觉单词" << endl;
    cout << endl;

    // 性能对比
    cout << "=====================================" << endl;
    cout << "性能对比:" << endl;
    cout << "=====================================" << endl;
    cout << "文本格式加载时间: " << load_time << " 秒" << endl;
    cout << "压缩格式加载时间: " << verify_time << " 秒" << endl;
    cout << "提速: " << (load_time / verify_time) << " 倍" << endl;
    cout << "=====================================" << endl;
    cout << endl;
    cout << "✅ 转换完成！现在可以使用 " << output_file << " 了" << endl;
    cout << "建议：修改运行脚本，将词典路径改为压缩格式文件" << endl;

    return 0;
}

