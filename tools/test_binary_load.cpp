/**
 * 测试二进制词典加载
 */

#include <iostream>
#include <chrono>
#include "ORBVocabulary.h"

using namespace std;

int main(int argc, char **argv)
{
    if(argc != 2)
    {
        cerr << "用法: ./test_binary_load <vocab.bin>" << endl;
        return 1;
    }

    string vocab_file = argv[1];

    cout << "测试二进制词典加载..." << endl;
    cout << "文件: " << vocab_file << endl;

    ORB_SLAM3::ORBVocabulary voc;

    auto start = chrono::steady_clock::now();
    bool success = voc.loadFromBinaryFile(vocab_file);
    auto end = chrono::steady_clock::now();

    double time_taken = chrono::duration_cast<chrono::duration<double>>(end - start).count();

    if (!success) {
        cerr << "❌ 加载失败!" << endl;
        return 1;
    }

    cout << "✅ 加载成功!" << endl;
    cout << "耗时: " << time_taken << " 秒" << endl;
    cout << "词典大小: " << voc.size() << " 个视觉单词" << endl;

    return 0;
}

