#pragma once
#include <opencv2/opencv.hpp>
#include <onnxruntime_cxx_api.h>
#include <string>
#include <vector>
#include "InferenceConfig.h"

class SAM2 {
public:
    SAM2(const std::string& encoder_path, const std::string& decoder_path,
         const InferenceConfig& config = {});
    
    bool setImage(const cv::Mat& image);
    cv::Mat predict(const cv::Rect& box_prompt);
    cv::Mat predictWithConfidence(const cv::Rect& box_prompt);  // 返回置信度图（CV_32F，0-1）

private:
    void preprocess(const cv::Mat& image);

    Ort::Env env;
    Ort::Session encoder_session;
    Ort::Session decoder_session;
    Ort::AllocatorWithDefaultOptions allocator;

    std::vector<int64_t> input_dims;
    std::vector<float> input_image;
    
    std::vector<Ort::Value> encoder_outputs;
    cv::Size original_image_size;
    cv::Mat original_image_bgr;  // 保存原图用于调试
};
