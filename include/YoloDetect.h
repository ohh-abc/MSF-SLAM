#ifndef YOLODETECT_H
#define YOLODETECT_H

#include <opencv2/opencv.hpp>
#include <onnxruntime_cxx_api.h>
#include <vector>
#include <string>
#include <map>
#include "InferenceConfig.h"

struct Detection {
    cv::Rect box;
    float score;
    int class_id;
};

class YoloDetection
{
public:
    YoloDetection(const std::string& model_path, const InferenceConfig& config,
                  const std::vector<std::string>& class_names);
    ~YoloDetection() = default;
    
    std::vector<Detection> detect(cv::Mat& image, float conf_threshold = 0.25f, float iou_threshold = 0.45f);
    const std::vector<std::string>& classNames() const { return class_names_list; }
    
private:
    void preprocess(cv::Mat& image);
    std::vector<Detection> postprocess(Ort::Value& output_tensor, float conf_threshold, float iou_threshold);
    
    Ort::Env env;
    Ort::Session session{nullptr};
    std::vector<std::string> input_node_names;
    std::vector<std::string> output_node_names;
    std::vector<int64_t> input_dims;
    std::vector<float> input_image;
    std::vector<std::string> class_names_list;
    float resize_scale = 1.0f;
    cv::Point padding;
    cv::Size original_size;
};

#endif
