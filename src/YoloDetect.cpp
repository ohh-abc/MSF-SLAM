#include "YoloDetect.h"
#include "OnnxSession.h"
#include <iostream>
#include <algorithm>
#include <cmath>
#include <regex>
#include <stdexcept>

YoloDetection::YoloDetection(const std::string& model_path, const InferenceConfig& config,
                             const std::vector<std::string>& class_names)
    : env(ORT_LOGGING_LEVEL_WARNING, "YOLO_ENV"), session(nullptr) {

    class_names_list = class_names;

    session = CreateInferenceSession(env, model_path, config, "YOLO");

    // Get input/output names (ONNX Runtime returns const char*)
    Ort::AllocatorWithDefaultOptions allocator;
    size_t num_input_nodes = session.GetInputCount();
    for (size_t i = 0; i < num_input_nodes; i++) {
        auto input_name = session.GetInputNameAllocated(i, allocator);
        input_node_names.push_back(std::string(input_name.get()));
    }
    
    size_t num_output_nodes = session.GetOutputCount();
    for (size_t i = 0; i < num_output_nodes; i++) {
        auto output_name = session.GetOutputNameAllocated(i, allocator);
        output_node_names.push_back(std::string(output_name.get()));
    }
    
    Ort::TypeInfo input_type_info = session.GetInputTypeInfo(0);
    auto input_tensor_info = input_type_info.GetTensorTypeAndShapeInfo();
    input_dims = input_tensor_info.GetShape();
    if (num_input_nodes != 1 || num_output_nodes != 1 ||
        input_tensor_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
        input_dims.size() != 4 || input_dims[0] != 1 || input_dims[1] != 3 ||
        input_dims[2] <= 0 || input_dims[3] <= 0) {
        throw std::runtime_error("YOLO requires a static float32 [1,3,H,W] ONNX input and one detection output.");
    }

    // Ultralytics exports the training class IDs in the ONNX 'names' metadata.
    auto metadata = session.GetModelMetadata();
    auto names = metadata.LookupCustomMetadataMapAllocated("names", allocator);
    if (names && names.get()[0]) {
        const std::string serialized_names(names.get());
        const std::regex entry(R"re(["']?([0-9]+)["']?\s*:\s*["']([^"']+)["'])re");
        std::map<int, std::string> parsed_names;
        for (auto it = std::sregex_iterator(serialized_names.begin(), serialized_names.end(), entry);
             it != std::sregex_iterator(); ++it) {
            parsed_names.emplace(std::stoi((*it)[1].str()), (*it)[2].str());
        }
        if (parsed_names.empty()) {
            throw std::runtime_error("Cannot parse YOLO class names from ONNX metadata.");
        }
        class_names_list.clear();
        for (const auto& entry : parsed_names) {
            if (entry.first != static_cast<int>(class_names_list.size())) {
                throw std::runtime_error("YOLO class IDs must be contiguous and start at zero.");
            }
            class_names_list.push_back(entry.second);
        }
    }

    auto output_info = session.GetOutputTypeInfo(0);
    auto output_tensor_info = output_info.GetTensorTypeAndShapeInfo();
    const auto output_dims = output_tensor_info.GetShape();
    // Some exporters strip metadata; retain the dataset's three-class mapping.
    if ((!names || !names.get()[0]) && output_dims.size() == 3 && output_dims[1] == 7) {
        class_names_list = {"person", "cat", "dog"};
    }
    if (output_tensor_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
        output_dims.size() != 3 || output_dims[0] != 1 ||
        output_dims[1] != 4 + static_cast<int64_t>(class_names_list.size()) || output_dims[2] <= 0) {
        throw std::runtime_error("YOLO requires float32 [1,4+classes,N] output (export with nms=False) matching its class names.");
    }
    std::cout << "YOLO model: " << model_path << " (" << class_names_list.size() << " classes)" << std::endl;
}

void YoloDetection::preprocess(cv::Mat& image) {
    int input_width = input_dims[3];
    int input_height = input_dims[2];

    if (image.empty() || image.type() != CV_8UC3) {
        throw std::invalid_argument("YOLO expects a nonempty 8-bit BGR image.");
    }
    original_size = image.size();
    resize_scale = std::min(static_cast<float>(input_width) / image.cols,
                            static_cast<float>(input_height) / image.rows);
    const int resized_width = std::min(input_width, static_cast<int>(std::round(image.cols * resize_scale)));
    const int resized_height = std::min(input_height, static_cast<int>(std::round(image.rows * resize_scale)));
    padding = cv::Point((input_width - resized_width) / 2, (input_height - resized_height) / 2);

    cv::Mat resized_image;
    cv::resize(image, resized_image, cv::Size(resized_width, resized_height));
    cv::copyMakeBorder(resized_image, resized_image, padding.y,
                       input_height - resized_height - padding.y, padding.x,
                       input_width - resized_width - padding.x, cv::BORDER_CONSTANT,
                       cv::Scalar(114, 114, 114));
    
    cv::Mat float_image;
    resized_image.convertTo(float_image, CV_32F, 1.0 / 255.0);

    input_image.resize(input_width * input_height * 3);
    
    // BGR to RGB conversion during split
    cv::split(float_image, std::vector<cv::Mat>{
        cv::Mat(input_height, input_width, CV_32F, &input_image[2 * input_width * input_height]),
        cv::Mat(input_height, input_width, CV_32F, &input_image[1 * input_width * input_height]),
        cv::Mat(input_height, input_width, CV_32F, &input_image[0 * input_width * input_height])
    });
}

std::vector<Detection> YoloDetection::postprocess(Ort::Value& output_tensor, float conf_threshold, float iou_threshold) {
    auto output_shape = output_tensor.GetTensorTypeAndShapeInfo().GetShape();
    const int num_classes = class_names_list.size();
    if (output_shape.size() != 3 || output_shape[0] != 1 ||
        output_shape[1] != 4 + num_classes || output_shape[2] <= 0) {
        throw std::runtime_error("Unexpected YOLO detection output shape.");
    }
    const int num_proposals = output_shape[2];

    const float* raw_output = output_tensor.GetTensorData<float>();

    std::vector<cv::Rect> boxes;
    std::vector<float> scores;
    std::vector<int> class_ids;

    for (int i = 0; i < num_proposals; ++i) {
        float max_class_score = 0.0f;
        int class_id = -1;
        
        for (int j = 0; j < num_classes; ++j) {
            float score = raw_output[(4 + j) * num_proposals + i];
            if (score > max_class_score) {
                max_class_score = score;
                class_id = j;
            }
        }

        if (max_class_score > conf_threshold && class_id >= 0) {
            // YOLO outputs are in xywh format (center_x, center_y, width, height)
            float cx = raw_output[0 * num_proposals + i];
            float cy = raw_output[1 * num_proposals + i];
            float w = raw_output[2 * num_proposals + i];
            float h = raw_output[3 * num_proposals + i];

            if (!std::isfinite(cx) || !std::isfinite(cy) || !std::isfinite(w) || !std::isfinite(h) || w <= 0 || h <= 0) continue;
            const int left = static_cast<int>(std::floor(std::clamp((cx - 0.5f * w - padding.x) / resize_scale, 0.0f, static_cast<float>(original_size.width))));
            const int top = static_cast<int>(std::floor(std::clamp((cy - 0.5f * h - padding.y) / resize_scale, 0.0f, static_cast<float>(original_size.height))));
            const int right = static_cast<int>(std::ceil(std::clamp((cx + 0.5f * w - padding.x) / resize_scale, 0.0f, static_cast<float>(original_size.width))));
            const int bottom = static_cast<int>(std::ceil(std::clamp((cy + 0.5f * h - padding.y) / resize_scale, 0.0f, static_cast<float>(original_size.height))));
            if (right <= left || bottom <= top) continue;
            boxes.emplace_back(left, top, right - left, bottom - top);
            scores.push_back(max_class_score);
            class_ids.push_back(class_id);
        }
    }
    
    // Suppress boxes within each class so overlapping person/cat/dog survive.
    std::vector<Detection> detections;
    for (int class_id = 0; class_id < num_classes; ++class_id) {
        std::vector<cv::Rect> class_boxes;
        std::vector<float> class_scores;
        for (size_t i = 0; i < boxes.size(); ++i) {
            if (class_ids[i] == class_id) {
                class_boxes.push_back(boxes[i]);
                class_scores.push_back(scores[i]);
            }
        }
        std::vector<int> nms_indices;
        cv::dnn::NMSBoxes(class_boxes, class_scores, conf_threshold, iou_threshold, nms_indices);
        for (int idx : nms_indices) {
            detections.emplace_back(Detection{class_boxes[idx], class_scores[idx], class_id});
        }
    }

    return detections;
}

std::vector<Detection> YoloDetection::detect(cv::Mat& image, float conf_threshold, float iou_threshold) {
    preprocess(image);

    auto memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(memory_info, input_image.data(), input_image.size(), input_dims.data(), input_dims.size());

    std::vector<const char*> input_names_char;
    input_names_char.reserve(input_node_names.size());
    for (const auto& name : input_node_names) {
        input_names_char.push_back(name.c_str());
    }

    std::vector<const char*> output_names_char;
    output_names_char.reserve(output_node_names.size());
    for (const auto& name : output_node_names) {
        output_names_char.push_back(name.c_str());
    }

    auto output_tensors = session.Run(Ort::RunOptions{nullptr}, input_names_char.data(), &input_tensor, input_names_char.size(), output_names_char.data(), output_names_char.size());

    return postprocess(output_tensors[0], conf_threshold, iou_threshold);
}
