#include "YoloDetect.h"
#include <iostream>
#include <algorithm>

YoloDetection::YoloDetection(const std::string& model_path, bool use_gpu, const std::vector<std::string>& class_names)
    : env(ORT_LOGGING_LEVEL_WARNING, "YOLOv11_ENV"), session(nullptr) {

    class_names_list = class_names;

    Ort::SessionOptions session_options;
    session_options.SetIntraOpNumThreads(1);
    session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

    if (use_gpu) {
        bool trt_success = false;
        
        // 优先尝试 TensorRT 加速（比纯 CUDA 快 2-5x）
        #ifdef USE_TENSORRT
        try {
            OrtTensorRTProviderOptions trt_options{};
            trt_options.device_id = 0;
            trt_options.trt_max_partition_iterations = 1000;  // must be > 0
            trt_options.trt_min_subgraph_size = 1;            // must be > 0
            trt_options.trt_max_workspace_size = 1ULL << 30;  // 1GB workspace
            trt_options.trt_fp16_enable = 1;  // 启用 FP16 加速
            trt_options.trt_engine_cache_enable = 1;  // 缓存 TRT 引擎
            trt_options.trt_engine_cache_path = "./trt_cache";  // 缓存路径
            session_options.AppendExecutionProvider_TensorRT(trt_options);
            // YOLO loaded with TensorRT (FP16)
            trt_success = true;
        } catch (const std::exception& e) {
            // TensorRT failed, falling back to CUDA
        }
        #endif
        
        // TensorRT 失败则回退到 CUDA
        if (!trt_success) {
            try {
                OrtCUDAProviderOptions cuda_options{};
                cuda_options.device_id = 0;
                cuda_options.arena_extend_strategy = 0;  // 减少内存碎片
                cuda_options.cudnn_conv_algo_search = OrtCudnnConvAlgoSearchHeuristic;
                session_options.AppendExecutionProvider_CUDA(cuda_options);
                // YOLO loaded on GPU (CUDA)
            } catch (const std::exception& e) {
                std::cerr << "GPU init failed, YOLO on CPU: " << e.what() << std::endl;
            }
        }
    }

    session = Ort::Session(env, model_path.c_str(), session_options);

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
}

void YoloDetection::preprocess(cv::Mat& image) {
    int input_width = input_dims[3];
    int input_height = input_dims[2];

    // 🔧 恢复为参考项目的各向异性缩放（直接resize）
    scale_factors.width = static_cast<float>(image.cols) / input_width;
    scale_factors.height = static_cast<float>(image.rows) / input_height;

    cv::Mat resized_image;
    cv::resize(image, resized_image, cv::Size(input_width, input_height));
    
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
    const int num_proposals = output_shape[2];
    const int proposal_length = output_shape[1];

    if (proposal_length != 4 + num_classes) {
         throw std::runtime_error("Mismatch between model output channels and number of classes provided.");
    }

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

        // 只保留person类别（class_id=0 in COCO）
        if (max_class_score > conf_threshold && class_id == 0) {
            scores.push_back(max_class_score);
            class_ids.push_back(class_id);

            // YOLO outputs are in xywh format (center_x, center_y, width, height)
            // 🔧 恢复为参考项目的坐标转换（直接缩放）
            float cx = raw_output[0 * num_proposals + i];
            float cy = raw_output[1 * num_proposals + i];
            float w = raw_output[2 * num_proposals + i];
            float h = raw_output[3 * num_proposals + i];

            int left = static_cast<int>((cx - 0.5 * w) * scale_factors.width);
            int top = static_cast<int>((cy - 0.5 * h) * scale_factors.height);
            int width = static_cast<int>(w * scale_factors.width);
            int height = static_cast<int>(h * scale_factors.height);
            
            boxes.emplace_back(left, top, width, height);
        }
    }
    
    std::vector<int> nms_indices;
    cv::dnn::NMSBoxes(boxes, scores, conf_threshold, iou_threshold, nms_indices);
    
    std::vector<Detection> detections;
    for (int idx : nms_indices) {
        detections.emplace_back(Detection{boxes[idx], scores[idx], class_ids[idx]});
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
