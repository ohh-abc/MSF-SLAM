#include "SAM2.hpp"
#include <iostream>
#include <vector>
#include <cstring>

SAM2::SAM2(const std::string& encoder_path, const std::string& decoder_path, bool use_gpu)
    : env(ORT_LOGGING_LEVEL_WARNING, "SAM2_ENV"), encoder_session(nullptr), decoder_session(nullptr) {
    
    Ort::SessionOptions session_options;
    
    // 优化配置 - 减少警告并提升性能
    session_options.SetIntraOpNumThreads(4);  // 增加线程数提升性能
    session_options.SetInterOpNumThreads(2);  // 适度并行
    session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);  // 启用所有优化
    session_options.SetExecutionMode(ExecutionMode::ORT_PARALLEL);  // 并行执行提升性能
    
    // 设置日志级别减少警告输出
    session_options.SetLogSeverityLevel(2);  // 只显示错误和警告
    
    if (use_gpu) {
        bool trt_success = false;
        
        // 优先尝试 TensorRT 加速（SAM2 encoder 特别吃 GPU，TRT 能显著加速）
        #ifdef USE_TENSORRT
        try {
            OrtTensorRTProviderOptions trt_options{};
            trt_options.device_id = 0;
            trt_options.trt_max_partition_iterations = 1000;  // must be > 0
            trt_options.trt_min_subgraph_size = 1;            // must be > 0
            trt_options.trt_max_workspace_size = 2ULL << 30;  // 2GB workspace (SAM2需要更大)
            trt_options.trt_fp16_enable = 1;  // FP16 加速
            trt_options.trt_engine_cache_enable = 1;  // 缓存引擎（首次运行慢，之后快）
            trt_options.trt_engine_cache_path = "./trt_cache";
            session_options.AppendExecutionProvider_TensorRT(trt_options);
            // SAM2 loaded with TensorRT (FP16)
            trt_success = true;
        } catch (const std::exception& e) {
            // TensorRT failed for SAM2, falling back to CUDA
        }
        #endif
        
        // TensorRT 失败则回退到 CUDA
        if (!trt_success) {
            OrtCUDAProviderOptions cuda_options{};
            cuda_options.device_id = 0;
            cuda_options.cudnn_conv_algo_search = OrtCudnnConvAlgoSearchHeuristic;
            cuda_options.do_copy_in_default_stream = 0;
            cuda_options.arena_extend_strategy = 0;
            session_options.AppendExecutionProvider_CUDA(cuda_options);
            // SAM2 loaded on GPU (CUDA)
        }
    }
    
    encoder_session = Ort::Session(env, encoder_path.c_str(), session_options);
    decoder_session = Ort::Session(env, decoder_path.c_str(), session_options);
}

void SAM2::preprocess(const cv::Mat& image) {
    original_image_size = image.size();
    original_image_bgr = image.clone();  // 保存原图用于调试
    
    // ============================================================
    // 🔧 恢复：直接缩放（各向异性），去除padding逻辑
    // ============================================================
    const int target_size = 1024;
    
    cv::Mat resized_image;
    cv::resize(image, resized_image, cv::Size(target_size, target_size));
    
    // SAM2 标准归一化参数
    cv::Mat float_image;
    resized_image.convertTo(float_image, CV_32F);
    
    // SAM2 归一化参数（BGR 顺序，因为 OpenCV 默认是 BGR）
    cv::Scalar mean(123.675, 116.28, 103.53);
    cv::Scalar std(58.395, 57.12, 57.375);
    float_image -= mean;
    cv::divide(float_image, std, float_image);
    
    // Convert to CHW format
    input_image.resize(target_size * target_size * 3);
    input_dims = {1, 3, target_size, target_size};
    
    // BGR -> RGB 转换
    cv::split(float_image, std::vector<cv::Mat>{
        cv::Mat(target_size, target_size, CV_32F, &input_image[2 * target_size * target_size]),
        cv::Mat(target_size, target_size, CV_32F, &input_image[1 * target_size * target_size]),
        cv::Mat(target_size, target_size, CV_32F, &input_image[0 * target_size * target_size])
    });
}

bool SAM2::setImage(const cv::Mat& image) {
    preprocess(image);
    
    auto memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        memory_info, input_image.data(), input_image.size(), 
        input_dims.data(), input_dims.size());
    
    const char* encoder_input_names[] = {"image"}; 
    const char* encoder_output_names[] = {"pix_feat", "high_res_feat0", "high_res_feat1", "vision_feats", "vision_pos_embed"}; 

    try {
        encoder_outputs = encoder_session.Run(
            Ort::RunOptions{nullptr}, 
            encoder_input_names, &input_tensor, 1, 
            encoder_output_names, 5);
        return true;
    } catch (const Ort::Exception& e) {
        std::cerr << "ONNX Runtime error during image encoding: " << e.what() << std::endl;
        encoder_outputs.clear();
        return false;
    }
}

cv::Mat SAM2::predict(const cv::Rect& box_prompt) {
    if (encoder_outputs.empty()) {
        throw std::runtime_error("Image features are not set. Call setImage() first.");
    }
    
    auto memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

    // 🔧 恢复：直接缩放坐标计算（各向异性）
    float scale_x = 1024.0f / static_cast<float>(original_image_size.width);
    float scale_y = 1024.0f / static_cast<float>(original_image_size.height);

    float point_coords_data[4] = {
        static_cast<float>(box_prompt.x) * scale_x,
        static_cast<float>(box_prompt.y) * scale_y,
        static_cast<float>(box_prompt.x + box_prompt.width) * scale_x,
        static_cast<float>(box_prompt.y + box_prompt.height) * scale_y
    };
    std::vector<int64_t> point_dims = {1, 2, 2};
    Ort::Value point_coords_tensor = Ort::Value::CreateTensor<float>(
        memory_info, point_coords_data, 4, point_dims.data(), point_dims.size());

    // Labels: 2 for box top-left, 3 for box bottom-right
    float point_labels_data[2] = {2.0f, 3.0f};
    std::vector<int64_t> label_dims = {1, 2};
    Ort::Value point_labels_tensor = Ort::Value::CreateTensor<float>(
        memory_info, point_labels_data, 2, label_dims.data(), label_dims.size());

    // Get data pointers from encoder outputs
    const float* pix_feat_data = encoder_outputs[0].GetTensorData<float>();
    auto pix_feat_shape = encoder_outputs[0].GetTensorTypeAndShapeInfo().GetShape();
    size_t pix_feat_size = encoder_outputs[0].GetTensorTypeAndShapeInfo().GetElementCount();

    const float* high_res_feat0_data = encoder_outputs[1].GetTensorData<float>();
    auto high_res_feat0_shape = encoder_outputs[1].GetTensorTypeAndShapeInfo().GetShape();
    size_t high_res_feat0_size = encoder_outputs[1].GetTensorTypeAndShapeInfo().GetElementCount();

    const float* high_res_feat1_data = encoder_outputs[2].GetTensorData<float>();
    auto high_res_feat1_shape = encoder_outputs[2].GetTensorTypeAndShapeInfo().GetShape();
    size_t high_res_feat1_size = encoder_outputs[2].GetTensorTypeAndShapeInfo().GetElementCount();

    // Wrap encoder features as CPU tensors (compatible and previously working)
    Ort::Value pix_feat_tensor = Ort::Value::CreateTensor<float>(
        memory_info, const_cast<float*>(pix_feat_data), pix_feat_size,
        pix_feat_shape.data(), pix_feat_shape.size());

    Ort::Value high_res_feat0_tensor = Ort::Value::CreateTensor<float>(
        memory_info, const_cast<float*>(high_res_feat0_data), high_res_feat0_size,
        high_res_feat0_shape.data(), high_res_feat0_shape.size());

    Ort::Value high_res_feat1_tensor = Ort::Value::CreateTensor<float>(
        memory_info, const_cast<float*>(high_res_feat1_data), high_res_feat1_size,
        high_res_feat1_shape.data(), high_res_feat1_shape.size());
    
    // Prepare decoder inputs
    std::vector<Ort::Value> decoder_inputs;
    decoder_inputs.push_back(std::move(point_coords_tensor));
    decoder_inputs.push_back(std::move(point_labels_tensor));
    decoder_inputs.push_back(std::move(pix_feat_tensor));
    decoder_inputs.push_back(std::move(high_res_feat0_tensor));
    decoder_inputs.push_back(std::move(high_res_feat1_tensor));
    
    const char* decoder_input_names[] = {
        "point_coords", "point_labels", "image_embed", "high_res_feats_0", "high_res_feats_1"
    };
    const char* decoder_output_names[] = {"obj_ptr", "mask_for_mem", "pred_mask"};

    try {
        auto output_tensors = decoder_session.Run(
            Ort::RunOptions{nullptr}, 
            decoder_input_names, decoder_inputs.data(), decoder_inputs.size(), 
            decoder_output_names, 3);
        
        const float* mask_raw = output_tensors[2].GetTensorData<float>();
        auto mask_shape = output_tensors[2].GetTensorTypeAndShapeInfo().GetShape();
        
        cv::Mat mask(mask_shape[2], mask_shape[3], CV_32F, (void*)mask_raw);
        
        // 1. 直接resize回原图
        cv::Mat resized_mask;
        cv::resize(mask, resized_mask, original_image_size, 0, 0, cv::INTER_LINEAR);

        // ===== 保存SAM2原始掩膜与原图叠加效果用于调试 =====
        static int sam2_raw_frame_id = 0;
        static bool save_raw_enabled = false;  // 禁用调试保存
        if (save_raw_enabled && !original_image_bgr.empty()) {
            static bool dir_created = false;
            if (!dir_created) {
                system("mkdir -p sam2_raw_before_shift");
                dir_created = true;
            }
            // 先二值化
            cv::Mat raw_binary;
            cv::threshold(resized_mask, raw_binary, 0.0, 255, cv::THRESH_BINARY);
            raw_binary.convertTo(raw_binary, CV_8U);
            
            // 叠加到原图上（红色半透明）
            cv::Mat overlay = original_image_bgr.clone();
            cv::Mat mask_colored = cv::Mat::zeros(overlay.size(), CV_8UC3);
            mask_colored.setTo(cv::Scalar(0, 0, 255), raw_binary);  // 红色
            cv::addWeighted(overlay, 0.6, mask_colored, 0.4, 0, overlay);
            
            // 绘制掩膜轮廓（绿色）方便看边界
            std::vector<std::vector<cv::Point>> contours;
            cv::findContours(raw_binary, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
            cv::drawContours(overlay, contours, -1, cv::Scalar(0, 255, 0), 2);
            
            std::string filename = "sam2_raw_before_shift/frame_" + std::to_string(sam2_raw_frame_id) + "_overlay.png";
//             // cv::imwrite(filename, overlay);
            
            // 同时保存YOLO bbox用于对比
            // SAM2 debug mask saving enabled
            sam2_raw_frame_id++;
        }
        // ===== 保存结束 =====

        // 2. 🔧 改进：掩膜精细化处理
        cv::Mat final_mask = resized_mask.clone();

        // 二值化（阈值0.0，SAM2输出logits）
        cv::Mat binary_mask;
        cv::threshold(final_mask, binary_mask, 0.0, 255, cv::THRESH_BINARY);
        binary_mask.convertTo(binary_mask, CV_8U);
        
        // 形态学操作优化掩膜边界
        // 1. 轻微腐蚀去除SAM2边缘噪声
        cv::Mat kernel_erode = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(3, 3));
        cv::erode(binary_mask, binary_mask, kernel_erode);
        
        // 2. 膨胀恢复尺寸（并稍微扩展以覆盖边缘特征点）
        cv::Mat kernel_dilate = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5));
        cv::dilate(binary_mask, binary_mask, kernel_dilate);
        
        // 3. 闭操作填补小孔洞
        cv::Mat kernel_close = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(7, 7));
        cv::morphologyEx(binary_mask, binary_mask, cv::MORPH_CLOSE, kernel_close);
        
        return binary_mask;
        
    } catch (const Ort::Exception& e) {
        std::cerr << "ONNX Runtime error during decoding: " << e.what() << std::endl;
        return cv::Mat();
    }
}

cv::Mat SAM2::predictWithConfidence(const cv::Rect& box_prompt) {
    if (encoder_outputs.empty()) {
        throw std::runtime_error("Image features are not set. Call setImage() first.");
    }
    
    auto memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

    // 直接resize对应的各向异性缩放
    float scale_x = 1024.0f / static_cast<float>(original_image_size.width);
    float scale_y = 1024.0f / static_cast<float>(original_image_size.height);

    float point_coords_data[4] = {
        static_cast<float>(box_prompt.x) * scale_x,
        static_cast<float>(box_prompt.y) * scale_y,
        static_cast<float>(box_prompt.x + box_prompt.width) * scale_x,
        static_cast<float>(box_prompt.y + box_prompt.height) * scale_y
    };
    std::vector<int64_t> point_dims = {1, 2, 2};
    Ort::Value point_coords_tensor = Ort::Value::CreateTensor<float>(
        memory_info, point_coords_data, 4, point_dims.data(), point_dims.size());

    // Labels: 2 for box top-left, 3 for box bottom-right
    float point_labels_data[2] = {2.0f, 3.0f};
    std::vector<int64_t> label_dims = {1, 2};
    Ort::Value point_labels_tensor = Ort::Value::CreateTensor<float>(
        memory_info, point_labels_data, 2, label_dims.data(), label_dims.size());

    // Get data pointers from encoder outputs
    const float* pix_feat_data = encoder_outputs[0].GetTensorData<float>();
    auto pix_feat_shape = encoder_outputs[0].GetTensorTypeAndShapeInfo().GetShape();
    size_t pix_feat_size = encoder_outputs[0].GetTensorTypeAndShapeInfo().GetElementCount();

    const float* high_res_feat0_data = encoder_outputs[1].GetTensorData<float>();
    auto high_res_feat0_shape = encoder_outputs[1].GetTensorTypeAndShapeInfo().GetShape();
    size_t high_res_feat0_size = encoder_outputs[1].GetTensorTypeAndShapeInfo().GetElementCount();

    const float* high_res_feat1_data = encoder_outputs[2].GetTensorData<float>();
    auto high_res_feat1_shape = encoder_outputs[2].GetTensorTypeAndShapeInfo().GetShape();
    size_t high_res_feat1_size = encoder_outputs[2].GetTensorTypeAndShapeInfo().GetElementCount();

    // Wrap encoder features as CPU tensors
    Ort::Value pix_feat_tensor = Ort::Value::CreateTensor<float>(
        memory_info, const_cast<float*>(pix_feat_data), pix_feat_size,
        pix_feat_shape.data(), pix_feat_shape.size());

    Ort::Value high_res_feat0_tensor = Ort::Value::CreateTensor<float>(
        memory_info, const_cast<float*>(high_res_feat0_data), high_res_feat0_size,
        high_res_feat0_shape.data(), high_res_feat0_shape.size());

    Ort::Value high_res_feat1_tensor = Ort::Value::CreateTensor<float>(
        memory_info, const_cast<float*>(high_res_feat1_data), high_res_feat1_size,
        high_res_feat1_shape.data(), high_res_feat1_shape.size());
    
    // Prepare decoder inputs
    std::vector<Ort::Value> decoder_inputs;
    decoder_inputs.push_back(std::move(point_coords_tensor));
    decoder_inputs.push_back(std::move(point_labels_tensor));
    decoder_inputs.push_back(std::move(pix_feat_tensor));
    decoder_inputs.push_back(std::move(high_res_feat0_tensor));
    decoder_inputs.push_back(std::move(high_res_feat1_tensor));
    
    const char* decoder_input_names[] = {
        "point_coords", "point_labels", "image_embed", "high_res_feats_0", "high_res_feats_1"
    };
    const char* decoder_output_names[] = {"obj_ptr", "mask_for_mem", "pred_mask"};

    try {
        auto output_tensors = decoder_session.Run(
            Ort::RunOptions{nullptr}, 
            decoder_input_names, decoder_inputs.data(), decoder_inputs.size(), 
            decoder_output_names, 3);
        
        const float* mask_raw = output_tensors[2].GetTensorData<float>();
        auto mask_shape = output_tensors[2].GetTensorTypeAndShapeInfo().GetShape();
        
        cv::Mat mask(mask_shape[2], mask_shape[3], CV_32F, (void*)mask_raw);
        
        // 直接resize回原图，保持float类型（置信度0-1）
        cv::Mat confidence_mask;
        cv::resize(mask, confidence_mask, original_image_size, 0, 0, cv::INTER_LINEAR);
        
        return confidence_mask.clone();  // CV_32F, 值范围0-1
        
    } catch (const Ort::Exception& e) {
        std::cerr << "ONNX Runtime error during decoding: " << e.what() << std::endl;
        return cv::Mat();
    }
}
