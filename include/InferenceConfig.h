#pragma once

#include <string>

// Runtime inference settings shared by YOLO and SAM2. Quantized ONNX models
// are selected by path; TensorRT precision controls how supported layers run.
struct InferenceConfig {
    bool use_gpu = true;
    bool use_tensorrt = true;
    bool fp16 = true;
    bool int8 = false;
    // TensorRT INT8 is enabled only for separately calibrated QDQ models.
    bool sam2_encoder_int8 = false;
    bool sam2_decoder_int8 = false;
    int device_id = 0;
    int intra_op_threads = 2;
    int inter_op_threads = 1;
    size_t trt_workspace_bytes = 2ULL << 30;
    std::string trt_cache_path = "./trt_cache";
    // Allow precision-sensitive SAM2 stages to retain FP32 or CUDA independently.
    bool sam2_encoder_fp16 = true;
    bool sam2_decoder_fp16 = true;
    bool sam2_encoder_tensorrt = true;
    bool sam2_decoder_tensorrt = true;
};
