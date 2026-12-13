#pragma once

#include "InferenceConfig.h"
#include <onnxruntime_cxx_api.h>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <vector>

// Each model falls back independently: TensorRT -> CUDA -> CPU. A TensorRT
// build failure must not discard an otherwise usable CUDA execution provider.
inline Ort::Session CreateInferenceSession(Ort::Env& env, const std::string& model,
                                           const InferenceConfig& config,
                                           const std::string& label) {
    for (int backend = 0; backend < 3; ++backend) {
        if (backend < 2 && !config.use_gpu) continue;
        if (backend == 0 && !config.use_tensorrt) continue;
#ifndef USE_TENSORRT
        if (backend == 0) continue;
#endif
        try {
            Ort::SessionOptions options;
            options.SetIntraOpNumThreads(config.intra_op_threads);
            options.SetInterOpNumThreads(config.inter_op_threads);
            options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
            if (backend == 0) {
                // Preserve the calibrated Q/DQ graph for TensorRT. ORT's QDQ
                // rewrites can insert INT32 bias DQ nodes that TRT cannot import.
                options.AddConfigEntry("session.disable_quant_qdq", "1");
                options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_BASIC);
            }
            if (const char* directory = std::getenv("MSF_INFERENCE_PROFILE_DIR")) {
                std::filesystem::create_directories(directory);
                const std::string prefix = (std::filesystem::path(directory) /
                    (label + "_" + std::to_string(backend))).string();
                options.EnableProfiling(prefix.c_str());
                options.SetLogSeverityLevel(1);
            }
#ifdef USE_TENSORRT
            if (backend == 0) {
                std::filesystem::create_directories(config.trt_cache_path);
                OrtTensorRTProviderOptionsV2* raw = nullptr;
                Ort::ThrowOnError(Ort::GetApi().CreateTensorRTProviderOptions(&raw));
                auto release = [](OrtTensorRTProviderOptionsV2* value) {
                    Ort::GetApi().ReleaseTensorRTProviderOptions(value);
                };
                std::unique_ptr<OrtTensorRTProviderOptionsV2, decltype(release)> trt(raw, release);
                const std::vector<std::string> keys = {
                    "device_id", "trt_max_partition_iterations", "trt_min_subgraph_size",
                    "trt_max_workspace_size", "trt_fp16_enable", "trt_int8_enable",
                    "trt_engine_cache_enable", "trt_engine_cache_path",
                    "trt_timing_cache_enable", "trt_layer_norm_fp32_fallback",
                    "trt_builder_optimization_level", "trt_op_types_to_exclude"};
                const std::vector<std::string> values = {
                    std::to_string(config.device_id), "10", "5",
                    std::to_string(config.trt_workspace_bytes), config.fp16 ? "1" : "0",
                    config.int8 ? "1" : "0", "1", config.trt_cache_path, "1", "1", "1",
                    "GridSample,InstanceNormalization"};
                std::vector<const char*> key_ptrs, value_ptrs;
                for (const auto& key : keys) key_ptrs.push_back(key.c_str());
                for (const auto& value : values) value_ptrs.push_back(value.c_str());
                Ort::ThrowOnError(Ort::GetApi().UpdateTensorRTProviderOptions(
                    trt.get(), key_ptrs.data(), value_ptrs.data(), keys.size()));
                options.AppendExecutionProvider_TensorRT_V2(*trt);
            }
#endif
            if (backend < 2) {
                OrtCUDAProviderOptions cuda{};
                cuda.device_id = config.device_id;
                cuda.arena_extend_strategy = 0;
                cuda.cudnn_conv_algo_search = OrtCudnnConvAlgoSearchHeuristic;
                cuda.do_copy_in_default_stream = 1;
                options.AppendExecutionProvider_CUDA(cuda);
            }
            Ort::Session result(env, model.c_str(), options);
            std::cout << label << " providers: "
                      << (backend == 0 ? "TensorRT, CUDA, CPU" : backend == 1 ? "CUDA, CPU" : "CPU")
                      << std::endl;
            return result;
        } catch (const Ort::Exception& error) {
            if (backend == 2) throw;
            std::cerr << label << (backend == 0 ? " TensorRT" : " CUDA")
                      << " session failed; retrying with " << (backend == 0 ? "CUDA: " : "CPU: ")
                      << error.what() << std::endl;
        }
    }
    throw std::runtime_error("No inference backend available for " + label);
}
