// Usage: benchmark_inference ROOT REPORT cpu|cuda|trt-fp16|trt-int8|trt-encoder YOLO ENCODER DECODER MANIFEST REPEATS
// Measures the existing C++ preprocessing, inference and output transfers.
#include "YoloDetect.h"
#include "SAM2.hpp"
#include <chrono>
#include <filesystem>
#include <iostream>
#include <numeric>
#include <algorithm>
#include <stdexcept>

using Clock = std::chrono::steady_clock;
static double milliseconds(Clock::time_point start) {
    return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
}
static void statistics(cv::FileStorage& report, const std::string& key, std::vector<double> times) {
    std::sort(times.begin(),times.end());
    const double mean=std::accumulate(times.begin(),times.end(),0.0)/times.size();
    report << key << "{" << "mean_ms" << mean << "median_ms" << times[times.size()/2]
           << "p95_ms" << times[std::min(times.size()-1,static_cast<size_t>(times.size()*.95))] << "}";
}
int main(int argc,char**argv) {
    try {
        if(argc!=9) throw std::runtime_error("Expected ROOT REPORT BACKEND YOLO ENCODER DECODER MANIFEST REPEATS");
        const std::filesystem::path root=argv[1], path=argv[2];
        const std::string backend=argv[3];
        if(backend!="cpu" && backend!="cuda" && backend!="trt-fp16" && backend!="trt-int8" && backend!="trt-encoder") throw std::runtime_error("Unknown backend");
        const int requested_repeats=std::stoi(argv[8]);
        const int repeats=std::abs(requested_repeats);
        if(requested_repeats<0) {
            const std::string profile_dir=(path.parent_path()/(path.stem().string()+"_profiles")).string();
            setenv("MSF_INFERENCE_PROFILE_DIR",profile_dir.c_str(),1);
        }
        if(repeats<1) throw std::runtime_error("REPEATS must be positive");
        InferenceConfig cfg;
        cfg.use_gpu=backend!="cpu";
        cfg.use_tensorrt=backend!="cpu" && backend!="cuda";
        cfg.sam2_decoder_tensorrt=backend!="trt-encoder";
        cfg.sam2_encoder_fp16=std::string(argv[5]).find("fp16")!=std::string::npos;
        cfg.sam2_decoder_fp16=std::string(argv[6]).find("fp16")!=std::string::npos;
        cfg.fp16=cfg.use_tensorrt;
        const bool use_int8=backend=="trt-int8";
        cfg.int8=use_int8 && std::string(argv[4]).find("int8")!=std::string::npos;
        cfg.sam2_encoder_int8=use_int8 && std::string(argv[5]).find("int8")!=std::string::npos;
        cfg.sam2_decoder_int8=use_int8 && std::string(argv[6]).find("int8")!=std::string::npos;
        cfg.trt_workspace_bytes=1ULL<<30;
        cfg.trt_cache_path=(root/"trt_cache/dg_quantized_sm86").string();
        std::filesystem::create_directories(path.parent_path()/path.stem());
        const auto init=Clock::now();
        YoloDetection yolo((root/argv[4]).string(),cfg,{"person","cat","dog"});
        SAM2 sam((root/argv[5]).string(),(root/argv[6]).string(),cfg);
        const double initialization=milliseconds(init);
        cv::FileStorage manifest(argv[7],cv::FileStorage::READ);
        if(!manifest.isOpened() || manifest["frames"].empty()) throw std::runtime_error("Invalid manifest");
        cv::FileStorage report(path.string(),cv::FileStorage::WRITE|cv::FileStorage::FORMAT_JSON);
        report << "backend_requested" << backend << "yolo_model" << argv[4] << "encoder_model" << argv[5]
               << "decoder_model" << argv[6] << "initialization_ms" << initialization << "repeats" << repeats << "frames" << "[";
        std::vector<double> ty,te,td,total;
        int index=0;
        for(const auto& frame:manifest["frames"]) {
            std::string filename; frame["image"] >> filename;
            cv::Mat image=cv::imread((root/filename).string());
            std::vector<int> box; frame["box"] >> box;
            if(image.empty() || box.size()!=4) throw std::runtime_error("Invalid frame or prompt");
            cv::Rect prompt(box[0],box[1],box[2]-box[0],box[3]-box[1]);
            if(index==0) {
                for(int k=0;k<2;++k) {
                    yolo.detect(image,.15f,.45f);
                    if(!sam.setImage(image) || sam.predict(prompt).empty()) throw std::runtime_error("Warmup failed");
                }
            }
            cv::Mat mask;
            std::vector<Detection> detections;
            for(int k=0;k<repeats;++k) {
                const auto begin=Clock::now();
                auto start=begin;
                detections=yolo.detect(image,.15f,.45f);
                ty.push_back(milliseconds(start));
                start=Clock::now();
                if(!sam.setImage(image)) throw std::runtime_error("Image encoding failed");
                te.push_back(milliseconds(start));
                start=Clock::now();
                mask=sam.predict(prompt);
                td.push_back(milliseconds(start));
                total.push_back(milliseconds(begin));
                if(mask.empty() || mask.size()!=image.size()) throw std::runtime_error("Invalid SAM2 mask");
            }
            const auto maskfile=path.parent_path()/path.stem()/("mask_"+std::to_string(index)+".png");
            if(!cv::imwrite(maskfile.string(),mask)) throw std::runtime_error("Cannot save validation mask");
            report << "{" << "image" << filename << "mask" << maskfile.string() << "mask_nonzero_pixels" << cv::countNonZero(mask)
                   << "detections" << "[";
            for(const auto& d:detections) {
                if(!std::isfinite(d.score)) throw std::runtime_error("Nonfinite detection score");
                report << "{" << "class_id" << d.class_id << "score" << d.score << "box" << std::vector<int>{d.box.x,d.box.y,d.box.br().x,d.box.br().y} << "}";
            }
            report << "]" << "}";
            std::cout << "Validated frame " << ++index << std::endl;
        }
        report << "]";
        statistics(report,"yolo",ty); statistics(report,"sam2_encoder",te); statistics(report,"sam2_decoder",td); statistics(report,"single_prompt_pipeline",total);
        report << "status" << "passed";
        std::cout << "Report: " << path << std::endl;
    } catch(const std::exception& error) { std::cerr << error.what() << std::endl; return 1; }
}
