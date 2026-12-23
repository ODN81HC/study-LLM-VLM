#include <gtest/gtest.h>
#include <iostream>
#include <vector>
#include <string>
#include <cuda_runtime.h>

#include "trt_engine.hpp"
#include "cuda_stream.cuh"
#include "device_buffer.cuh"

TEST(TRTEngineTest, TRTEngineWithDynamicShapes)
{
    using namespace vision;
    using namespace tensor_engine::cuda;

    std::string clip_engine_path = "/home/tonan/study/cpp_study/study-LLM-VLM/models/clip_text.engine";

    TRTEngine trt_engine(clip_engine_path);
    for (const auto& info : trt_engine.inputs())
    {
        std::cout << info.name << ": [";
        for (int i = 0; i < info.dims.nbDims; ++i)
        {
            std::cout << info.dims.d[i] << (i + 1 < info.dims.nbDims ? ", " : "");
        }
        std::cout << "]\n";
    }
    trt_engine.setInputShape("input_ids", nvinfer1::Dims2{4, 77});
    trt_engine.setInputShape("attention_mask", nvinfer1::Dims2{4, 77});

    // Verify shapes
    nvinfer1::Dims txt_feats_dims = trt_engine.getContextTensorShape("txt_feats");
    EXPECT_EQ(txt_feats_dims.d[0], 4);
    EXPECT_EQ(txt_feats_dims.d[1], 512);

    // Run inferAsync with dynamic shape
    DeviceBuffer<int32_t> input_db(4 * 77);
    DeviceBuffer<int32_t> attention_db(4 * 77);
    DeviceBuffer<float> output_db(4 * 512);
    cudaMemset(input_db.data(), 0, input_db.bytes());
    cudaMemset(attention_db.data(), 0, attention_db.bytes());
    cudaMemset(output_db.data(), 0, output_db.bytes());
    CudaStream stream;
    std::vector<const void*> input_vector{input_db.data(), attention_db.data()};
    std::vector<void*> output_vector{output_db.data()};

    EXPECT_NO_THROW(trt_engine.inferAsync(input_vector, output_vector, stream.get()));
    stream.synchronize();
}