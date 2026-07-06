#ifndef INFLOW_SAMPLER_H
#define INFLOW_SAMPLER_H

#include <vector>
#include <functional>
#include <mutex>
#include <cfloat>

struct float3 {
    float x, y, z;
    float3(float x = 0, float y = 0, float z = 0) : x(x), y(y), z(z) {}
};

// 风廓线采样结果结构体
struct InflowSamplingResult {
    std::vector<float3> positions;  // 位置数据
    std::vector<float3> velocities; // 速度数据
    std::function<float3(const float3&)> sampler;  // 采样函数
};

// 风廓线采样函数声明 - 修改为接受两个向量
InflowSamplingResult sample_inflow(std::vector<float3> P, std::vector<float3> Uv);

#endif // INFLOW_SAMPLER_H
