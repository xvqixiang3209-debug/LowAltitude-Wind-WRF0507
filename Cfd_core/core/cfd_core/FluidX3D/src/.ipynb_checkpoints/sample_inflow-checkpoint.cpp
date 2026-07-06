#include "inflow_sampler.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <iomanip>
#include <sstream>
#include <thread>
#include <vector>
#include <cstdio>


// 风廓线采样函数实现 - 修改为接受两个向量
InflowSamplingResult sample_inflow(std::vector<float3> P, std::vector<float3> Uv) {
    InflowSamplingResult result;
    result.positions = std::move(P);
    result.velocities = std::move(Uv);

    // 检查数据有效性
    if (result.positions.size() != result.velocities.size()) {
        std::cerr << "错误: 位置和速度向量大小不匹配!" << std::endl;
        return result;
    }

    if (result.positions.size() < 2) {
        std::cerr << "警告: 采样点数量少于2个，插值可能不准确!" << std::endl;
    }

    // 使用静态变量保证线程安全
    static std::mutex nearest_mutex;

    // 创建采样函数
    result.sampler = [&, positions = result.positions, velocities = result.velocities](const float3& pos) -> float3 {
        const int K = 2;
        float best_r2[K];
        int best_i[K];

        // 初始化临时数组
        for (int j = 0; j < K; ++j) {
            best_r2[j] = FLT_MAX;
            best_i[j] = -1;
        }

        // 遍历所有采样点，找到最近的K个
        for (size_t i = 0; i < positions.size(); ++i) {
            // 如果z坐标完全匹配，直接返回该点速度
            if (pos.z == positions[i].z) {
                return velocities[i];
            }

            const auto& sample_pos = positions[i];
            float dz = sample_pos.z - pos.z;
            float r2 = dz * dz;

            // 更新最近的K个点
            int worst_index = 0;
            float worst_r2 = best_r2[0];
            for (int j = 1; j < K; ++j) {
                if (best_r2[j] > worst_r2) {
                    worst_r2 = best_r2[j];
                    worst_index = j;
                }
            }
            if (r2 < worst_r2) {
                best_r2[worst_index] = r2;
                best_i[worst_index] = static_cast<int>(i);
            }
        }

        // 检查是否找到足够的点
        if (best_i[0] == -1 || best_i[1] == -1) {
            // 如果没有找到足够的点，返回默认值
            std::cerr << "警告: 无法找到足够的邻近点进行插值，返回默认速度" << std::endl;
            return float3(0.0f, 0.0f, 0.0f);
        }

        // 获取最近的两个点
        float3 pos0 = positions[best_i[0]];
        float3 pos1 = positions[best_i[1]];
        float3 vel0 = velocities[best_i[0]];
        float3 vel1 = velocities[best_i[1]];

        // 确保 z0 < z1
        if (pos0.z > pos1.z) {
            std::swap(pos0, pos1);
            std::swap(vel0, vel1);
        }

        // 线性插值计算速度
        // 防止除零
        if (pos.z == pos0.z) {
            return vel0;
        }
        if (pos.z == pos1.z) {
            return vel1;
        }

        float a = (pos1.z - pos.z) / (pos.z - pos0.z);
        float velocity_x = (vel1.x + a * vel0.x) / (1 + a);

        // 根据你的需求，这里只计算x方向风速，y和z方向设为0
        return float3(velocity_x, 0.0f, 0.0f);
        };

    std::cout << "风廓线采样器初始化完成，共有 " << result.positions.size() << " 个采样点" << std::endl;

    return result;
}

//float3 KNNInterpolatorHD::eval(const float3& pos) const {
//    constexpr int K = 48;
//    constexpr float eps2 = 1e-16f;
//
//    const int Pn = static_cast<int>(P_.size());
//    if (Pn == 0) return float3{ 0.0f, 0.0f, 0.0f };
//
//    float best_r2[K];
//    int   best_i[K];
//    int   filled = 0;
//    float worst_r2 = -1.0f;
//    int   worst_k = -1;
//    float max_r2_kept = 0.0f;
//
//    for (int i = 0; i < Pn; ++i) {
//        const float dx = pos.x - P_[i].x;
//        const float dy = pos.y - P_[i].y;
//        const float dz = pos.z - P_[i].z;
//        const float r2 = dx * dx + dy * dy + dz * dz;
//
//        if (r2 <= eps2) return U_[i];
//
//        if (filled < K) {
//            best_r2[filled] = r2;
//            best_i[filled] = i;
//            if (r2 > max_r2_kept) max_r2_kept = r2;
//            if (r2 > worst_r2) { worst_r2 = r2; worst_k = filled; }
//            ++filled;
//        }
//        else if (r2 < worst_r2) {
//            best_r2[worst_k] = r2;
//            best_i[worst_k] = i;
//            worst_r2 = best_r2[0]; worst_k = 0; max_r2_kept = best_r2[0];
//            for (int k = 1; k < K; ++k) {
//                if (best_r2[k] > worst_r2) { worst_r2 = best_r2[k]; worst_k = k; }
//                if (best_r2[k] > max_r2_kept) max_r2_kept = best_r2[k];
//            }
//        }
//    }
//
//    const int used = filled;
//    if (used == 0) return float3{ 0.0f, 0.0f, 0.0f };
//
//    const float delta2 = 1e-6f * std::max(max_r2_kept, 1e-12f);
//
//    double wx = 0.0, wy = 0.0, wz = 0.0, wsum = 0.0;
//    for (int k = 0; k < used; ++k) {
//        const float r2 = best_r2[k];
//        const int i = best_i[k];
//        const double w = 1.0 / double(r2 + delta2);
//        wx += w * double(U_[i].x);
//        wy += w * double(U_[i].y);
//        wz += w * double(U_[i].z);
//        wsum += w;
//    }
//    if (wsum == 0.0) return float3{ 0.0f, 0.0f, 0.0f };
//    const float inv = static_cast<float>(1.0 / wsum);
//    return float3{ static_cast<float>(wx) * inv,
//                   static_cast<float>(wy) * inv,
//                   static_cast<float>(wz) * inv };
//}

float3 InletVelocityFieldHD::operator()(const float3& pos) const {
    float3 q = pos;
    const float zq = z0_ + zoff_;
    if (q.z < zq) q.z = zq;
    return interp_.eval(q);
}


}
