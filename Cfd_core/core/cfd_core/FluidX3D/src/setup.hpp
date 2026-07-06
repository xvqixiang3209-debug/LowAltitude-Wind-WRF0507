#pragma once

#include "defines.hpp"
#include "lbm.hpp"
#include "shapes.hpp"

void main_setup(); // main setup script

// -----------------------------------------------------------------------------
// 手动写入带标准 Header 的 .npy 文件 (4通道: U, V, W, TKE)
// 形状将为: (4, Nx, Ny, Nz) -> Python读取时 shape=(4, Nx, Ny, Nz)
// -----------------------------------------------------------------------------
#include <fstream>
#include <vector>
#include <string>
#include <iostream>
#include <cmath>
#include <algorithm>
#include <random> 

// 假设 Units 类和 LBM 类已经定义
// 如果 units 是全局变量，请保留 extern；否则建议作为参数传递
extern Units units;

// -----------------------------------------------------------------------------
// 函数：save_npy_sampling_4channel
// 功能：按照物理坐标采样，并保存为标准 .npy 格式 (4通道: U, V, W, TKE)
// -----------------------------------------------------------------------------
// -----------------------------------------------------------------------------
// 函数：save_npy_sampling_4channel
// 修改版：空间顺序调整为 (X, Y, Z)
// Python读取形状将为: (4, Nx, Ny, Nz) -> 例如 (4, 301, 301, 30)
// -----------------------------------------------------------------------------
inline void save_npy_4channel(
    const LBM& lbm,
    const std::string& filename,
    const std::vector<float>& field_u,
    const std::vector<float>& field_v,
    const std::vector<float>& field_w,
    const std::vector<float>& field_tke,
    float x_min, float x_max,
    float y_min, float y_max,
    float z_min, float z_max,
    float sample_interval_xy_si,
    float sample_interval_z_si
) {
    // 1. 计算输出维度
    uint out_Nx = 0;
    for (float x = x_min; x <= x_max; x += sample_interval_xy_si) out_Nx++;

    uint out_Ny = 0;
    for (float y = y_min; y <= y_max; y += sample_interval_xy_si) out_Ny++;

    uint out_Nz = 0;
    for (float z = z_min; z <= z_max; z += sample_interval_z_si) out_Nz++;

    uint total_points = out_Nx * out_Ny * out_Nz;

    if (total_points == 0) {
        std::cout << "| Warning: No points in sampling range for " << filename << std::endl;
        return;
    }

    std::vector<float> buffer_u, buffer_v, buffer_w, buffer_tke;
    buffer_u.reserve(total_points);
    buffer_v.reserve(total_points);
    buffer_w.reserve(total_points);
    buffer_tke.reserve(total_points);

    const uint Nx_lbm = lbm.get_Nx();
    const uint Ny_lbm = lbm.get_Ny();
    const uint Nz_lbm = lbm.get_Nz();

    // ---------------------------------------------------------
    // 2. 关键修改：循环顺序改为 X(外) -> Y(中) -> Z(内)
    // 这样生成的数组形状就是 [Nx, Ny, Nz]
    // ---------------------------------------------------------
    for (float x_si = x_min; x_si <= x_max; x_si += sample_interval_xy_si) {
        for (float y_si = y_min; y_si <= y_max; y_si += sample_interval_xy_si) {
            for (float z_si = z_min; z_si <= z_max; z_si += sample_interval_z_si) {

                // 坐标转换 (逻辑不变)
                float x_lbm_coord = units.x(x_si);
                float y_lbm_coord = units.x(y_si);
                float z_lbm_coord = units.x(z_si);

                uint x_idx = std::min(Nx_lbm - 1u, (uint)(x_lbm_coord + 0.5f));
                uint y_idx = std::min(Ny_lbm - 1u, (uint)(y_lbm_coord + 0.5f));
                uint z_idx = std::min(Nz_lbm - 1u, (uint)(z_lbm_coord + 0.5f));

                ulong n = lbm.index(x_idx, y_idx, z_idx);

                buffer_u.push_back(field_u[n]);
                buffer_v.push_back(field_v[n]);
                buffer_w.push_back(field_w[n]);
                buffer_tke.push_back(field_tke[n]);
            }
        }
    }

    // 3. 写入文件
    std::ofstream file(filename, std::ios::binary);
    if (!file.is_open()) return;

    // 关键修改：Shape 字符串改为 (4, Nx, Ny, Nz)
    std::string header_dict = "{'descr': '<f4', 'fortran_order': False, 'shape': (4, "
        + std::to_string(out_Nx) + ", "
        + std::to_string(out_Ny) + ", "
        + std::to_string(out_Nz) + "), }";

    int remainder = (10 + header_dict.length() + 1) % 64;
    int padding_len = (64 - remainder) % 64;
    std::string padding(padding_len, ' ');
    std::string full_header = header_dict + padding + "\n";

    const char magic[] = "\x93NUMPY";
    const char version[] = "\x01\x00";
    unsigned short header_len = (unsigned short)full_header.length();

    file.write(magic, 6);
    file.write(version, 2);
    file.write(reinterpret_cast<const char*>(&header_len), 2);
    file.write(full_header.c_str(), full_header.length());

    file.write(reinterpret_cast<const char*>(buffer_u.data()), buffer_u.size() * sizeof(float));
    file.write(reinterpret_cast<const char*>(buffer_v.data()), buffer_v.size() * sizeof(float));
    file.write(reinterpret_cast<const char*>(buffer_w.data()), buffer_w.size() * sizeof(float));
    file.write(reinterpret_cast<const char*>(buffer_tke.data()), buffer_tke.size() * sizeof(float));

    file.close();

    // 打印调试信息，确认形状
    std::cout << "| Saved NPY: " << filename << " | Shape: (4, "
        << out_Nx << ", " << out_Ny << ", " << out_Nz << ")" << std::endl;
}
