#include "setup.hpp"
#include <fstream>
#include <sstream>
#include <vector>
#include <limits>
#include <cfloat> 
#include <chrono>   
#include <ctime>    // std::localtime
#include <iomanip>  // std::put_time
#include <thread>
#include <atomic>
#include <algorithm>
#include <iostream>
#include <filesystem>
#include <cmath>
#include <string> 
#include <cinttypes>
#include <mutex>
#include <functional>  
#include <float.h>    
#include <cstdio>
#include <string>
#include <random> 
#include "info.hpp"
#include "time_average_sample.hpp"
#include "interpolation_hd.hpp"
#include "fluxcorrection.hpp"

using namespace std;   // 添加这一行

//-----------------------------------------------------------------------------supplyment functions----------------------------------------------------------------------------
// 获取STL文件尺寸
float3 get_stl_dimensions(const string& filename) {
    ifstream file(filename, ios::binary);
    if (!file.is_open()) {
        cerr << "无法打开STL文件: " << filename << endl;
        return float3(0.0f, 0.0f, 0.0f);
    }

    float min_x = FLT_MAX, min_y = FLT_MAX, min_z = FLT_MAX;
    float max_x = -FLT_MAX, max_y = -FLT_MAX, max_z = -FLT_MAX;

    // 跳过STL文件头（80字节）
    file.seekg(80);

    uint32_t triangle_count;
    file.read(reinterpret_cast<char*>(&triangle_count), sizeof(triangle_count));

    for (uint32_t i = 0; i < triangle_count; i++) {
        // 跳过法线向量（12字节）
        file.seekg(12, ios::cur);

        // 读取三个顶点
        for (int j = 0; j < 3; j++) {
            float x, y, z;
            file.read(reinterpret_cast<char*>(&x), sizeof(x));
            file.read(reinterpret_cast<char*>(&y), sizeof(y));
            file.read(reinterpret_cast<char*>(&z), sizeof(z));

            min_x = min(min_x, x);
            min_y = min(min_y, y);
            min_z = min(min_z, z);
            max_x = max(max_x, x);
            max_y = max(max_y, y);
            max_z = max(max_z, z);
        }

        // 跳过属性字节计数（2字节）
        file.seekg(2, ios::cur);
    }

    file.close();

    float length = max_x - min_x;
    float width = max_y - min_y;
    float height = max_z - min_z;

    return float3(length, width, height);
}


struct VelocityPoint {
    float height;      // 物理高度（米）
    float3 position;   // LBM坐标位置
    float3 velocity;   // 速度值
};

// 生成风廓线并保存到CSV的函数
void generate_and_save_wind_profile(const std::vector<VelocityPoint>& all_velocity_points,
    const std::string& output_filename) {

    // 如果传入的向量为空，直接返回
    if (all_velocity_points.empty()) {
        println("警告: 没有风廓线数据可保存");
        return;
    }

    // 按物理高度排序
    std::vector<VelocityPoint> sorted_points = all_velocity_points;
    std::sort(sorted_points.begin(), sorted_points.end(),
        [](const VelocityPoint& a, const VelocityPoint& b) {
            return a.height < b.height;  // 按物理高度排序
        });

    // 写入CSV文件
    std::ofstream outfile(output_filename);
    if (outfile.is_open()) {
        // 写入表头
        outfile << "Height(m),Velocity_X(m/s),Velocity_Y(m/s),Velocity_Z(m/s)" << std::endl;

        // 写入数据
        for (const auto& vp : sorted_points) {
            outfile << std::fixed << std::setprecision(2) << vp.height << ","
                << std::fixed << std::setprecision(6) << vp.velocity.x << ","
                << std::fixed << std::setprecision(6) << vp.velocity.y << ","
                << std::fixed << std::setprecision(6) << vp.velocity.z << std::endl;
        }
        outfile.close();
        println("风廓线数据已保存到: " + output_filename + "，共 " +
            std::to_string(sorted_points.size()) + " 个数据点");
    }
    else {
        println("无法打开文件: " + output_filename);
    }
}
//-----------------------------------------------------------------------------supplyment functions----------------------------------------------------------------------------

struct SamplePoint { float3 p; float3 u; };

constexpr int k_vk_nmodes_default = 256;
constexpr int k_vk_nmodes_max = 512;

bool output_tke_in_avg_vtk = true;
bool output_ti_in_avg_vtk = true;
bool output_tls_in_avg_vtk = true;
bool enable_coriolis = false;
float coriolis_Omegax_lbmu = 0.0f; 
float coriolis_Omegay_lbmu = 0.0f;
float coriolis_Omegaz_lbmu = 0.0f;
bool enable_buffer_nudging = true;
float buffer_thickness_m = 120.0f;
float buffer_tau_s = 10.0f;
int buffer_nudge_vertical = 0;
bool buffer_nudging_active = false;
int buffer_n_cells = 1;
int buffer_downstream_face_id = 0;
float buffer_inv_tau_lbmu = 0.0f;
bool enable_top_sponge = true;
float sponge_thickness_m = 40.0f;
float sponge_tau_s = 10.0f;
int sponge_ref_mode = 0;
bool top_sponge_active = false;
int sponge_n_cells = 1;
float sponge_inv_tau_lbmu = 0.0f;

// helper: read SurfData.csv (columns X,Y,Z,u,v,w in SI units, with header)
static std::vector<SamplePoint> read_samples(const string& csv_path) {
    std::vector<SamplePoint> out;
    std::ifstream fin(csv_path);

    string line; std::getline(fin, line); // skip header
    ulong line_no = 1ul;
    while (std::getline(fin, line)) {
        line_no++;
        std::stringstream ss(line);
        string token; float vals[6]; int i = 0;
        while (std::getline(ss, token, ',')) { vals[i++] = (float)atof(token.c_str()); }
        if (i != 6) {
            continue;
        }
        SamplePoint sp; sp.p = float3(vals[0], vals[1], vals[2]); sp.u = float3(vals[3], vals[4], vals[5]);
        out.push_back(sp);
    }
    return out;
}

enum class VkInletUcMode {
    NORM_MEAN = 0,
    NORMAL_COMPONENT = 1
};

static const char* vk_uc_mode_name(const VkInletUcMode mode) {
    return (mode == VkInletUcMode::NORM_MEAN) ? "NORM_MEAN" : "NORMAL_COMPONENT";
}

struct VkInletSettings {
    bool enable = true;
    // turbulence intensity (fraction); sigma_local uses uc_mode:
    // NORM_MEAN -> ti*|U_base|, NORMAL_COMPONENT -> ti*|U_base·n_face|
    float ti = 0.05f;
    float sigma_si = 0.0f;
    float L_si = 100.0f;
    int nmodes =256;
    ulong seed = 100ull;
    int update_stride = 1;
    VkInletUcMode uc_mode = VkInletUcMode::NORM_MEAN;
    bool same_realization_all_faces = true;
    bool stride_interpolation = false; // optional double-buffer interpolation for stride > 1
    bool inflow_only = false; // true: only U·n>0 cells, false: all selected boundary-face cells
    float3 anisotropy_scale = float3(0.0f, 1.0f, 0.0f); // per-component perturbation gain [ax, ay, az]
};
VkInletSettings vk_inlet_settings;

struct VkInletRuntimeConfig {
    bool enable = true;
    float ti = 0.05f;
    float sigma_lbm = 0.0f;
    float L_lbm = 100.0f;
    int nmodes = 256;
    ulong seed = 100ull;
    int update_stride = 1;
    VkInletUcMode uc_mode = VkInletUcMode::NORM_MEAN;
    bool same_realization_all_faces = true;
    bool stride_interpolation = false;
    bool inflow_only = false;
    float3 anisotropy_scale = float3(0.0f, 1.0f, 0.0f);
    int downstream_face_id = -1; // {0:west,1:east,2:south,3:north}, -1 means unknown/none
};

struct ProjectGpuMemoryEstimate {
    uint3 grid = uint3(1u);
    uint core_per_device_mb = 0u;
    uint extra_per_device_mb = 0u;
    uint total_per_device_mb = 0u;
    uint total_project_mb = 0u;
    bool top_sponge_grid_extend = false;
    uint sponge_cells = 0u;
};

class VonKarmanInletUpdater {
public:
    explicit VonKarmanInletUpdater(const VkInletRuntimeConfig& cfg) : cfg_(cfg) {}

    bool initialize(LBM& lbm) {
        active_ = false;
        domains_.clear();
        last_applied_t_ = max_ulong;
        for (auto& modes : face_modes_) modes.clear();
        if (!cfg_.enable) return false;
        if (!(cfg_.L_lbm > 0.0f) || cfg_.nmodes <= 0) return false;

        const uint Nx = lbm.get_Nx();
        const uint Ny = lbm.get_Ny();
        const uint Nz = lbm.get_Nz();
        if (Nx < 2u || Ny < 2u || Nz < 2u) {
            println("| VK inlet        | disabled: grid too small for turbulent inlet faces         |");
            return false;
        }

        setup_face_geometry_();
        collect_face_points_(lbm);

        uint face_enabled_count = 0u;
        float3 mean_u_all = float3(0.0f);
        double sum_u_mag = 0.0;
        ulong count_u = 0ull;
        for (size_t i = 0u; i < faces_.size(); ++i) {
            VkFaceData& face = faces_[i];
            if (!face.enabled || face.points.empty()) continue;
            face_enabled_count++;
            for (const VkPoint& p : face.points) {
                mean_u_all += p.base_u;
                sum_u_mag += (double)length(p.base_u);
                count_u++;
            };
        }

        if (face_enabled_count == 0u) {
            println("| VK inlet        | enabled in config, but no valid inflow faces found         |");
            return false;
        }

        if (count_u == 0ull) return false;
        const float u_ref = (float)(sum_u_mag / (double)count_u);
        const float3 mean_u = mean_u_all / (float)count_u;
        float3 conv_dir = mean_u;
        const float conv_len = length(conv_dir);
        if (conv_len > 1.0e-7f) conv_dir /= conv_len;
        else conv_dir = float3(1.0f, 0.0f, 0.0f);

        if (cfg_.same_realization_all_faces) {
            println("| VK inlet        | same realization on all active faces                        |");
        }
        else {
            println("| VK inlet        | independent realization per active face                     |");
        }
        println("| VK inlet filter | " + string(cfg_.inflow_only
            ? "inflow-only by face-normal velocity"
            : "all selected boundary face cells") + "                  |");
        if (!build_face_modes_(u_ref, conv_dir, cfg_.seed)) {
            println("| VK inlet        | failed to build VK spectrum modes                           |");
            return false;
        }

        if (!build_gpu_runtime_(lbm)) {
            println("| VK inlet        | no valid GPU runtime mapping for inflow faces              |");
            return false;
        }

        active_ = true;
        return true;
    }

    bool active() const { return active_; }

    bool update(LBM& lbm, const ulong t) {
        (void)lbm;
        if (!active_) return false;
        if (last_applied_t_ == t) return false;
        last_applied_t_ = t;

        uint use_interp = 0u;
        float t0 = 0.0f;
        float t1 = 0.0f;
        float alpha = 0.0f;
        compute_time_params_(t, use_interp, t0, t1, alpha);

        bool updated = false;
        for (const auto& rt_ptr : domains_) {
            if (!rt_ptr || !rt_ptr->active) continue;
            DomainRuntime& rt = *rt_ptr;
            rt.kernel_apply.set_parameters(0u, use_interp, t0, t1, alpha).enqueue_run();
            updated = true;
        }
        return updated;
    }

private:
    enum VkFaceId : int {
        WEST = 0,
        EAST = 1,
        SOUTH = 2,
        NORTH = 3,
        TOP = 4
    };
    static constexpr int VK_FACE_COUNT = 5;

    struct VkMode {
        float kx = 0.0f;
        float ky = 0.0f;
        float kz = 0.0f;
        float omega = 0.0f;
        float Ax = 0.0f;
        float Ay = 0.0f;
        float Az = 0.0f;
        float phix = 0.0f;
        float phiy = 0.0f;
        float phiz = 0.0f;
    };

    struct VkPoint {
        ulong n = 0ull;
        uint x = 0u;
        uint y = 0u;
        uint z = 0u;
        float3 base_u = float3(0.0f);
    };

    struct VkFaceData {
        int id = WEST;
        float3 n = float3(0.0f);
        float3 t1 = float3(0.0f);
        float3 t2 = float3(0.0f);
        float uc = 0.0f;
        bool enabled = false;
        std::vector<VkPoint> points;
    };

    struct DomainPoint {
        ulong local_n = 0ull;
        uchar face_id = 0u;
        float px = 0.0f;
        float py = 0.0f;
        float pz = 0.0f;
        float3 base_u = float3(0.0f);
        float sigma = 0.0f;
    };

    struct DomainRuntime {
        bool active = false;
        ulong point_count = 0ull;
        ulong mode_count = 0ull;
        ulong mode_stride = 0ull;
        Memory<ulong> point_cell;
        Memory<uchar> point_face;
        Memory<float> point_data; // SoA: px, py, pz, base_u.x, base_u.y, base_u.z, sigma
        Memory<float> mode_data;  // SoA over 4 faces: kx, ky, kz, omega, Ax, Ay, Az, phix, phiy, phiz
        Kernel kernel_apply;
    };

    static const char* face_name_(const int id) {
        if (id == WEST) return "west";
        if (id == EAST) return "east";
        if (id == SOUTH) return "south";
        if (id == NORTH) return "north";
        if (id == TOP) return "top";
        return "unknown";
    }

    void setup_face_geometry_() {
        faces_[0].id = WEST;
        faces_[0].n = float3(+1.0f, 0.0f, 0.0f);
        faces_[0].t1 = float3(0.0f, +1.0f, 0.0f);
        faces_[0].t2 = float3(0.0f, 0.0f, +1.0f);

        faces_[1].id = EAST;
        faces_[1].n = float3(-1.0f, 0.0f, 0.0f);
        faces_[1].t1 = float3(0.0f, +1.0f, 0.0f);
        faces_[1].t2 = float3(0.0f, 0.0f, +1.0f);

        faces_[2].id = SOUTH;
        faces_[2].n = float3(0.0f, +1.0f, 0.0f);
        faces_[2].t1 = float3(+1.0f, 0.0f, 0.0f);
        faces_[2].t2 = float3(0.0f, 0.0f, +1.0f);

        faces_[3].id = NORTH;
        faces_[3].n = float3(0.0f, -1.0f, 0.0f);
        faces_[3].t1 = float3(+1.0f, 0.0f, 0.0f);
        faces_[3].t2 = float3(0.0f, 0.0f, +1.0f);

        faces_[4].id = TOP;
        faces_[4].n = float3(0.0f, 0.0f, -1.0f);
        faces_[4].t1 = float3(+1.0f, 0.0f, 0.0f);
        faces_[4].t2 = float3(0.0f, +1.0f, 0.0f);
    }

    bool cell_is_valid_inlet_(LBM& lbm, const ulong n, const VkFaceData& face, const uint x, const uint y, const uint z) {
        (void)x;
        (void)y;
        if (z == 0u) return false; // keep bottom excluded
        if ((lbm.flags[n] & TYPE_S) != 0u) return false;
        if ((lbm.flags[n] & TYPE_E) == 0u) return false;

        if (!cfg_.inflow_only) return true;
        const float3 base_u = float3(lbm.u.x[n], lbm.u.y[n], lbm.u.z[n]);
        const float vn = dot(base_u, face.n);
        return vn > 1.0e-7f; // inflow-only side cells
    }

    void add_point_(VkFaceData& face, const ulong n, const uint x, const uint y, const uint z, LBM& lbm) {
        VkPoint p;
        p.n = n;
        p.x = x;
        p.y = y;
        p.z = z;
        p.base_u = float3(lbm.u.x[n], lbm.u.y[n], lbm.u.z[n]);
        face.points.push_back(p);
    }

    void collect_face_points_(LBM& lbm) {
        for (auto& face : faces_) {
            face.points.clear();
            face.uc = 0.0f;
            face.enabled = false;
        }

        const uint Nx = lbm.get_Nx();
        const uint Ny = lbm.get_Ny();
        const uint Nz = lbm.get_Nz();
        if (Nx < 2u || Ny < 2u || Nz < 2u) return;

        // West and east include corners; south and north skip x corners to keep a deterministic exclusive ownership.
        for (uint z = 1u; z + 1u < Nz; ++z) {
            for (uint y = 0u; y < Ny; ++y) {
                const ulong n_w = lbm.index(0u, y, z);
                if (cell_is_valid_inlet_(lbm, n_w, faces_[WEST], 0u, y, z)) {
                    add_point_(faces_[WEST], n_w, 0u, y, z, lbm);
                }
                const ulong n_e = lbm.index(Nx - 1u, y, z);
                if (cell_is_valid_inlet_(lbm, n_e, faces_[EAST], Nx - 1u, y, z)) {
                    add_point_(faces_[EAST], n_e, Nx - 1u, y, z, lbm);
                }
            }
            if (Nx > 2u) {
                for (uint x = 1u; x + 1u < Nx; ++x) {
                    const ulong n_s = lbm.index(x, 0u, z);
                    if (cell_is_valid_inlet_(lbm, n_s, faces_[SOUTH], x, 0u, z)) {
                        add_point_(faces_[SOUTH], n_s, x, 0u, z, lbm);
                    }
                    const ulong n_n = lbm.index(x, Ny - 1u, z);
                    if (cell_is_valid_inlet_(lbm, n_n, faces_[NORTH], x, Ny - 1u, z)) {
                        add_point_(faces_[NORTH], n_n, x, Ny - 1u, z, lbm);
                    }
                }
            }
        }

        // Top face includes full plane (z = Nz-1). No overlap with side loops above.
        const uint z_top = Nz - 1u;
        for (uint y = 0u; y < Ny; ++y) {
            for (uint x = 0u; x < Nx; ++x) {
                const ulong n_t = lbm.index(x, y, z_top);
                if (cell_is_valid_inlet_(lbm, n_t, faces_[TOP], x, y, z_top)) {
                    add_point_(faces_[TOP], n_t, x, y, z_top, lbm);
                }
            }
        }

        for (auto& face : faces_) {
            if (face.points.empty()) continue;
            float3 mean_u = float3(0.0f);
            for (const VkPoint& p : face.points) mean_u += p.base_u;
            mean_u /= (float)face.points.size();
            face.uc = (cfg_.uc_mode == VkInletUcMode::NORM_MEAN)
                ? length(mean_u)
                : fabsf(dot(mean_u, face.n));

            if (!(face.uc > 1.0e-7f)) {
                println("| VK inlet face   | " + string(face_name_(face.id)) + ": disabled (Uc is too small)               |");
                continue;
            }
            face.enabled = true;
        }
    }

    static ulong mix_seed_(const ulong seed, const uint face_id) {
        ulong x = seed ^ (0x9E3779B97F4A7C15ull * (ulong)(face_id + 1u));
        x ^= (x >> 33u);
        x *= 0xff51afd7ed558ccdull;
        x ^= (x >> 33u);
        x *= 0xc4ceb9fe1a85ec53ull;
        x ^= (x >> 33u);
        return x;
    }

    bool build_modes_for_seed_(const float u_ref, const float3& conv_dir, const ulong seed, std::vector<VkMode>& out_modes) {
        out_modes.clear();
        const float L = cfg_.L_lbm;
        if (!(L > 0.0f) || cfg_.nmodes <= 0) return false;

        const float delta_min = 1.0f; // lattice spacing on side planes
        const float k_max = pif / delta_min;
        float k_min = 2.0f * pif / (10.0f * L);
        if (!(k_min > 0.0f) || !std::isfinite(k_min)) k_min = 1.0e-4f;
        if (k_min >= 0.99f * k_max) {
            k_min = 0.1f * k_max;
            println("| VK inlet        | warning: adjusted k_min to keep k-band valid               |");
        }
        const float log_k_min = logf(k_min);
        const float log_k_max = logf(k_max);
        const float log_k_span = fmaxf(log_k_max - log_k_min, 1.0e-6f);

        std::mt19937_64 rng((unsigned long long)seed);
        std::uniform_real_distribution<float> uni01(0.0f, 1.0f);

        std::vector<float> a_raw((size_t)cfg_.nmodes, 0.0f);
        out_modes.resize((size_t)cfg_.nmodes);
        double sum_a2 = 0.0;

        for (int m = 0; m < cfg_.nmodes; ++m) {
            const float xi = ((float)m + uni01(rng)) / (float)cfg_.nmodes;
            const float k = expf(log_k_min + xi * log_k_span);

            // Isotropic direction in local (t1, t2, n) coordinates.
            const float zeta = 2.0f * uni01(rng) - 1.0f;
            const float az = 2.0f * pif * uni01(rng);
            const float r = sqrtf(fmaxf(0.0f, 1.0f - zeta * zeta));
            const float dir_x = r * cosf(az);
            const float dir_y = r * sinf(az);
            const float dir_z = zeta;
            const float kx = k * dir_x;
            const float ky = k * dir_y;
            const float kz = k * dir_z;

            const float kL = k * L;
            const float denom = powf(1.0f + kL * kL, 17.0f / 6.0f);
            const float W = (denom > 0.0f) ? (powf(k, 4.0f) / denom) : 0.0f;
            const float a = sqrtf(fmaxf(W, 0.0f));
            a_raw[(size_t)m] = a;
            sum_a2 += (double)a * (double)a;

            VkMode mode;
            mode.kx = kx;
            mode.ky = ky;
            mode.kz = kz;
            mode.omega = u_ref * (kx * conv_dir.x + ky * conv_dir.y + kz * conv_dir.z);
            mode.phix = 2.0f * pif * uni01(rng);
            mode.phiy = 2.0f * pif * uni01(rng);
            mode.phiz = 2.0f * pif * uni01(rng);
            out_modes[(size_t)m] = mode;
        }

        const double variance_raw = 0.5 * sum_a2;
        if (!(variance_raw > 0.0)) {
            out_modes.clear();
            return false;
        }
        const float scale = 1.0f / (float)sqrt(variance_raw); // unit-RMS basis, point-wise sigma applies later
        const float ax = cfg_.anisotropy_scale.x;
        const float ay = cfg_.anisotropy_scale.y;
        const float az = cfg_.anisotropy_scale.z;
        for (size_t m = 0u; m < out_modes.size(); ++m) {
            const float A = a_raw[m] * scale;
            out_modes[m].Ax = A * ax;
            out_modes[m].Ay = A * ay;
            out_modes[m].Az = A * az;
        }
        return true;
    }

    bool build_face_modes_(const float u_ref, const float3& conv_dir, const ulong seed) {
        for (auto& modes : face_modes_) modes.clear();

        bool any_active = false;
        for (const auto& face : faces_) {
            if (face.enabled && !face.points.empty()) {
                any_active = true;
                break;
            }
        }
        if (!any_active) return false;

        if (cfg_.same_realization_all_faces) {
            std::vector<VkMode> shared;
            if (!build_modes_for_seed_(u_ref, conv_dir, seed, shared)) return false;
            for (int fid = 0; fid < VK_FACE_COUNT; ++fid) {
                if (faces_[(size_t)fid].enabled && !faces_[(size_t)fid].points.empty()) {
                    face_modes_[(size_t)fid] = shared;
                }
            }
            return true;
        }

        bool built_any = false;
        for (int fid = 0; fid < VK_FACE_COUNT; ++fid) {
            if (!faces_[(size_t)fid].enabled || faces_[(size_t)fid].points.empty()) continue;
            if (!build_modes_for_seed_(u_ref, conv_dir, mix_seed_(seed, (uint)fid), face_modes_[(size_t)fid])) {
                return false;
            }
            built_any = true;
        }
        return built_any;
    }

    bool build_gpu_runtime_(LBM& lbm) {
        const ulong mode_count = (ulong)cfg_.nmodes;
        if (mode_count == 0ull) return false;
        for (int fid = 0; fid < VK_FACE_COUNT; ++fid) {
            if (!faces_[(size_t)fid].enabled || faces_[(size_t)fid].points.empty()) continue;
            if (face_modes_[(size_t)fid].size() != (size_t)mode_count) return false;
        }

        const ulong mode_stride = (ulong)VK_FACE_COUNT * mode_count;
        std::vector<float> mode_data((size_t)(10ull * mode_stride), 0.0f);
        auto set_mode = [&](const ulong face_id, const ulong m, const VkMode& mode) {
            const ulong idx = face_id * mode_count + m;
            mode_data[(size_t)idx] = mode.kx;
            mode_data[(size_t)(mode_stride + idx)] = mode.ky;
            mode_data[(size_t)(2ull * mode_stride + idx)] = mode.kz;
            mode_data[(size_t)(3ull * mode_stride + idx)] = mode.omega;
            mode_data[(size_t)(4ull * mode_stride + idx)] = mode.Ax;
            mode_data[(size_t)(5ull * mode_stride + idx)] = mode.Ay;
            mode_data[(size_t)(6ull * mode_stride + idx)] = mode.Az;
            mode_data[(size_t)(7ull * mode_stride + idx)] = mode.phix;
            mode_data[(size_t)(8ull * mode_stride + idx)] = mode.phiy;
            mode_data[(size_t)(9ull * mode_stride + idx)] = mode.phiz;
            };
        for (int fid = 0; fid < VK_FACE_COUNT; ++fid) {
            const auto& modes = face_modes_[(size_t)fid];
            for (ulong m = 0ull; m < (ulong)modes.size(); ++m) {
                set_mode((ulong)fid, m, modes[(size_t)m]);
            }
        }

        const uint D = lbm.get_D();
        const uint Dx = lbm.get_Dx();
        const uint Dy = lbm.get_Dy();
        const uint Dz = lbm.get_Dz();
        const uint nx_inner = lbm.get_Nx() / Dx;
        const uint ny_inner = lbm.get_Ny() / Dy;
        const uint nz_inner = lbm.get_Nz() / Dz;
        const uint Hx = Dx > 1u ? 1u : 0u;
        const uint Hy = Dy > 1u ? 1u : 0u;
        const uint Hz = Dz > 1u ? 1u : 0u;

        std::vector<std::vector<DomainPoint>> domain_points(D);
        double sigma_sum_global = 0.0;
        ulong sigma_count_global = 0ull;
        float sigma_min_global = FLT_MAX;
        float sigma_max_global = 0.0f;
        std::array<double, VK_FACE_COUNT> sigma_sum_face = {};
        std::array<ulong, VK_FACE_COUNT> sigma_count_face = {};
        std::array<float, VK_FACE_COUNT> sigma_min_face = {};
        std::array<float, VK_FACE_COUNT> sigma_max_face = {};
        sigma_min_face.fill(FLT_MAX);
        sigma_max_face.fill(0.0f);
        ulong map_mismatch_count = 0ull;
        ulong face_mismatch_count = 0ull;
        ulong local_flag_mismatch_count = 0ull;
        for (const VkFaceData& face : faces_) {
            if (!face.enabled || face.points.empty()) continue;
            for (const VkPoint& p : face.points) {
                const uint x = p.x;
                const uint y = p.y;
                const uint z = p.z;
                const uint dx = x / nx_inner;
                const uint dy = y / ny_inner;
                const uint dz = z / nz_inner;
                const uint domain = dx + (dy + dz * Dy) * Dx;
                if (domain >= D) continue;

                const ulong lNx = lbm.lbm_domain[domain]->get_Nx();
                const ulong lNy = lbm.lbm_domain[domain]->get_Ny();
                const uint px = x % nx_inner;
                const uint py = y % ny_inner;
                const uint pz = z % nz_inner;
                const ulong lx = (ulong)px + (ulong)Hx;
                const ulong ly = (ulong)py + (ulong)Hy;
                const ulong lz = (ulong)pz + (ulong)Hz;

                const float u_char = (cfg_.uc_mode == VkInletUcMode::NORM_MEAN)
                    ? length(p.base_u)
                    : fabsf(dot(p.base_u, face.n));
                const float sigma_local = cfg_.ti > 0.0f ? (cfg_.ti * u_char) : cfg_.sigma_lbm;
                if (!(sigma_local > 0.0f)) continue;

                DomainPoint dp;
                dp.local_n = lx + (ly + lz * lNy) * lNx;
                dp.face_id = (uchar)face.id;
                dp.px = (float)x;
                dp.py = (float)y;
                dp.pz = (float)z;
                dp.base_u = p.base_u;
                dp.sigma = sigma_local;

                // Debug safety check: ensure global->local mapping is exact.
                const uint dom_x = domain % Dx;
                const uint dom_y = (domain / Dx) % Dy;
                const uint dom_z = domain / (Dx * Dy);
                const uint rx = (uint)(lx - (ulong)Hx) + dom_x * nx_inner;
                const uint ry = (uint)(ly - (ulong)Hy) + dom_y * ny_inner;
                const uint rz = (uint)(lz - (ulong)Hz) + dom_z * nz_inner;
                if (rx != x || ry != y || rz != z) {
                    map_mismatch_count++;
                    if (map_mismatch_count <= 3ull) {
                        println("| VK inlet warn   | map mismatch");
                    }
                }
                const bool on_face =
                    (face.id == WEST && rx == 0u) ||
                    (face.id == EAST && rx + 1u == lbm.get_Nx()) ||
                    (face.id == SOUTH && ry == 0u) ||
                    (face.id == NORTH && ry + 1u == lbm.get_Ny()) ||
                    (face.id == TOP && rz + 1u == lbm.get_Nz());
                if (!on_face) {
                    face_mismatch_count++;
                    if (face_mismatch_count <= 3ull) {
                        println("| VK inlet warn   | face mismatch");
                    }
                }
                const uchar lf = lbm.lbm_domain[domain]->flags[dp.local_n];
                if (((lf & TYPE_E) == 0u) || ((lf & TYPE_S) != 0u)) {
                    local_flag_mismatch_count++;
                    if (local_flag_mismatch_count <= 3ull) {
                        println("| VK inlet warn   | local flag mismatch|");
                    }
                }
                domain_points[domain].push_back(dp);

                sigma_sum_global += (double)sigma_local;
                sigma_count_global++;
                sigma_min_global = fminf(sigma_min_global, sigma_local);
                sigma_max_global = fmaxf(sigma_max_global, sigma_local);
                if (face.id >= 0 && face.id < VK_FACE_COUNT) {
                    const size_t fid = (size_t)face.id;
                    sigma_sum_face[fid] += (double)sigma_local;
                    sigma_count_face[fid]++;
                    sigma_min_face[fid] = fminf(sigma_min_face[fid], sigma_local);
                    sigma_max_face[fid] = fmaxf(sigma_max_face[fid], sigma_local);
                }
            }
        }

        domains_.clear();
        domains_.resize(D);
        uint active_domains = 0u;
        for (uint d = 0u; d < D; ++d) {
            if (domain_points[d].empty()) continue;

            Device& device = const_cast<Device&>(lbm.lbm_domain[d]->get_device());
            auto rt = std::make_unique<DomainRuntime>();
            rt->active = true;
            rt->point_count = (ulong)domain_points[d].size();
            rt->mode_count = mode_count;
            rt->mode_stride = mode_stride;

            rt->point_cell = Memory<ulong>(device, rt->point_count, 1u, true, true, 0ull, false);
            rt->point_face = Memory<uchar>(device, rt->point_count, 1u, true, true, (uchar)0u, false);
            rt->point_data = Memory<float>(device, rt->point_count, 7u, true, true, 0.0f, false);
            rt->mode_data = Memory<float>(device, rt->mode_stride, 10u, true, true, 0.0f, false);

            for (ulong i = 0ull; i < rt->point_count; ++i) {
                const DomainPoint& dp = domain_points[d][(size_t)i];
                rt->point_cell[i] = dp.local_n;
                rt->point_face[i] = dp.face_id;
                rt->point_data[i] = dp.px;
                rt->point_data[rt->point_count + i] = dp.py;
                rt->point_data[2ull * rt->point_count + i] = dp.pz;
                rt->point_data[3ull * rt->point_count + i] = dp.base_u.x;
                rt->point_data[4ull * rt->point_count + i] = dp.base_u.y;
                rt->point_data[5ull * rt->point_count + i] = dp.base_u.z;
                rt->point_data[6ull * rt->point_count + i] = dp.sigma;
            }
            rt->point_cell.write_to_device();
            rt->point_face.write_to_device();
            rt->point_data.write_to_device();

            for (ulong m = 0ull; m < rt->mode_stride; ++m) {
                rt->mode_data[m] = mode_data[(size_t)m];
                rt->mode_data[rt->mode_stride + m] = mode_data[(size_t)(mode_stride + m)];
                rt->mode_data[2ull * rt->mode_stride + m] = mode_data[(size_t)(2ull * mode_stride + m)];
                rt->mode_data[3ull * rt->mode_stride + m] = mode_data[(size_t)(3ull * mode_stride + m)];
                rt->mode_data[4ull * rt->mode_stride + m] = mode_data[(size_t)(4ull * mode_stride + m)];
                rt->mode_data[5ull * rt->mode_stride + m] = mode_data[(size_t)(5ull * mode_stride + m)];
                rt->mode_data[6ull * rt->mode_stride + m] = mode_data[(size_t)(6ull * mode_stride + m)];
                rt->mode_data[7ull * rt->mode_stride + m] = mode_data[(size_t)(7ull * mode_stride + m)];
                rt->mode_data[8ull * rt->mode_stride + m] = mode_data[(size_t)(8ull * mode_stride + m)];
                rt->mode_data[9ull * rt->mode_stride + m] = mode_data[(size_t)(9ull * mode_stride + m)];
            }
            rt->mode_data.write_to_device();

            rt->kernel_apply = Kernel(
                device,
                rt->point_count,
                "vk_inlet_apply",
                (uint)0u, 0.0f, 0.0f, 0.0f,
                rt->point_count,
                rt->mode_count,
                rt->mode_stride,
                rt->point_cell, rt->point_face, rt->point_data, rt->mode_data,
                lbm.lbm_domain[d]->u
            );

            domains_[d] = std::move(rt);
            active_domains++;
        }

        if (active_domains == 0u) return false;
        println("| VK inlet backend| GPU on-the-fly kernels on ");
        if (map_mismatch_count > 0ull || face_mismatch_count > 0ull || local_flag_mismatch_count > 0ull) {
            println("| VK inlet warn   | mapping checks");
        }
        if (sigma_count_global > 0ull) {
            const float sigma_mean = (float)(sigma_sum_global / (double)sigma_count_global);
            println("| VK inlet sigma  | global min/mean/max = " +
                to_string(sigma_min_global, 6u) + " / " +
                to_string(sigma_mean, 6u) + " / " +
                to_string(sigma_max_global, 6u) + " (LBM)                    |");
            for (int fid = 0; fid < VK_FACE_COUNT; ++fid) {
                const ulong cnt = sigma_count_face[(size_t)fid];
                if (cnt == 0ull) continue;
                const float mean_f = (float)(sigma_sum_face[(size_t)fid] / (double)cnt);
            }
        }
        return true;
    }

    void compute_time_params_(const ulong t, uint& use_interp, float& t0, float& t1, float& alpha) const {
        const ulong stride = cfg_.update_stride > 1 ? (ulong)cfg_.update_stride : 1ull;
        if (stride <= 1ull) {
            use_interp = 0u;
            t0 = (float)t;
            t1 = t0;
            alpha = 0.0f;
            return;
        }
        if (cfg_.stride_interpolation) {
            const ulong anchor = (t / stride) * stride;
            use_interp = 1u;
            t0 = (float)anchor;
            t1 = (float)(anchor + stride);
            alpha = (float)(t - anchor) / (float)stride;
        }
        else {
            const ulong hold_t = (t / stride) * stride;
            use_interp = 0u;
            t0 = (float)hold_t;
            t1 = t0;
            alpha = 0.0f;
        }
    }

private:
    VkInletRuntimeConfig cfg_;
    std::array<VkFaceData, VK_FACE_COUNT> faces_;
    std::array<std::vector<VkMode>, VK_FACE_COUNT> face_modes_;
    std::vector<std::unique_ptr<DomainRuntime>> domains_;
    bool active_ = false;
    ulong last_applied_t_ = max_ulong;
};


void main_setup() {
    println("|-----------------------------------------------------------------------------|");
    println("|                                                                             |");
    println("|      LatticeUrbanWind LUW: Towards Micrometeorology Fastest Simulation      |");
    println("|                                                                             |");
    println("|                                        Developed by Huanxia Wei's Team      |");
    println("|                                        Version - v3.0-251010                |");
    println("|                                                                             |");
    println("|-----------------------------------------------------------------------------|");

    // ---------------------- 直接使用嵌入式配置 -----------------------------------
    // /data02/WRF_data/WRF_TKE
    std::string default_path = "/public/home/wenlin5/WRF_TKE";  // 设置您的项目目录路径，例如："E:/WRF_LBM/LatticeUrbanWind-main"
    std::vector<InflowSample> inflow_samples;
    std::mutex inflow_mutex; // 用于线程安全
    std::string parent;
    {
        println("| 请输入项目数据目录路径:                      |");
        println("| 例如: F:/WRF_LBM/dataset 或 E:/WRF_LBM/LatticeUrbanWind-main            |");
        println("| 直接按回车使用默认路径:" + default_path + "                            |");

        std::string path_input;
        std::getline(std::cin, path_input);

        // 路径处理函数
        auto trim = [](std::string s) {
            const char* ws = " \t";
            size_t b = s.find_first_not_of(ws), e = s.find_last_not_of(ws);
            return (b == std::string::npos) ? "" : s.substr(b, e - b + 1);
            };

        auto unquote = [&trim](std::string s) {
            s = trim(s);
            if (s.size() >= 2) {
                char q = s.front();
                if ((q == '"' || q == '\'') && s.back() == q) {
                    s = trim(s.substr(1, s.size() - 2));
                }
            }
            return s;
            };

        // 处理输入路径
        path_input = unquote(path_input);
        if (path_input.empty()) {
            // 如果用户直接按回车，使用默认路径
            parent = default_path;
            println("| 使用默认路径: " + parent + "                                       |");
        }
        else {
            // 使用用户输入的路径
            parent = std::filesystem::path(path_input).make_preferred().string();
            println("| 使用输入路径: " + parent + "                                       |");
        }
    }

    // ---------------------- 直接设置所有配置参数 -----------------------------------

   /* float z_si_offset = 0.0f;*/
    float cell_m = 5.0f;
    std::string downstream_bc = "+y";
    std::string downstream_bc_yaw = "0";
    uint memory = 4000u;
    //float3 si_size = float3(3020.0f, 5000.0f, 500.0f);
    float3 si_size = float3(3020.0f, 4800.0f, 480.0f);
    /* si_size.z += z_si_offset;*/
    uint Dx = 2u, Dy = 2u, Dz = 1u;
    const ulong lbm_T = 28800ull; //7861ull 总时间步数


    std::string conf_used_path = "Embedded configuration";
    bool use_high_order = true;
    bool flux_correction = true;

    // 更新配置路径显示
    conf_used_path = "Embedded configuration (no .luw file needed)";

    // 浮点数格式化函数（用于后续显示）
    auto fmtf = [](float v, int prec = 2) {
        std::ostringstream os;
        os << std::fixed << std::setprecision(prec) << v;
        return os.str();
        };

    // ---------------------- 添加时均场变量 -----------------------------------
    // 时均场累积变量s
    std::vector<float> mean_u_x, mean_u_y, mean_u_z;
    std::vector<float> mean_rho;
    ulong total_cells = 0ull;
    ulong time_average_count = 0ull;  // 时均计数
    const uint vtk_start = 22000u;
    const uint vtk_dt = 1000u;
    const ulong time_average_start = 24000ull;  // 从10000步开始计算时均
    const ulong time_average_interval = 200ull;  // 每100步采样一次   

    std::string output_dir1 = parent + "/cfd_timeave/";
    std::string output_dir2 = parent + "/cfd_tem/";



    // 采样范围（物理坐标，单位：米）
    float sample_xkm = 3000.0f;
    float sample_ykm = 3000.0f;
    float x_min = (si_size.x - sample_xkm) / 2.0f, x_max = (si_size.x + sample_xkm) / 2.0f;
    float y_min = (si_size.x - sample_ykm) / 2.0f, y_max = (si_size.x + sample_ykm) / 2.0f;
    float z_min = 10.0f, z_max = 300.0f;
    float sample_interval_xy = 10.0f;  // x,y方向采样间隔10米   // 两分半一个
    float sample_interval_z = 10.0f;   // z方向采样间隔20米

    // ------------------------------- 风向模拟循环 -----------------------------------

    // 设置路径
    std::string stl_path = parent + "/stl/";
    std::string base_name = std::filesystem::path(stl_path).stem().string();



    // 读取multiple_inflow_condition.csv获取风条件名称
    std::string inflow_csv_path = parent + "/Profiles_200.csv";

    std::vector<std::string> condition_names; // 存储风条件名称
    std::vector<std::vector<SamplePoint>> all_condition_samples;

    // 读取CSV文件标题行获取风条件名称
    std::ifstream csv_file(inflow_csv_path);
    std::string line;
    // 读取标题行
    std::getline(csv_file, line);
    std::stringstream header_ss(line);
    std::string header_cell;
    std::vector<std::string> header_columns;

    while (std::getline(header_ss, header_cell, ',')) {
        header_columns.push_back(header_cell);
    }

    // 提取风条件名称（从第6列开始）
    for (size_t i = 5; i < header_columns.size(); i++) {
        condition_names.push_back(header_columns[i]); // v1, v2, v3, ..., v22
    }
    // 获取所有STL文件
    std::vector<std::string> stl_files;
    for (const auto& entry : std::filesystem::directory_iterator(stl_path)) {
        if (!entry.is_regular_file()) continue;
        if (entry.path().extension() == ".stl") {
            stl_files.push_back(entry.path().string());
        }
    }

    // 为每个风条件创建样本数据
    all_condition_samples.resize(condition_names.size());

    while (std::getline(csv_file, line)) {
        std::vector<float> row;
        std::stringstream ss(line);
        std::string cell;

        while (std::getline(ss, cell, ',')) {
            row.push_back(std::stof(cell));
        }

        float3 position(row[0], row[1], row[2]);

        // 为每个风条件创建采样点
        for (size_t i = 0; i < condition_names.size(); i++) {
            float wind_speed_y = row[5 + i];  // 第6列对应v1，第7列对应v2，以此类推

            SamplePoint sp;
            sp.p = position;
            sp.u = float3(0.0f, wind_speed_y, 0.0f);

            all_condition_samples[i].push_back(sp);
        }
    }
    csv_file.close();



    // =====================  遍历读取参考风速  ========================

    std::ifstream file(inflow_csv_path);
    std::vector<float> value_list;

    // 跳过前五行
    for (int i = 0; i < 5; i++) {
        std::getline(file, line);
    }

    // 读取第六行
    std::getline(file, line);
    std::stringstream ss(line);
    std::string cell;

    // 跳过前5列
    for (int i = 0; i < 5; i++) {
        std::getline(ss, cell, ',');
    }

    // 读取剩余所有列
    while (std::getline(ss, cell, ',')) {
        if (!cell.empty()) {
            value_list.push_back(std::stof(cell));
        }
    }

    // 遍历输出value_list中的所有值
    std::cout << "value_list中的值：" << std::endl;
    for (size_t i = 0; i < value_list.size(); i++) {
        std::cout << "索引 " << i << ": " << value_list[i] << std::endl;
    }


    // =====================  遍历读取参考风速  ========================




    //遍历风条件
    for (size_t inflow_index = 0; inflow_index < all_condition_samples.size(); inflow_index++) {
        const auto& current_samples = all_condition_samples[inflow_index];
        std::string condition_name = (inflow_index < condition_names.size()) ? condition_names[inflow_index] : "v" + std::to_string(inflow_index + 1);

        std::vector<float3> P, Uv;
        std::vector<float3> P_converted, Uv_converted;
        P_converted.reserve(current_samples.size());
        Uv_converted.reserve(current_samples.size());


        /*printf("si_ref_u  %.2f", si_ref_u);*/

        // ---------------------- 计算域参数 -----------------------------------

        const float lbm_ref_u = 0.025f;
        float si_ref_u = value_list[inflow_index % value_list.size()];
        const float u_scale = lbm_ref_u / si_ref_u;
        const float si_nu = 1.7894e-05f, si_rho = 1.225f;
        const uint Nx_cells = std::max(1, (int)(si_size.x / cell_m + 0.5f));
        const uint Ny_cells = std::max(1, (int)(si_size.y / cell_m + 0.5f));

        int sponge_cells_cfg = std::max(1, (int)std::lround(sponge_thickness_m / cell_m));
        bool top_sponge_grid_extend = false;
        int top_sponge_side_ref_z_cap = -1;
        const uint Nz_cells_core = std::max(1, (int)(si_size.z / cell_m + 0.5f));
        const bool sponge_mode_supported_pre = (sponge_ref_mode == 0);
        const bool sponge_has_vertical_room_pre = (Nz_cells_core > 2u);
        top_sponge_grid_extend = enable_top_sponge && sponge_tau_s > 0.0f && sponge_mode_supported_pre && sponge_has_vertical_room_pre;
        const uint Nz_cells = Nz_cells_core + (top_sponge_grid_extend ? (uint)sponge_cells_cfg : 0u);
        top_sponge_side_ref_z_cap = top_sponge_grid_extend ? (int)Nz_cells_core - 1 : -1;

        const uint3 lbm_N = uint3(Nx_cells, Ny_cells, Nz_cells);
        const uint mem_per_dev_mb = vram_required_mb_per_device(lbm_N.x, lbm_N.y, lbm_N.z, Dx, Dy, Dz);
        const uint mem_total_mb = vram_required_mb_total(lbm_N.x, lbm_N.y, lbm_N.z, Dx, Dy, Dz);
        units.set_m_kg_s((float)lbm_N.y, lbm_ref_u, 1.0f, si_size.y, si_ref_u, si_rho);
        /*const float z_off = units.x(z_si_offset);*/
        const float lbm_nu = units.nu(si_nu);


        LBM lbm(lbm_N, Dx, Dy, Dz, lbm_nu);
        float lbm_x = units.x(si_size.x);
        float lbm_y = units.x(si_size.y);
        float lbm_z = units.x(si_size.z);

        uint3 physical_origin_index = uint3((uint)(lbm_x / 2.0f), (uint)(lbm_x / 2.0f), 0u);
        printf("LBM尺寸%f, %f, %f\n", lbm_x, lbm_y, lbm_z);
        printf("物理原点对应索引%u, %u, %u\n", physical_origin_index.x, physical_origin_index.y, physical_origin_index.z);
        float a = (float)physical_origin_index.x;

        const float3 origin_lbmu = lbm.position(0u, 0u, 0u);   // (0.5,0.5,0.5)
        const float z0_lbmu = origin_lbmu.z;
        printf("lbm角点 (%.2f, %.2f, %.2f)\n", origin_lbmu.x, origin_lbmu.y, origin_lbmu.z);


        // 海绵层更新函数
        auto update_top_sponge = [&](const bool show_info) {
            int ns = sponge_cells_cfg;
            if (ns < 1) ns = 1;
            if (lbm_N.z > 2u) {
                const int ns_max = (int)lbm_N.z - 2;
                if (ns > ns_max) ns = ns_max;
            }
            sponge_n_cells = ns;

            const float dt_si = cell_m * (lbm_ref_u / si_ref_u);
            sponge_inv_tau_lbmu = (sponge_tau_s > 0.0f) ? (dt_si / sponge_tau_s) : 0.0f;

            const bool mode_supported = (sponge_ref_mode == 0);
            const bool has_vertical_room = (Nz_cells_core > 2u);
            top_sponge_active = top_sponge_grid_extend && sponge_tau_s > 0.0f && mode_supported && has_vertical_room;

            };



        auto downstream_face_id_from_bc = [](const std::string& bc) -> int {
            if (bc == "-x") return 0;
            if (bc == "+x") return 1;
            if (bc == "-y") return 2;
            if (bc == "+y") return 3;
            return -1;
            };
        auto buffer_face_id_from_bc = [](const std::string& bc) -> int {
            if (bc == "-x") return 1;      // west (x=0)
            if (bc == "+x") return 2;      // east (x=Nx-1)
            if (bc == "-y") return 3;      // south (y=0)
            if (bc == "+y") return 4;      // north (y=Ny-1)
            return 0;                      // none/unknown
            };
        auto profile_downstream_bc_from_dir = [](const float dir_x, const float dir_y) -> std::string {
            if (fabsf(dir_x) >= fabsf(dir_y)) {
                return dir_x >= 0.0f ? "+x" : "-x";
            }
            return dir_y >= 0.0f ? "+y" : "-y";
            };

        auto update_buffer_nudging = [&]( const std::string& downstream_bc_runtime) {
            buffer_downstream_face_id = buffer_face_id_from_bc(downstream_bc_runtime);

            const uint min_dim = std::min(lbm_N.x, std::min(lbm_N.y, lbm_N.z));
            const uint max_nbuf = std::max(1u, min_dim / 4u);
            int nbuf = (int)std::lround(buffer_thickness_m / cell_m);
            if (nbuf < 1) nbuf = 1;
            if ((uint)nbuf > max_nbuf) nbuf = (int)max_nbuf;
            buffer_n_cells = nbuf;

            const float dt_si = cell_m * (lbm_ref_u / si_ref_u);
            buffer_inv_tau_lbmu = (buffer_tau_s > 0.0f) ? (dt_si / buffer_tau_s) : 0.0f;
            buffer_nudging_active = enable_buffer_nudging && buffer_tau_s > 0.0f;
            };

        auto make_vk_runtime_config = [&](const std::string& downstream_bc_runtime) {
            VkInletRuntimeConfig cfg;
            cfg.enable = vk_inlet_settings.enable;
            cfg.ti = vk_inlet_settings.ti;
            cfg.sigma_lbm = units.u(vk_inlet_settings.sigma_si);
            cfg.L_lbm = units.x(vk_inlet_settings.L_si);
            cfg.nmodes = vk_inlet_settings.nmodes;
            cfg.seed = vk_inlet_settings.seed;
            cfg.update_stride = vk_inlet_settings.update_stride;
            cfg.uc_mode = vk_inlet_settings.uc_mode;
            cfg.same_realization_all_faces = vk_inlet_settings.same_realization_all_faces;
            cfg.stride_interpolation = vk_inlet_settings.stride_interpolation;
            cfg.inflow_only = vk_inlet_settings.inflow_only;
            cfg.anisotropy_scale = vk_inlet_settings.anisotropy_scale;
            // Keep parsed for compatibility with existing config/deck fields.
            cfg.downstream_face_id = downstream_face_id_from_bc(downstream_bc_runtime);
            if (cfg.enable && !(cfg.L_lbm > 0.0f)) {
                println("| WARNING: vk_inlet_l converts to non-positive LBM value. Disabled.            |");
                cfg.enable = false;
            }
            if (cfg.enable && !(cfg.ti > 0.0f || cfg.sigma_lbm > 0.0f)) {
                println("| WARNING: vk_inlet_ti/sigma converts to non-positive LBM value. Disabled.     |");
                cfg.enable = false;
            }
            if (cfg.enable && cfg.ti > 0.0f && cfg.sigma_lbm > 0.0f) {
                println("| VK inlet note   | TI mode is active; vk_inlet_sigma acts only as fallback.   |");
            }
            if (!(std::isfinite(cfg.anisotropy_scale.x) && std::isfinite(cfg.anisotropy_scale.y) && std::isfinite(cfg.anisotropy_scale.z) &&
                cfg.anisotropy_scale.x >= 0.0f && cfg.anisotropy_scale.y >= 0.0f && cfg.anisotropy_scale.z >= 0.0f)) {
                println("| WARNING: vk_inlet_anisotropy has invalid component(s). Reset to [1,1,1].     |");
                cfg.anisotropy_scale = float3(1.0f, 1.0f, 1.0f);
            }
            if (cfg.nmodes > k_vk_nmodes_max) cfg.nmodes = k_vk_nmodes_max;
            if (cfg.nmodes <= 0) cfg.nmodes = k_vk_nmodes_default;
            if (cfg.update_stride <= 0) cfg.update_stride = 1;
            return cfg;
            };

        //====================================================坐标偏移，对准lbm底面，否则风廓线插值出错！============================================================
        for (const auto& sample : current_samples) {
            // 位置坐标转换：物理坐标 -> LBM坐标 + Z偏移
            float3 pos_converted = float3(
                units.x(sample.p.x),
                units.x(sample.p.y),
                units.x(sample.p.z) + origin_lbmu.z  // Z物理坐标转LBM坐标 + 偏移
            );
            float3 vel_converted = float3(
                sample.u.x * u_scale,
                sample.u.y * u_scale,
                sample.u.z * u_scale
            );

            P_converted.push_back(pos_converted);
            Uv_converted.push_back(vel_converted);
        }
        P = P_converted;
        Uv = Uv_converted;

        const uint Nx = lbm_N.x, Ny = lbm_N.y, Nz = lbm_N.z;

        //===================================================================================功能选择================================================================================

        // select your fuction: 如果想输出风廓线采样，令a=inflow_sample；若想输出数据集采样，令a=data_sample

        std::string vtk = "open";
        std::string timeaverage = "open";


        // 遍历八个风向
        for (size_t file_index = 0; file_index < stl_files.size(); file_index++) {
            std::string stl_path = stl_files[file_index];
            std::string stl_filename = std::filesystem::path(stl_path).filename().string();
            std::string base_name = stl_filename.substr(0, stl_filename.find_last_of('.'));


            // =======================================补缺代码：检查输出文件是否已存在=============================================
            // 定义两个输出路径
            std::string path_mean = output_dir1 + condition_name + "_" + base_name + "_ave.npy";
            std::string path_inst = output_dir2 + condition_name + "_" + base_name + "_tem.npy";

            // 如果两个文件都存在，则跳过
            //if (std::filesystem::exists(path_inst)) {
            //    println("| 文件已存在，跳过: " + condition_name + " - " + stl_filename + " |");
            //    continue; // 跳过当前风向，继续下一个
            //}

            if (std::filesystem::exists(path_mean) && std::filesystem::exists(path_mean)) {
                println("| 文件已存在，跳过: " + condition_name + " - " + stl_filename + " |");
                continue; // 跳过当前风向，继续下一个
            }

            Mesh* mesh = read_stl(stl_path);
            float3 stl_dimensions = get_stl_dimensions(stl_path);
            float stl_x = units.x(stl_dimensions.x);
            float stl_y = units.x(stl_dimensions.y);
            float stl_z = units.x(stl_dimensions.z);

            float3 center = float3(a, a, 0.0f);

            float scalex = stl_x / stl_dimensions.x;
            float scaley = stl_y / stl_dimensions.y;
            float scalez = stl_z / stl_dimensions.z;
            float scale = (scalex + scaley + scalez) / 3;
            mesh->scale(scale);
            mesh->translate(center);

            // 重新初始化LBM（为每个风向创建新的模拟）
            LBM lbm(lbm_N, Dx, Dy, Dz, lbm_nu);
            lbm.voxelize_mesh_on_device(mesh);
            update_top_sponge(true);
            update_buffer_nudging("+y");

            // -------------------------------boundary condition -------------------------------

            KNNInterpolatorHD knn_hd(P, Uv);  // 使用相同的P, Uv数据

            InletVelocityFieldHD inlet_hd(knn_hd, z0_lbmu, 0.0f);
            //apply_inlet_outlet_hd(lbm, downstream_bc, inlet_hd);

            apply_inlet_outlet_hd(lbm, downstream_bc, inlet_hd, false, 500000ull, true, top_sponge_side_ref_z_cap);

            VkInletRuntimeConfig vk_runtime = make_vk_runtime_config(downstream_bc);
            std::unique_ptr<VonKarmanInletUpdater> vk_updater;
            vk_updater = std::make_unique<VonKarmanInletUpdater>(vk_runtime);

            if (flux_correction) {
                double avg_du = 0.0, net_b = 0.0, net_a = 0.0;
                auto eval = [&](const float3& q)->float3 { return inlet_hd(q); };
                apply_flux_correction(lbm, downstream_bc, eval, /*show_report=*/true,
                    &avg_du, &net_b, &net_a);
            }

            // ------------------------------------------------------------------- graphics & run --------------------------------------------------------------------
            lbm.graphics.visualization_modes = VIS_FLAG_SURFACE | VIS_Q_CRITERION;

            const std::string vtk_dir = parent + "/vtk/" + condition_name + "_" + base_name + "_";
            std::filesystem::create_directories(std::filesystem::path(vtk_dir).parent_path());

            // 初始化临时时均场变量
            total_cells = lbm.get_Nx() * lbm.get_Ny() * lbm.get_Nz();
            std::vector<float> sum_u_x(total_cells, 0.0f);
            std::vector<float> sum_u_y(total_cells, 0.0f);
            std::vector<float> sum_u_z(total_cells, 0.0f);
            // 添加瞬时场变量（用于存储最后一步）
            std::vector<float> instant_u_x(total_cells, 0.0f);
            std::vector<float> instant_u_y(total_cells, 0.0f);
            std::vector<float> instant_u_z(total_cells, 0.0f);
            std::vector<float> instant_rho(total_cells, 0.0f);

            // B. 用于累积 "速度平方和" (计算时均 TKE)
            std::vector<float> sum_sq_u_x(total_cells, 0.0f);
            std::vector<float> sum_sq_u_y(total_cells, 0.0f);
            std::vector<float> sum_sq_u_z(total_cells, 0.0f);


            // 逐步运行模拟
            for (ulong current_step = 0ull; current_step < lbm_T; current_step++) {

                if (vk_updater && vk_updater->active()) {
                    vk_updater->update(lbm, lbm.get_t()); 
                }

                // 运行1个时间步
                lbm.run(1u);

                // VTK输出
                if (lbm.get_t() >= vtk_start && lbm.get_t() % vtk_dt == 0u && vtk == "open") {
                    lbm.u.write_device_to_vtk(vtk_dir, true);
                    lbm.rho.write_device_to_vtk(vtk_dir, true);
                }

                // 检查是否在当前时均窗口内
                if (lbm.get_t() >= time_average_start && lbm.get_t() % time_average_interval == 0u && timeaverage == "open") {
                    // 累积当前窗口的数据
                    time_average_count++;

                    lbm.u.read_from_device();
                    lbm.rho.read_from_device();

                    for (ulong n = 0ull; n < total_cells; n++) {
                        float ux = lbm.u.x[n];
                        float uy = lbm.u.y[n];
                        float uz = lbm.u.z[n];

                        // 累积速度 (用于计算 Mean Velocity)
                        sum_u_x[n] += ux;
                        sum_u_y[n] += uy;
                        sum_u_z[n] += uz;

                        // 累积速度平方 (用于计算 Mean TKE)
                        sum_sq_u_x[n] += ux * ux;
                        sum_sq_u_y[n] += uy * uy;
                        sum_sq_u_z[n] += uz * uz;
                    }
                }
            }

            // 检查是否到达窗口结束，输出时均场

            if (time_average_count > 0) {
                // 1. 确保获取的是当前最后一步的瞬时速度
                // 虽然循环里read过，但为了保险起见，确保拿到的是当前时刻 t 的数据
                lbm.u.read_from_device();

                std::vector<float> mean_U_phys(total_cells), mean_V_phys(total_cells), mean_W_phys(total_cells);
                std::vector<float> mean_TKE_phys(total_cells);

                // 2. 瞬时场数据
                std::vector<float> inst_U_phys(total_cells), inst_V_phys(total_cells), inst_W_phys(total_cells);
                std::vector<float> inst_TKE_phys(total_cells);

                float u_scale_sq = u_scale * u_scale; // TKE单位换算因子

                for (ulong n = 0ull; n < total_cells; n++) {
                    // ---------------------------------------------------------
                    // A. 计算时均量 (Mean Field)
                    // ---------------------------------------------------------
                    // LBM单位下的平均值
                    float mean_ux_lbm = sum_u_x[n] / time_average_count;
                    float mean_uy_lbm = sum_u_y[n] / time_average_count;
                    float mean_uz_lbm = sum_u_z[n] / time_average_count;

                    // LBM单位下的平方平均值
                    float mean_sq_ux = sum_sq_u_x[n] / time_average_count;
                    float mean_sq_uy = sum_sq_u_y[n] / time_average_count;
                    float mean_sq_uz = sum_sq_u_z[n] / time_average_count;

                    // 计算方差 (Variance = E[x^2] - (E[x])^2)
                    float var_ux = std::max(0.0f, mean_sq_ux - mean_ux_lbm * mean_ux_lbm);
                    float var_uy = std::max(0.0f, mean_sq_uy - mean_uy_lbm * mean_uy_lbm);
                    float var_uz = std::max(0.0f, mean_sq_uz - mean_uz_lbm * mean_uz_lbm);

                    // 存入时均数组 (转换为物理单位)
                    mean_U_phys[n] = mean_ux_lbm / u_scale;
                    mean_V_phys[n] = mean_uy_lbm / u_scale;
                    mean_W_phys[n] = mean_uz_lbm / u_scale;
                    // Mean TKE = 0.5 * (var_u + var_v + var_w)
                    mean_TKE_phys[n] = 0.5f * (var_ux + var_uy + var_uz) / u_scale_sq;

                    // ---------------------------------------------------------
                    // B. 计算瞬时量 (Instantaneous Field)
                    // ---------------------------------------------------------
                    // 获取当前最后一步的 LBM 速度
                    float inst_ux_lbm = lbm.u.x[n];
                    float inst_uy_lbm = lbm.u.y[n];
                    float inst_uz_lbm = lbm.u.z[n];

                    // 计算瞬时脉动 (u' = u_inst - u_mean)
                    float u_prime = inst_ux_lbm - mean_ux_lbm;
                    float v_prime = inst_uy_lbm - mean_uy_lbm;
                    float w_prime = inst_uz_lbm - mean_uz_lbm;

                    // 存入瞬时数组 (转换为物理单位)
                    inst_U_phys[n] = inst_ux_lbm /u_scale;
                    inst_V_phys[n] = inst_uy_lbm / u_scale;
                    inst_W_phys[n] = inst_uz_lbm / u_scale;
                    // Inst TKE = 0.5 * (u'^2 + v'^2 + w'^2)
                    inst_TKE_phys[n] = 0.5f * (u_prime * u_prime + v_prime * v_prime + w_prime * w_prime) / u_scale_sq;
                }


                
                // 获取网格尺寸
                uint Nx = lbm.get_Nx();
                uint Ny = lbm.get_Ny();
                uint Nz = lbm.get_Nz();

                // -----------------------------------------------------------
                // 使用新函数保存 (带标准 Numpy Header)
                // -----------------------------------------------------------

                // 1. 保存时均场
                save_npy_4channel(lbm,
                   path_mean,
                   mean_U_phys, mean_V_phys, mean_W_phys, mean_TKE_phys, // 数据源
                   x_min, x_max, y_min, y_max, z_min, z_max,             // 采样范围
                   sample_interval_xy, sample_interval_z                 // 采样间隔
                );

                // 2. 保存瞬时场
                save_npy_4channel(lbm,
                    path_inst,
                    inst_U_phys, inst_V_phys, inst_W_phys, inst_TKE_phys, // 数据源
                    x_min, x_max, y_min, y_max, z_min, z_max,
                    sample_interval_xy, sample_interval_z
                );

                println("| 数据保存完成 (标准NPY格式): " + base_name);
                println("| -> 时均场: " + path_mean);
                println("| -> 瞬时场: " + path_inst);

            }

            time_average_count = 0ull;

            delete mesh;
        }

    }
}








