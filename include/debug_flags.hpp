#pragma once
// ==================== 统一调试开关（改动 G4）====================
// 所有日志都必须有门控，且**只在这一个地方**定义/说明。
// 定义在 src/main.cpp 的 `namespace training::dbg`。
namespace training::dbg
{
    // ---- 基础 ----
    extern bool init; // [init] 启动配置、环境变量生效情况
    extern bool io;   // [IO]/[read]/[Write] 帧率、姿态、读帧失败原因、下发指令
    extern bool det;  // [det] 每帧检测耗时、模型/模板加载
    extern bool rune; // [rune] 圆心 r/w、模板分数
    extern bool gui;  // [gui] 按键切换提示

    // ---- 跟踪 / 瞄准 ----
    extern bool aim;   // [aim] 云台角、目标偏差、弹道补偿、最终指令（每 15 帧）
    extern bool trace; // [trace] 抖动诊断：elev / d_elev / dz_pred / vz / dp
    extern bool sel;   // [sel] 选板：换板事件、放弃斜板
    extern bool calib; // [calib] 静态标定与真值比对
    extern bool drop;  // [drop] 弹道补偿拆解（sol.pitch / phi_target / p.z / v）

    // ---- 数据 ----
    extern bool truth;    // 真值（仿真器），严禁在实车上开启 [truth]/[tf]
    extern bool tf;       // [tf] 世界系位置离散度
    extern bool pred_log; // 输出预测值 & 真实值日志（真实值依赖 truth）

    // ---- 实验开关 ----
    extern bool cv_filter;        // 演示：同时跑匀速卡尔曼（CV）对比
    extern bool demo_write;       // 演示：无视算法输出，向云台发正弦指令
    extern bool ca_control_chain; // 实验：使用 CA 独立控制链
} // namespace training::dbg
