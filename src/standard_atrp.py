import numpy as np
import math
import random
import pandas as pd
import time as time_module
from pathlib import Path
from numba import njit, objmode
from scipy.integrate import solve_ivp

# ==========================================
# 1. 全局参数
# ==========================================
k_act = 0.5
k_deact = 5e6
kp = 1600.0
kt = 2e8
TERMINATION_EVENT_FACTOR = 0.5
RANDOM_SEED = 20260709

target_dp = 100
M0 = 5.0
I0 = M0 / target_dp

# 初始加入 5% CuII 保证物理稳健性
alpha = 0.05
CuII0 = I0 * alpha
CuI0 = I0 * (1.0 - alpha)

M_mono = 100.0
M_init = 150.0

volume = 5e-16
NA = 6.022e23
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "standard_atrp"

N_M0 = int(round(M0 * NA * volume))
N_RX0 = int(round(I0 * NA * volume))
N_CuI0 = int(round(CuI0 * NA * volume))
N_CuII0 = int(round(CuII0 * NA * volume))
N_Cu_Total = N_CuI0 + N_CuII0

print(f"System: {N_RX0} chains | {N_M0} monomers")
print(f"Initial CuII: {N_CuII0} (Ensures smooth start)")


# ==========================================
# 2. 辅助函数
# ==========================================
@njit(fastmath=True)
def _geometric_extra(p_stop):
    """
    计算额外的步数 (Geometric Distribution)
    """
    if p_stop >= 1.0 - 1e-10: return 0
    if p_stop <= 1e-10: return 10000

    p_continue = 1.0 - p_stop
    u = random.random()
    return int(math.floor(math.log(u) / math.log(p_continue)))


@njit(fastmath=True)
def _numba_interp(x, x_grid, y_grid):
    return np.interp(x, x_grid, y_grid)


# 【修改点 1】 将打印逻辑完全移到这个纯 Python 函数中，避免 Numba 报错
def _print_status(step, time_val, conv, deads, dormant, speed_str):
    print(
        f"\rStep:{step:8d} | Time:{time_val:6.4f}s | Conv:{conv * 100:5.2f}% | Dead:{deads:4d} | Sleep:{dormant} | {speed_str}",
        end="")


# ==========================================
# 3. ODE Map
# ==========================================
def precompute_termination_map(target_time=50000):
    print(">>> 1. Pre-computing ODE Map...")

    def atrp_ode_with_dead(t, y):
        M, RX, R, CuI, CuII, DeadPairs = y

        r_act = k_act * RX * CuI
        r_deact = k_deact * R * CuII
        r_prop = kp * R * M

        # 标准定义: r_term (事件发生率) = kt * R^2
        r_term_events = TERMINATION_EVENT_FACTOR * kt * (R ** 2)
        r_radical_loss = 2 * r_term_events

        dM = -r_prop
        dRX = -r_act + r_deact
        dR = r_act - r_deact - r_radical_loss
        dCuI = -r_act + r_deact
        dCuII = r_act - r_deact
        dDeadPairs = r_term_events

        return [dM, dRX, dR, dCuI, dCuII, dDeadPairs]

    y0 = [M0, I0, 0.0, CuI0, CuII0, 0.0]
    t_eval_points = np.logspace(-6, np.log10(target_time), 5000)
    t_span_tuple = (0, target_time * 5.0)

    sol = solve_ivp(atrp_ode_with_dead, t_span_tuple, y0, method='Radau', t_eval=t_eval_points, rtol=1e-8, atol=1e-12)

    scale = volume * NA
    R_vals = sol.y[2] * scale
    CuII_vals = sol.y[4] * scale
    DeadPairs_vals = sol.y[5] * scale

    _, unique_indices = np.unique(DeadPairs_vals, return_index=True)
    unique_indices = np.sort(unique_indices)

    dead_grid = np.ascontiguousarray(DeadPairs_vals[unique_indices])
    r_grid = np.ascontiguousarray(R_vals[unique_indices])
    cuii_grid = np.ascontiguousarray(CuII_vals[unique_indices])

    print(f"    Map generated. Theoretical Max Dead Pairs: {dead_grid[-1]:.1f}")
    return dead_grid, r_grid, cuii_grid


# ==========================================
# 4. 核心 Kernel：去掉了强制保底，改为全量统计
# ==========================================
@njit(fastmath=True)
def kernel_forced_propagation_corrected(
        target_conv,
        dead_grid, r_grid, cuii_grid,
        N_M_init, N_RX_init,
        vol, k_act, k_deact, kp, kt,
        M_mono, M_init, records,
        snapshots,
        N_Cu_Total,
        random_seed
):
    # --- 初始化 ---
    inv_vol_NA = 1.0 / (vol * 6.022e23)
    c_prop = kp * inv_vol_NA
    c_deact = k_deact * inv_vol_NA
    c_term = TERMINATION_EVENT_FACTOR * kt * inv_vol_NA
    c_act = k_act * inv_vol_NA  # 新增：用于休眠时的dt计算
    random.seed(random_seed)
    np.random.seed(random_seed)

    N_M = N_M_init
    MW = np.full(N_RX_init, M_init, dtype=np.float64)
    living_stack = np.arange(N_RX_init, dtype=np.int64)
    n_living = N_RX_init

    time = 0.0
    rec_idx = 0
    next_rec_conv = 0.0
    snap_idx = 0
    next_snap_conv = 0.1

    total_dead_pairs = 0.0
    step_count = 0

    # 【修改点 2】 初始化休眠计数器
    dormant_count = 0

    while True:
        step_count += 1
        current_conv = 1.0 - N_M / N_M_init

        # Snapshot Logic
        while current_conv >= next_snap_conv and snap_idx < 10:
            for i in range(N_RX_init):
                snapshots[snap_idx, i] = MW[i]
            snap_idx += 1
            next_snap_conv += 0.1

        # 1. 查表获取 Active 数量
        theo_rads = _numba_interp(total_dead_pairs, dead_grid, r_grid)
        theo_cuii = _numba_interp(total_dead_pairs, dead_grid, cuii_grid)

        n_active = int(theo_rads)
        if random.random() < (theo_rads - n_active):
            n_active += 1

        # 保留物理上限
        if n_active > n_living: n_active = n_living
        if n_living < 2 and N_M <= 0: break

        # 分支：如果有自由基，正常增长；如果没有，计算等待时间
        if n_active > 0:
            # --- 有活性自由基：正常 Hybrid 逻辑 ---

            # 2. 计算概率参数
            rate_prop_micro = c_prop * N_M
            rate_deact_micro = c_deact * theo_cuii
            total_micro_rate = rate_prop_micro + rate_deact_micro + 1e-20
            p_stop = rate_deact_micro / total_micro_rate

            # 3. 执行增长
            total_delta_M = 0
            for _ in range(n_active):
                rand_idx = random.randint(0, n_living - 1)
                cid = living_stack[rand_idx]

                base_step = 1
                extra_step = _geometric_extra(p_stop)
                steps = base_step + extra_step

                if steps > N_M: steps = int(N_M)
                MW[cid] += steps * M_mono
                total_delta_M += steps
                N_M -= steps

                if N_M <= 0: break

            # 4. 反推时间
            rate_prop_global = c_prop * n_active * N_M
            if total_delta_M > 0:
                dt = float(total_delta_M) / (rate_prop_global + 1e-20)
            else:
                dt = 1.0 / (n_active * rate_deact_micro + 1e-20)

            time += dt

            # 5. 计算终止
            if N_M > 0:  # 只有单体没耗尽才继续终止，防止最后一步异常
                # 强制使用 n^2，哪怕 n=1 也会计算出非零速率（这是平均场假设的特征）
                rate_term_events = c_term * (n_active ** 2)
                expected_terms = rate_term_events * dt
                n_terms_real = 0
                if expected_terms > 0:
                    n_terms_real = np.random.poisson(expected_terms)

                if n_terms_real > 0:
                    for _ in range(n_terms_real):
                        if n_living < 2: break
                        idx1 = random.randint(0, n_living - 1)
                        idx2 = random.randint(0, n_living - 1)
                        while idx1 == idx2:
                            idx2 = random.randint(0, n_living - 1)

                        c1 = living_stack[idx1]
                        c2 = living_stack[idx2]
                        MW[c1] += MW[c2];
                        MW[c2] = 0.0

                        last = n_living - 1
                        living_stack[idx2] = living_stack[last];
                        n_living -= 1
                        if idx1 == last: idx1 = idx2
                        last = n_living - 1
                        living_stack[idx1] = living_stack[last];
                        n_living -= 1

                        total_dead_pairs += 1.0
        else:
            # --- 【修改点 3】 休眠等待逻辑 + 计数 ---
            dormant_count += 1

            # 此时系统处于微观休眠态，我们需要计算“下一次活化需要多久”
            current_cui = N_Cu_Total - theo_cuii
            if current_cui < 0: current_cui = 0

            # n_living 近似为 N_RX (dormant)
            rate_act_val = c_act * float(n_living) * current_cui

            if rate_act_val > 1e-20:
                # 随机等待时间 (指数分布)
                dt = -math.log(random.random()) / rate_act_val
            else:
                dt = 0.01  # 极小概率事件：完全死寂

            time += dt
            # 不消耗单体，不发生终止，直接进入下一次循环

        # --- 记录 ---
        # 只要转化率达标，或者每隔一定步数(防止卡死)，就检查记录
        if step_count % 500 == 0:
            if current_conv >= next_rec_conv and rec_idx < 101:
                # 统计全量链 (Statistic All Chains)
                sum_mw, sum_mw2, cnt = 0.0, 0.0, 0.0

                # 遍历所有链，消除采样抖动
                for k in range(N_RX_init):
                    m = MW[k]
                    # 只有聚合度>0的才统计
                    if m > 1.0:
                        sum_mw += m;
                        sum_mw2 += m * m;
                        cnt += 1.0

                xn = sum_mw / cnt if cnt > 0 else 0
                xw = sum_mw2 / sum_mw if sum_mw > 0 else 0

                records[rec_idx, 0] = time
                records[rec_idx, 1] = current_conv
                records[rec_idx, 2] = xn
                records[rec_idx, 3] = xw / xn if xn > 0 else 1.0

                records[rec_idx, 4] = float(n_living) / float(N_RX_init)
                records[rec_idx, 5] = theo_rads
                records[rec_idx, 6] = theo_cuii

                # 【修改点 4】 使用 objmode 调用外部打印函数，传入 dormant_count
                with objmode:
                    _print_status(step_count, time, current_conv, int(total_dead_pairs), dormant_count,
                                  "No-Min-Limit Mode")

                rec_idx += 1
                next_rec_conv += 0.01

        if current_conv >= target_conv: break
        if N_M <= 0: break

    # 【修改点 5】 模拟结束后打印一次总休眠数
    with objmode:
        print("\n\n>>> Simulation Finished.")
        print("    Total Steps:", step_count)
        print("    Total Dormant Skips (Fast-Forward):", dormant_count)

    return rec_idx, step_count, snap_idx


# ==========================================
# 5. 主程序
# ==========================================
def run_simulation():
    print(">>> Starting Hybrid Simulation (Statistic All Chains, No Min-Limit)...")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    dead_grid, r_grid, cuii_grid = precompute_termination_map()

    records = np.zeros((101, 7), dtype=np.float64)
    snapshots = np.zeros((10, N_RX0), dtype=np.float64)

    start_t = time_module.time()

    n_rec, steps, n_snaps = kernel_forced_propagation_corrected(
        0.95,
        dead_grid, r_grid, cuii_grid,
        N_M0, N_RX0,
        float(volume), float(k_act), float(k_deact), float(kp), float(kt),
        float(M_mono), float(M_init), records, snapshots,
        float(N_Cu_Total), RANDOM_SEED
    )
    end_t = time_module.time()

    print(f"Total Computation Time: {end_t - start_t:.2f} s")

    columns = ["Time", "Conv", "Mn", "PDI", "Livingness", "Radicals", "CuII"]
    df = pd.DataFrame(records[:n_rec], columns=columns)
    summary_path = OUTPUT_DIR / "standard_atrp_summary.csv"
    df.to_csv(summary_path, index=False)
    print(f"Saved '{summary_path}'")

    for i in range(n_snaps):
        conv_val = (i + 1) * 0.1
        mw_data = snapshots[i, :]
        valid_mw = mw_data[mw_data > 1.0]
        snapshot_path = OUTPUT_DIR / f"standard_atrp_mmd_{conv_val:.1f}.csv"
        pd.DataFrame(valid_mw, columns=["MW"]).to_csv(snapshot_path, index=False)


if __name__ == "__main__":
    run_simulation()
