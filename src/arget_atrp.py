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
k_act = 4500.0
k_deact = 1.1e8
kp = 1600.0
kt = 2e8
k_red = 0.5
TERMINATION_EVENT_FACTOR = 0.5
RANDOM_SEED = 20260709

M0 = 5.0
target_dp = 100
I0 = M0 / target_dp

cu_ratio_to_i = 0.01
CuII0 = I0 * cu_ratio_to_i
CuI0 = 0.0
RA0 = I0 * 0.5
M_mono = 100.0
M_init = 150.0

# 体积优化 (5e-15)
volume = 5e-15
NA = 6.022e23
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "arget_atrp"

N_M0 = int(round(M0 * NA * volume))
N_RX0 = int(round(I0 * NA * volume))
N_CuI0 = int(round(CuI0 * NA * volume))
N_CuII0 = int(round(CuII0 * NA * volume))
N_RA0 = int(round(RA0 * NA * volume))
N_Cu_Total = N_CuI0 + N_CuII0

print("=== ARGET ATRP Hybrid (Smooth Transition) ===")
print("Volume: {:.1e} L".format(volume))


# ==========================================
# 2. ODE Reference
# ==========================================
def solve_ode_reference(target_time=10000):
    print("\n[1/3] Running ODE Reference...")

    def arget_kinetics(t, y):
        M, RX, R, CuI, CuII, RA, DeadPairs = y
        real_RA = RA if RA > 0 else 0
        r_act = k_act * RX * CuI
        r_deact = k_deact * R * CuII
        r_prop = kp * R * M
        r_term = TERMINATION_EVENT_FACTOR * kt * (R ** 2)
        r_red = k_red * CuII * real_RA
        return [-r_prop, -r_act + r_deact, r_act - r_deact - 2 * r_term,
                -r_act + r_deact + r_red, r_act - r_deact - r_red, -r_red, r_term]

    y0 = [M0, I0, 0.0, CuI0, CuII0, RA0, 0.0]
    t_span = (0, target_time)
    t_eval = np.logspace(-4, np.log10(target_time), 5000)
    sol = solve_ivp(arget_kinetics, t_span, y0, method='Radau', t_eval=t_eval)
    return sol


# ==========================================
# 3. Hybrid Kernel (With Smoothing)
# ==========================================
@njit(fastmath=True)
def _geometric_extra(p_stop):
    if p_stop >= 1.0 - 1e-10: return 0
    if p_stop <= 1e-10: return 10000
    p_continue = 1.0 - p_stop
    u = random.random()
    return int(math.floor(math.log(u) / math.log(p_continue)))


@njit(fastmath=True)
def _numba_interp(x, x_grid, y_grid):
    return np.interp(x, x_grid, y_grid)


def generate_hybrid_map(sol_ode):
    print("\n[2/3] Generating Lookup Map...")
    scale = volume * NA
    R_vals = sol_ode.y[2] * scale
    CuII_vals = sol_ode.y[4] * scale
    RA_vals = sol_ode.y[5] * scale
    DeadPairs_vals = sol_ode.y[6] * scale
    Time_vals = sol_ode.t

    _, unique_idx = np.unique(DeadPairs_vals, return_index=True)
    unique_idx = np.sort(unique_idx)

    return (np.ascontiguousarray(Time_vals), np.ascontiguousarray(R_vals),
            np.ascontiguousarray(CuII_vals), np.ascontiguousarray(RA_vals),
            np.ascontiguousarray(DeadPairs_vals[unique_idx]), np.ascontiguousarray(R_vals[unique_idx]),
            np.ascontiguousarray(CuII_vals[unique_idx]), np.ascontiguousarray(RA_vals[unique_idx]))


@njit(fastmath=True)
def kernel_hybrid_smooth(
        time_grid, r_grid_time, cuii_grid_time, ra_grid_time,
        dead_grid, r_grid_dead, cuii_grid_dead, ra_grid_dead,
        N_M_init, N_RX_init,
        vol, k_act, k_deact, kp, kt, k_red,
        M_mono, M_init, records, N_Cu_Total,
        t_peak, stop_time_limit, target_conv, random_seed
):
    scale_to_molar = 1.0 / (vol * 6.022e23)
    c_prop = kp * scale_to_molar
    c_deact = k_deact * scale_to_molar
    c_term = TERMINATION_EVENT_FACTOR * kt * scale_to_molar
    c_act = k_act * scale_to_molar
    c_red = k_red * scale_to_molar
    random.seed(random_seed)
    np.random.seed(random_seed)

    N_M = N_M_init
    MW = np.full(N_RX_init, M_init, dtype=np.float64)
    living_stack = np.arange(N_RX_init, dtype=np.int64)
    n_living = N_RX_init
    total_mw = float(N_RX_init) * M_init
    total_mw2 = float(N_RX_init) * M_init * M_init

    time = 0.0
    rec_idx = 0
    total_dead_pairs = 0.0
    step_count = 0

    # === 平滑过渡参数 ===
    # 我们设定过渡窗口为峰值时间的 +/- 10%
    # 在 window_start 之前：完全用 Time-Map (w=0)
    # 在 window_end 之后：完全用 Event-Map (w=1)
    # 在中间：线性插值
    window_start = t_peak * 0.9
    window_end = t_peak * 1.1
    window_width = window_end - window_start

    # 按时间间隔记录 7000 个点
    target_points = 7000
    time_interval = stop_time_limit / target_points
    next_rec_time = 0.0

    while True:
        step_count += 1

        # --- Smooth Transition Logic ---

        # 1. 获取 Time-Map 的值
        val_time_rad = _numba_interp(time, time_grid, r_grid_time)
        val_time_cuii = _numba_interp(time, time_grid, cuii_grid_time)
        val_time_ra = _numba_interp(time, time_grid, ra_grid_time)

        # 2. 获取 Event-Map 的值 (基于当前死链数)
        # 注意：如果死链太少，Event-Map可能不稳定，这里做个保护
        if total_dead_pairs < 1.0:
            val_event_rad = val_time_rad
            val_event_cuii = val_time_cuii
            val_event_ra = val_time_ra
        else:
            val_event_rad = _numba_interp(total_dead_pairs, dead_grid, r_grid_dead)
            val_event_cuii = _numba_interp(total_dead_pairs, dead_grid, cuii_grid_dead)
            val_event_ra = _numba_interp(total_dead_pairs, dead_grid, ra_grid_dead)

        # 3. 计算权重 w (0 -> 1)
        if time < window_start:
            w = 0.0
        elif time > window_end:
            w = 1.0
        else:
            w = (time - window_start) / window_width

        # 4. 混合
        theo_rads = (1.0 - w) * val_time_rad + w * val_event_rad
        theo_cuii = (1.0 - w) * val_time_cuii + w * val_event_cuii
        theo_ra = (1.0 - w) * val_time_ra + w * val_event_ra

        current_conv = 1.0 - N_M / N_M_init

        # Stop at the target conversion or at the ODE-map time boundary.
        if current_conv >= target_conv or time >= stop_time_limit:
            break

        if step_count > 50000000: break

        n_active = int(theo_rads)
        if random.random() < (theo_rads - n_active): n_active += 1
        if n_active > n_living: n_active = n_living

        if n_active > 0:
            rate_prop = c_prop * N_M
            rate_deact = c_deact * theo_cuii
            p_stop = rate_deact / (rate_prop + rate_deact + 1e-20)

            total_delta_M = 0
            for _ in range(n_active):
                if n_living == 0: break
                rand_idx = random.randint(0, n_living - 1)
                cid = living_stack[rand_idx]
                steps = 1 + _geometric_extra(p_stop)
                if steps > N_M: steps = int(N_M)
                old_mw = MW[cid]
                delta_mw = steps * M_mono
                MW[cid] = old_mw + delta_mw
                total_mw += delta_mw
                total_mw2 += MW[cid] * MW[cid] - old_mw * old_mw
                total_delta_M += steps
                N_M -= steps
                if N_M <= 0: break

            rate_prop_global = c_prop * n_active * N_M
            dt = float(total_delta_M) / (rate_prop_global + 1e-20) if total_delta_M > 0 else 1.0 / (
                        n_active * c_deact + 1e-20)
            time += dt

            if N_M > 0:
                expected = (c_term * n_active ** 2) * dt
                n_terms = np.random.poisson(expected)
                for _ in range(n_terms):
                    if n_living < 2: break
                    idx1 = random.randint(0, n_living - 1)
                    idx2 = random.randint(0, n_living - 1)
                    while idx1 == idx2: idx2 = random.randint(0, n_living - 1)
                    c1, c2 = living_stack[idx1], living_stack[idx2]
                    mw1 = MW[c1]
                    mw2 = MW[c2]
                    MW[c1] = mw1 + mw2
                    total_mw2 += MW[c1] * MW[c1] - mw1 * mw1 - mw2 * mw2
                    MW[c2] = 0.0
                    living_stack[idx2] = living_stack[n_living - 1];
                    n_living -= 1
                    if idx1 == n_living: idx1 = idx2
                    living_stack[idx1] = living_stack[n_living - 1];
                    n_living -= 1
                    total_dead_pairs += 1.0
        else:
            current_cui = max(0.0, N_Cu_Total - theo_cuii)
            rate_act = c_act * n_living * current_cui
            rate_red = c_red * theo_cuii * theo_ra
            dt = -math.log(random.random()) / (rate_act + rate_red + 1e-20) if (rate_act + rate_red) > 1e-20 else 0.01
            time += dt

        # 记录
        if time >= next_rec_time and rec_idx < len(records):
            current_conv = 1.0 - N_M / N_M_init
            records[rec_idx, 0] = time
            records[rec_idx, 1] = current_conv
            records[rec_idx, 4] = theo_ra * scale_to_molar
            records[rec_idx, 5] = theo_cuii * scale_to_molar
            records[rec_idx, 6] = max(0.0, N_Cu_Total - theo_cuii) * scale_to_molar
            records[rec_idx, 7] = theo_rads * scale_to_molar
            molecule_count = float(N_RX_init) - total_dead_pairs
            mn = total_mw / molecule_count if molecule_count > 0 else 0.0
            mw = total_mw2 / total_mw if total_mw > 0 else 0.0
            records[rec_idx, 2] = mn
            records[rec_idx, 3] = mw / mn if mn > 0 else 1.0

            rec_idx += 1
            next_rec_time += time_interval

        if step_count % 100000 == 0:
            with objmode:
                # 打印当前的混合权重 w，方便调试
                curr_w = 0.0
                if time > window_end:
                    curr_w = 1.0
                elif time > window_start:
                    curr_w = (time - window_start) / window_width

                print("\rProgress: {:.1f}% | W: {:.2f} | T: {:.4f}s".format(
                    (time / stop_time_limit) * 100, curr_w, time), end="")

    return rec_idx


# ==========================================
# 4. Main
# ==========================================
def run_comparison():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    sol_ode = solve_ode_reference()

    r_vals = sol_ode.y[2]
    peak_idx = np.argmax(r_vals)
    t_peak = sol_ode.t[peak_idx]

    target_conv = 0.80
    t_stop = sol_ode.t[-1]

    print("ODE Radical Peak: {:.4f} s".format(t_peak))
    print("Smoothing Window: {:.4f} s - {:.4f} s".format(t_peak * 0.9, t_peak * 1.1))

    maps = generate_hybrid_map(sol_ode)

    print("\n[3/3] Running Hybrid (Smooth)...")
    records = np.zeros((8000, 8), dtype=np.float64)

    start_t = time_module.time()
    n_rec = kernel_hybrid_smooth(
        *maps, N_M0, N_RX0, volume, k_act, k_deact, kp, kt, k_red,
        M_mono, M_init, records, N_Cu_Total,
        t_peak, t_stop, target_conv, RANDOM_SEED
    )
    end_t = time_module.time()

    print("\nDone in {:.2f} s.".format(end_t - start_t))

    df = pd.DataFrame(records[:n_rec], columns=["Time", "Conv", "Mn", "PDI", "RA", "CuII", "CuI", "Radical"])
    output_path = OUTPUT_DIR / "arget_atrp_summary.csv"
    df.to_csv(output_path, index=False)
    print(f"Saved '{output_path}'.")


if __name__ == "__main__":
    run_comparison()
