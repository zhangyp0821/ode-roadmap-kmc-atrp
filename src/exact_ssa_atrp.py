import numpy as np
import math
import random
import pandas as pd
from numba import njit, objmode
import time as time_module
from pathlib import Path

# -----------------------
# 1. 参数
# -----------------------
k_act = 0.5;
k_deact = 5e6;
kp = 1600.0;
kt = 2e8
TERMINATION_EVENT_FACTOR = 0.5
RANDOM_SEED = 20260709
M_mono = 100.0;
M_init = 150.0
M0 = 5.0;
target_dp = 100
I0 = M0 / target_dp
alpha = 0.05
CuII0 = I0 * alpha;
CuI0 = I0 * (1.0 - alpha)
volume = 5e-16;
NA = 6.022e23
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "exact_ssa_atrp"

N_M0 = int(round(M0 * NA * volume))
N_RX0 = int(round(I0 * NA * volume))
N_CuI0 = int(round(CuI0 * NA * volume))
N_CuII0 = int(round(CuII0 * NA * volume))

print(f"Traditional System: {N_RX0} chains | {N_M0} monomers")


def print_progress_impl(conv, n_rad, n_cui, steps):
    print(f"\rStep:{steps:8d} | Conv:{conv * 100:5.2f}% | R*:{n_rad:3d}", end="")


# -----------------------
# 2. Kernel
# -----------------------
@njit(fastmath=True)
def _mc_kernel_atrp(
        target_conv,
        N_M_init, init_RX, init_CuI, init_CuII,
        vol, k_act, k_deact, kp, kt,
        M_mono, M_init,
        records_buffer,  # (101, 7)
        snapshots_buffer,
        random_seed
):
    inv_vol_NA = 1.0 / (vol * 6.022e23)
    c_act = k_act * inv_vol_NA
    c_deact = k_deact * inv_vol_NA
    c_prop = kp * inv_vol_NA
    c_term = TERMINATION_EVENT_FACTOR * kt * inv_vol_NA
    random.seed(random_seed)
    np.random.seed(random_seed)

    N_M = N_M_init;
    N_CuI = init_CuI;
    N_CuII = init_CuII
    MW = np.full(init_RX, M_init, dtype=np.float64)

    dormant_stack = np.arange(init_RX, dtype=np.int64)
    n_dormant = init_RX
    radical_stack = np.zeros(init_RX, dtype=np.int64)
    n_radicals = 0

    time = 0.0
    step_count = 0
    record_idx = 0;
    next_record_conv = 0.0;
    last_print_conv = 0.0
    snap_idx = 0;
    next_snap_conv = 0.1

    while True:
        step_count += 1
        current_conv = 1.0 - float(N_M) / float(N_M_init)

        if current_conv >= target_conv or N_M <= 0: break

        # Snapshot
        while current_conv >= next_snap_conv and snap_idx < 10:
            for i in range(init_RX):
                snapshots_buffer[snap_idx, i] = MW[i]
            snap_idx += 1
            next_snap_conv += 0.1

        # Rates
        rate_act = c_act * float(n_dormant) * float(N_CuI)
        rate_deact = c_deact * float(n_radicals) * float(N_CuII)
        rate_prop = c_prop * float(n_radicals) * float(N_M)
        rate_term = c_term * float(n_radicals) * float(n_radicals - 1) if n_radicals >= 2 else 0.0

        total_rate = rate_act + rate_deact + rate_prop + rate_term
        if total_rate < 1e-20: break

        # Time
        dt = -math.log(random.random()) / total_rate
        time += dt

        # Event
        r = random.random() * total_rate
        cumulative = rate_act

        if r < cumulative:  # Activation
            idx = random.randint(0, n_dormant - 1)
            cid = dormant_stack[idx]
            dormant_stack[idx] = dormant_stack[n_dormant - 1]
            n_dormant -= 1
            radical_stack[n_radicals] = cid
            n_radicals += 1
            N_CuI -= 1;
            N_CuII += 1
        elif r < cumulative + rate_deact:  # Deactivation
            idx = random.randint(0, n_radicals - 1)
            cid = radical_stack[idx]
            radical_stack[idx] = radical_stack[n_radicals - 1]
            n_radicals -= 1
            dormant_stack[n_dormant] = cid
            n_dormant += 1
            N_CuI += 1;
            N_CuII -= 1
        elif r < cumulative + rate_deact + rate_prop:  # Propagation
            idx = random.randint(0, n_radicals - 1)
            cid = radical_stack[idx]
            MW[cid] += M_mono
            N_M -= 1
        else:  # Termination
            idx1 = random.randint(0, n_radicals - 1);
            idx2 = random.randint(0, n_radicals - 1)
            while idx1 == idx2: idx2 = random.randint(0, n_radicals - 1)
            c1 = radical_stack[idx1];
            c2 = radical_stack[idx2]
            MW[c1] += MW[c2];
            MW[c2] = 0.0

            radical_stack[idx1] = radical_stack[n_radicals - 1];
            n_radicals -= 1
            if idx2 == n_radicals: idx2 = idx1
            radical_stack[idx2] = radical_stack[n_radicals - 1];
            n_radicals -= 1

        if current_conv - last_print_conv >= 0.005:
            last_print_conv = current_conv
            with objmode: print_progress_impl(current_conv, n_radicals, N_CuI, step_count)

        # Record
        while current_conv >= next_record_conv and record_idx < 101:
            sum_mw, sum_mw2, cnt = 0.0, 0.0, 0.0
            for k in range(init_RX):
                m_val = MW[k]
                if m_val > 1.0:
                    sum_mw += m_val;
                    sum_mw2 += m_val * m_val;
                    cnt += 1.0

            xn = sum_mw / cnt if cnt > 0 else 0
            xw = sum_mw2 / sum_mw if sum_mw > 0 else 0

            records_buffer[record_idx, 0] = time
            records_buffer[record_idx, 1] = current_conv
            records_buffer[record_idx, 2] = xn
            records_buffer[record_idx, 3] = xw / xn if xn > 0 else 1.0

            # New Metrics
            records_buffer[record_idx, 4] = float(n_dormant + n_radicals) / float(init_RX)
            records_buffer[record_idx, 5] = float(n_radicals)
            records_buffer[record_idx, 6] = float(N_CuII)

            record_idx += 1
            next_record_conv += 0.01

    return record_idx, snap_idx, step_count


# -----------------------
# 3. 主程序
# -----------------------
def run_traditional():
    print(f"Starting Traditional Simulation (Full Metrics)...")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    records_buffer = np.zeros((101, 7), dtype=np.float64)
    snapshots_buffer = np.zeros((10, N_RX0), dtype=np.float64)

    start_time = time_module.time()
    n_rec, n_snap, steps = _mc_kernel_atrp(
        0.95, N_M0, N_RX0, N_CuI0, N_CuII0,
        float(volume), float(k_act), float(k_deact), float(kp), float(kt),
        float(M_mono), float(M_init),
        records_buffer, snapshots_buffer, RANDOM_SEED
    )
    end_time = time_module.time()

    print(f"\nDone! Time: {end_time - start_time:.2f} s")

    columns = ["Time", "Conv", "Mn", "PDI", "Livingness", "Radicals", "CuII"]
    summary_path = OUTPUT_DIR / "exact_ssa_atrp_summary.csv"
    pd.DataFrame(records_buffer[:n_rec], columns=columns).to_csv(summary_path, index=False)
    print(f"Saved '{summary_path}'")

    for i in range(n_snap):
        conv_val = (i + 1) * 0.1
        valid_mw = snapshots_buffer[i][snapshots_buffer[i] > 1.0]
        snapshot_path = OUTPUT_DIR / f"exact_ssa_atrp_mmd_{conv_val:.1f}.csv"
        pd.DataFrame(valid_mw, columns=["MW"]).to_csv(snapshot_path, index=False)


if __name__ == "__main__":
    run_traditional()
