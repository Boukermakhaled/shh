
import heapq, random, statistics, csv, os

# ─── Simulation parameters ──────────────────────────────────
RANDOM_SEED      = 42
SIM_TIME         = 480       # 8-hour workday (minutes)
INTER_ARRIVAL    = 8         # avg minutes between customer arrivals
RECEPTION_TIME   = 3         # avg reception desk service time
SALES_MIN        = 20        # min sales consultation duration
SALES_MAX        = 60        # max sales consultation duration
TEST_DRIVE_TIME  = 30        # avg test-drive duration
TEST_DRIVE_PROB  = 0.60      # probability a customer wants a test drive
NUM_SALESPERSONS = 3         # default number of salespersons
NUM_TEST_CARS    = 2         # default number of test-drive cars

# ─── Lightweight DES engine ──────────────────────────────────
class SimEnv:
    """Minimal discrete-event simulation environment (heapq-based)."""
    def __init__(self):
        self._q = []; self.now = 0.0; self._uid = 0

    def schedule(self, delay, fn):
        self._uid += 1
        heapq.heappush(self._q, (self.now + delay, self._uid, fn))

    def run(self, until):
        while self._q:
            t, _, fn = heapq.heappop(self._q)
            if t > until: break
            self.now = t; fn()

class Resource:
    """Shared resource with FIFO queue (mirrors simpy.Resource)."""
    def __init__(self, env, capacity):
        self.env = env; self.capacity = capacity
        self.in_use = 0; self._q = []

    def request(self, arrived_at, callback):
        if self.in_use < self.capacity:
            self.in_use += 1
            self.env.schedule(0, lambda a=arrived_at, c=callback: c(a))
        else:
            self._q.append((arrived_at, callback))

    def release(self):
        if self._q:
            at, cb = self._q.pop(0)
            self.env.schedule(0, lambda a=at, c=cb: c(a))
        else:
            self.in_use -= 1

# ─── Statistics collector ────────────────────────────────────
class Stats:
    def __init__(self):
        self.wait_reception  = []
        self.wait_sales      = []
        self.wait_test_drive = []
        self.total_time      = []
        self.served          = 0
        self.tested          = 0

# ─── Customer lifecycle ──────────────────────────────────────
def spawn_customer(env, arrival_time, rec, sp, tc, s, rng):
    """Models the complete journey of one customer."""

    def step_arrive():
        rec.request(arrival_time, step_reception)

    def step_reception(queued_at):
        s.wait_reception.append(env.now - queued_at)
        env.schedule(rng.expovariate(1 / RECEPTION_TIME),
                     lambda: after_reception())

    def after_reception():
        rec.release()
        sp.request(env.now, step_sales)

    def step_sales(queued_at):
        s.wait_sales.append(env.now - queued_at)
        duration = rng.uniform(SALES_MIN, SALES_MAX)
        env.schedule(duration, lambda: after_sales())

    def after_sales():
        sp.release()
        if rng.random() < TEST_DRIVE_PROB:
            tc.request(env.now, step_test_drive)
        else:
            depart()

    def step_test_drive(queued_at):
        s.wait_test_drive.append(env.now - queued_at)
        env.schedule(rng.expovariate(1 / TEST_DRIVE_TIME),
                     lambda: after_test_drive())

    def after_test_drive():
        tc.release(); s.tested += 1; depart()

    def depart():
        s.total_time.append(env.now - arrival_time)
        s.served += 1

    env.schedule(0, step_arrive)

# ─── Run one scenario ────────────────────────────────────────
def run_scenario(label, n_salespersons, n_test_cars,
                 seed=RANDOM_SEED, inter_arrival=INTER_ARRIVAL):
    rng = random.Random(seed)
    env = SimEnv(); s = Stats()
    rec = Resource(env, 1)
    sp  = Resource(env, n_salespersons)
    tc  = Resource(env, n_test_cars)

    # Schedule all arrivals up-front
    t = 0.0
    while t < SIM_TIME:
        t += rng.expovariate(1 / inter_arrival)
        if t < SIM_TIME:
            at = t
            env.schedule(at, lambda a=at: spawn_customer(
                env, a, rec, sp, tc, s, rng))

    env.run(until=SIM_TIME)

    sm = lambda l: round(statistics.mean(l), 2) if l else 0
    sx = lambda l: round(max(l), 2) if l else 0

    result = {
        "scenario":            label,
        "salespersons":        n_salespersons,
        "test_cars":           n_test_cars,
        "customers_served":    s.served,
        "customers_tested":    s.tested,
        "avg_wait_reception":  sm(s.wait_reception),
        "avg_wait_sales":      sm(s.wait_sales),
        "avg_wait_test_drive": sm(s.wait_test_drive),
        "avg_total_time":      sm(s.total_time),
        "max_wait_sales":      sx(s.wait_sales),
        "max_total_time":      sx(s.total_time),
    }
    return result

# ─── Scenario experiments ────────────────────────────────────
def run_all_scenarios():
    scenarios = [
        ("Baseline (3 SP, 2 TC)",     3, 2, 42, INTER_ARRIVAL),
        ("Understaffed (2 SP, 1 TC)", 2, 1, 42, INTER_ARRIVAL),
        ("Expanded (4 SP, 3 TC)",     4, 3, 42, INTER_ARRIVAL),
        ("Peak day (3 SP, 2 TC)",     3, 2, 99, INTER_ARRIVAL),
        ("Large staff (5 SP, 4 TC)",  5, 4, 42, INTER_ARRIVAL),
    ]
    results = []
    hdr = f"{'Scenario':<30}{'Served':>7}{'AvgWait(SP)':>13}{'AvgWait(TD)':>13}{'AvgTotal':>11}"
    print("\n" + hdr + "\n" + "─" * len(hdr))
    for label, sp, tc, seed, ia in scenarios:
        r = run_scenario(label, sp, tc, seed, ia)
        results.append(r)
        print(f"{label:<30}{r['customers_served']:>7}"
              f"{r['avg_wait_sales']:>12.1f}m"
              f"{r['avg_wait_test_drive']:>12.1f}m"
              f"{r['avg_total_time']:>10.1f}m")
    return results

# ─── Sensitivity analysis ────────────────────────────────────
def sensitivity_analysis():
    print("\nSensitivity: inter-arrival time vs salesperson wait")
    print("─" * 45)
    print(f"  {'Inter-arrival':>14} | {'Avg wait SP':>12} | {'Served':>8}")
    print("  " + "─" * 42)
    for ia in [4, 6, 8, 10, 12, 15]:
        r = run_scenario(f"ia={ia}", 3, 2, seed=RANDOM_SEED, inter_arrival=ia)
        print(f"  {ia:>13}m | {r['avg_wait_sales']:>10.1f}m | {r['customers_served']:>8}")

# ─── Main ────────────────────────────────────────────────────
if __name__ == "__main__":
    print("╔══════════════════════════════════════════════╗")
    print("║  Car Showroom DES – Scenario Experiments     ║")
    print("╚══════════════════════════════════════════════╝")

    results = run_all_scenarios()
    sensitivity_analysis()

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "simulation_results.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader(); w.writerows(results)
    print(f"\nResults saved → {out}")
    print("Simulation complete.")