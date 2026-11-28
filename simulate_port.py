from collections import deque
from functools import lru_cache
import heapq
from pathlib import Path
import numpy as np
import scipy.stats as stats

from fit_desplazamientos import fit_truncated_normal

DEFAULT_DATA_FILE = Path(__file__).resolve().parent / "E5.desplazamientos.txt"
EMPTY_MU = 2.0
EMPTY_SIGMA = 1.0
CHI2_DF = 5


@lru_cache(maxsize=4)
def load_tow_params(filepath: Path = DEFAULT_DATA_FILE) -> tuple[float, float]:
    """Estima (mu, sigma) de la Normal truncada (x > 0) desde el fichero de desplazamientos."""
    data = np.loadtxt(filepath)
    return fit_truncated_normal(data)


def get_lambda_hour(t_hour: float) -> float:
    """Calcula la tasa instantánea de llegadas lambda(t) en barcos/hora

    para t en horas del día [0, 24), según la gráfica lineal a trozos
    del Enunciado 5 con vértices en (0,5), (5,7), (8,6), (15,9), (17,6), (24,5).
    """
    t = t_hour % 24.0
    if 0.0 <= t <= 5.0:
        return 5.0 + (7.0 - 5.0) * (t / 5.0)
    elif 5.0 < t <= 8.0:
        return 7.0 + (6.0 - 7.0) * ((t - 5.0) / 3.0)
    elif 8.0 < t <= 15.0:
        return 6.0 + (9.0 - 6.0) * ((t - 8.0) / 7.0)
    elif 15.0 < t <= 17.0:
        return 9.0 + (6.0 - 9.0) * ((t - 15.0) / 2.0)
    else:  # 17.0 < t <= 24.0
        return 6.0 + (5.0 - 6.0) * ((t - 17.0) / 7.0)


def generate_nhpp_arrivals(sim_duration_min: float, seed: int | None = None) -> list[float]:
    """Genera los tiempos de llegada de los barcos (en minutos) usando el

    algoritmo de adelgazamiento (Thinning de Lewis-Shedler) para un
    Proceso de Poisson No Homogéneo (NHPP).
    """
    rng = np.random.RandomState(seed)
    arrivals: list[float] = []
    t = 0.0
    lambda_max = 9.0 / 60.0  # Tasa máxima (9 barcos/h) en barcos/minuto

    while t < sim_duration_min:
        dt = float(rng.exponential(1.0 / lambda_max))
        t += dt
        if t >= sim_duration_min:
            break

        lambda_t = get_lambda_hour(t / 60.0) / 60.0
        if rng.rand() <= (lambda_t / lambda_max):
            arrivals.append(t)

    return arrivals


class PortSimulation:
    """Simulador de Sucesos Discretos (SSD) de la Operativa Portuaria."""

    def __init__(
        self,
        num_tugs: int = 10,
        num_berths: int = 20,
        sim_duration_min: float = 30 * 24 * 60,
        warmup_min: float = 24 * 60,
        tow_mu: float | None = None,
        tow_sigma: float | None = None,
        seed: int = 42,
    ):
        self.num_tugs = num_tugs
        self.num_berths = num_berths
        self.sim_duration = sim_duration_min
        self.warmup_min = warmup_min
        if tow_mu is None or tow_sigma is None:
            est_mu, est_sigma = load_tow_params()
            self.tow_mu = est_mu if tow_mu is None else tow_mu
            self.tow_sigma = est_sigma if tow_sigma is None else tow_sigma
        else:
            self.tow_mu = tow_mu
            self.tow_sigma = tow_sigma
        self.arrivals_seed = seed
        self.rng = np.random.RandomState(seed + 100_000)

    def _sample_trunc_normal(self, mu: float, sigma: float) -> float:
        """Muestreo exacto por rechazo de una Normal truncada en (0, +inf)."""
        while True:
            val = float(self.rng.normal(mu, sigma))
            if val > 0.0:
                return val

    def sample_tow_time(self) -> float:
        """Duración del desplazamiento con petrolero ~ N+(10.0021, 3.0465^2) min."""
        return self._sample_trunc_normal(self.tow_mu, self.tow_sigma)

    def sample_empty_travel_time(self) -> float:
        """Duración del desplazamiento en vacío del remolcador ~ N+(2, 1^2) min."""
        return self._sample_trunc_normal(EMPTY_MU, EMPTY_SIGMA)

    def sample_unload_time(self) -> float:
        """Tiempo de descarga en muelle ~ Chi-cuadrado(5) min (media = 5 min)."""
        return float(self.rng.chisquare(df=CHI2_DF))

    def run(self, record_trace: bool = False) -> dict[str, object]:
        total_duration = self.warmup_min + self.sim_duration
        arrivals = generate_nhpp_arrivals(total_duration, seed=self.arrivals_seed)

        # Cola de eventos ordenada cronológicamente: (tiempo, ev_counter, ev_type, payload)
        event_queue: list[tuple[float, int, str, object]] = []
        for idx, arr in enumerate(arrivals):
            heapq.heappush(event_queue, (arr, idx, "ARRIVAL", idx))

        free_berths = self.num_berths
        docked_ships = 0
        tugs_at_entrance = self.num_tugs
        tugs_at_berth = 0

        queue_incoming: deque[tuple[int, float]] = deque()
        queue_outgoing: deque[int] = deque()

        ship_arrival_time: dict[int, float] = {}
        ship_docked_time: dict[int, float] = {}

        # Métricas integradas en el tiempo en [warmup_min, total_duration]
        area_docked = 0.0
        area_queue = 0.0
        area_busy_tugs = 0.0
        max_queue = 0
        last_t = 0.0
        ev_counter = len(arrivals)

        trace_t_h: list[float] = []
        trace_docked: list[int] = []
        trace_queue: list[int] = []
        trace_started = False

        def accumulate_interval(t_start: float, t_end: float) -> None:
            nonlocal area_docked, area_queue, area_busy_tugs, max_queue, trace_started
            a = max(t_start, self.warmup_min)
            b = min(t_end, total_duration)
            if record_trace and not trace_started and t_end >= self.warmup_min:
                trace_t_h.append(0.0)
                trace_docked.append(docked_ships)
                trace_queue.append(len(queue_incoming))
                trace_started = True
            if b > a:
                dt = b - a
                area_docked += docked_ships * dt
                area_queue += len(queue_incoming) * dt
                busy_tugs = self.num_tugs - tugs_at_entrance - tugs_at_berth
                area_busy_tugs += busy_tugs * dt
                if len(queue_incoming) > max_queue:
                    max_queue = len(queue_incoming)

        def dispatch(curr_t: float) -> None:
            nonlocal tugs_at_entrance, tugs_at_berth, free_berths, docked_ships, ev_counter

            while (tugs_at_entrance + tugs_at_berth) > 0:
                # Prioridad 1: Barcos esperando para atracar (si hay muelle disponible)
                if queue_incoming and free_berths > 0:
                    ship_id, arr_t = queue_incoming.popleft()
                    free_berths -= 1

                    if tugs_at_entrance > 0:
                        tugs_at_entrance -= 1
                        t_empty = 0.0
                    else:
                        tugs_at_berth -= 1
                        t_empty = self.sample_empty_travel_time()

                    t_tow = self.sample_tow_time()
                    ev_counter += 1

                    if t_empty > 0.0:
                        heapq.heappush(
                            event_queue,
                            (curr_t + t_empty, ev_counter, "TUG_ARRIVED_ENTRANCE", (ship_id, t_tow)),
                        )
                    else:
                        heapq.heappush(
                            event_queue,
                            (curr_t + t_tow, ev_counter, "DOCK", (ship_id, arr_t)),
                        )

                # Prioridad 2: Barcos esperando para desatracar y salir
                elif queue_outgoing:
                    ship_id = queue_outgoing.popleft()

                    if tugs_at_berth > 0:
                        tugs_at_berth -= 1
                        t_empty = 0.0
                    else:
                        tugs_at_entrance -= 1
                        t_empty = self.sample_empty_travel_time()

                    t_tow = self.sample_tow_time()
                    ev_counter += 1

                    if t_empty > 0.0:
                        heapq.heappush(
                            event_queue,
                            (curr_t + t_empty, ev_counter, "TUG_ARRIVED_BERTH", (ship_id, t_tow)),
                        )
                    else:
                        # El remolcador ya está en el muelle: el barco desatraca inmediatamente
                        docked_ships -= 1
                        free_berths += 1
                        heapq.heappush(
                            event_queue,
                            (curr_t + t_tow, ev_counter, "LEFT", ship_id),
                        )
                else:
                    break

        while event_queue:
            t, _, ev_type, data = heapq.heappop(event_queue)
            if t > total_duration:
                break

            accumulate_interval(last_t, t)
            last_t = t

            if ev_type == "ARRIVAL":
                ship_id = int(data)  # type: ignore[arg-type]
                ship_arrival_time[ship_id] = t
                queue_incoming.append((ship_id, t))
                dispatch(t)

            elif ev_type == "TUG_ARRIVED_ENTRANCE":
                ship_id, t_tow = data  # type: ignore[misc]
                ev_counter += 1
                heapq.heappush(
                    event_queue,
                    (t + t_tow, ev_counter, "DOCK", (ship_id, ship_arrival_time[ship_id])),
                )

            elif ev_type == "DOCK":
                ship_id, _ = data  # type: ignore[misc]
                ship_docked_time[ship_id] = t
                docked_ships += 1
                tugs_at_berth += 1
                ev_counter += 1
                t_unload = self.sample_unload_time()
                heapq.heappush(event_queue, (t + t_unload, ev_counter, "UNLOAD_END", ship_id))
                dispatch(t)

            elif ev_type == "UNLOAD_END":
                ship_id = int(data)  # type: ignore[arg-type]
                queue_outgoing.append(ship_id)
                dispatch(t)

            elif ev_type == "TUG_ARRIVED_BERTH":
                ship_id, t_tow = data  # type: ignore[misc]
                # Al llegar el remolcador vacío al muelle, el petrolero desatraca y libera muelle
                docked_ships -= 1
                free_berths += 1
                ev_counter += 1
                heapq.heappush(event_queue, (t + t_tow, ev_counter, "LEFT", ship_id))
                dispatch(t)

            elif ev_type == "LEFT":
                tugs_at_entrance += 1
                dispatch(t)

            if t >= self.warmup_min:
                if len(queue_incoming) > max_queue:
                    max_queue = len(queue_incoming)
                if record_trace:
                    trace_t_h.append((t - self.warmup_min) / 60.0)
                    trace_docked.append(docked_ships)
                    trace_queue.append(len(queue_incoming))

        accumulate_interval(last_t, total_duration)
        if record_trace:
            if not trace_started:
                trace_t_h.append(0.0)
                trace_docked.append(docked_ships)
                trace_queue.append(len(queue_incoming))
            trace_t_h.append(self.sim_duration / 60.0)
            trace_docked.append(docked_ships)
            trace_queue.append(len(queue_incoming))

        time_to_dock = [
            ship_docked_time[s] - ship_arrival_time[s]
            for s in ship_docked_time
            if ship_arrival_time[s] >= self.warmup_min
        ]

        result: dict[str, object] = {
            "mean_time_to_berth": float(np.mean(time_to_dock)) if time_to_dock else 0.0,
            "max_time_to_berth": float(np.max(time_to_dock)) if time_to_dock else 0.0,
            "mean_docked_ships": area_docked / self.sim_duration,
            "mean_queue_waiting": area_queue / self.sim_duration,
            "max_queue_waiting": max_queue,
            "tug_utilization_pct": (area_busy_tugs / (self.num_tugs * self.sim_duration)) * 100.0,
        }
        if record_trace:
            result["trace_t_h"] = trace_t_h
            result["trace_docked"] = trace_docked
            result["trace_queue"] = trace_queue
        return result


def _ci95_halfwidth(values: list[float]) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    sem = float(stats.sem(values))
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    return t_crit * sem


def run_experiment(
    name: str,
    num_tugs: int,
    num_berths: int,
    num_replications: int = 30,
    sim_duration_min: float = 30 * 24 * 60,
    warmup_min: float = 24 * 60,
    verbose: bool = True,
) -> dict[str, float]:
    mean_dock_times: list[float] = []
    max_dock_times: list[float] = []
    mean_docked_ships: list[float] = []
    mean_queues: list[float] = []
    max_queues: list[int] = []
    tug_utils: list[float] = []

    for rep in range(num_replications):
        sim = PortSimulation(
            num_tugs=num_tugs,
            num_berths=num_berths,
            sim_duration_min=sim_duration_min,
            warmup_min=warmup_min,
            seed=1000 + rep,
        )
        res = sim.run()

        mean_dock_times.append(float(res["mean_time_to_berth"]))  # type: ignore[arg-type]
        max_dock_times.append(float(res["max_time_to_berth"]))  # type: ignore[arg-type]
        mean_docked_ships.append(float(res["mean_docked_ships"]))  # type: ignore[arg-type]
        mean_queues.append(float(res["mean_queue_waiting"]))  # type: ignore[arg-type]
        max_queues.append(int(res["max_queue_waiting"]))  # type: ignore[arg-type]
        tug_utils.append(float(res["tug_utilization_pct"]))  # type: ignore[arg-type]

    occupancy_pct = [100.0 * d / num_berths for d in mean_docked_ships]

    summary = {
        "num_tugs": float(num_tugs),
        "num_berths": float(num_berths),
        "mean_time_to_berth": float(np.mean(mean_dock_times)),
        "ci95_time_to_berth": _ci95_halfwidth(mean_dock_times),
        "mean_max_time_to_berth": float(np.mean(max_dock_times)),
        "abs_max_time_to_berth": float(np.max(max_dock_times)),
        "mean_docked_ships": float(np.mean(mean_docked_ships)),
        "ci95_docked_ships": _ci95_halfwidth(mean_docked_ships),
        "berth_occupancy_pct": float(np.mean(occupancy_pct)),
        "ci95_berth_occupancy_pct": _ci95_halfwidth(occupancy_pct),
        "tug_utilization_pct": float(np.mean(tug_utils)),
        "ci95_tug_utilization_pct": _ci95_halfwidth(tug_utils),
        "mean_queue_waiting": float(np.mean(mean_queues)),
        "ci95_queue_waiting": _ci95_halfwidth(mean_queues),
        "mean_max_queue": float(np.mean(max_queues)),
        "abs_max_queue": float(np.max(max_queues)),
    }

    if verbose:
        print(f"\n{'=' * 65}")
        print(f" ESCENARIO: {name} ({num_tugs} Remolcadores, {num_berths} Muelles)")
        print(f"{'=' * 65}")
        print(
            f" - Tiempo medio en atracar  : {summary['mean_time_to_berth']:.3f} "
            f"+/- {summary['ci95_time_to_berth']:.3f} min (IC 95%)"
        )
        print(
            f" - Tiempo máximo en atracar : {summary['mean_max_time_to_berth']:.2f} min "
            f"(Máx absoluto: {summary['abs_max_time_to_berth']:.2f} min)"
        )
        print(
            f" - Nº medio barcos atracados: {summary['mean_docked_ships']:.3f} "
            f"+/- {summary['ci95_docked_ships']:.3f} (IC 95%)"
        )
        print(
            f" - Ocupación de muelles     : {summary['berth_occupancy_pct']:.2f}% "
            f"+/- {summary['ci95_berth_occupancy_pct']:.2f}%"
        )
        print(
            f" - Utilización remolcadores : {summary['tug_utilization_pct']:.2f}% "
            f"+/- {summary['ci95_tug_utilization_pct']:.2f}%"
        )
        print(
            f" - Nº medio barcos en cola  : {summary['mean_queue_waiting']:.5f} "
            f"+/- {summary['ci95_queue_waiting']:.5f} (IC 95%)"
        )
        print(
            f" - Nº máximo barcos en cola : {summary['mean_max_queue']:.2f} "
            f"(Máx absoluto: {int(summary['abs_max_queue'])})"
        )

    return summary


if __name__ == "__main__":
    run_experiment("Caso Base", num_tugs=10, num_berths=20)
    run_experiment("Opción A (+3 Remolcadores)", num_tugs=13, num_berths=20)
    run_experiment("Opción B (+5 Muelles)", num_tugs=10, num_berths=25)
