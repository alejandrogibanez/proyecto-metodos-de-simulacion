from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

from simulate_port import PortSimulation, get_lambda_hour, run_experiment


def plot_lambda_arrival_rate(output_path: Path | str = "imagenes/tasa_llegadas.png") -> None:
    """Genera la curva de la tasa de llegadas lambda(t) para 24 horas."""
    t = np.linspace(0.0, 24.0, 600)
    lambdas = [get_lambda_hour(tv) for tv in t]

    vertices_t = [0, 5, 8, 15, 17, 24]
    vertices_l = [get_lambda_hour(tv) for tv in vertices_t]

    plt.figure(figsize=(8.5, 4.2))
    plt.plot(t, lambdas, color="#1f77b4", lw=2.5, label=r"Intensidad $\lambda(t)$")
    plt.scatter(vertices_t, vertices_l, color="#1f4e79", zorder=5, s=40)

    offsets = [(12, 8), (0, 9), (0, -14), (0, 9), (22, 4), (-16, 8)]
    for vx, vy, (dx, dy) in zip(vertices_t, vertices_l, offsets):
        plt.annotate(
            f"({vx}, {int(vy)})",
            xy=(vx, vy),
            xytext=(dx, dy),
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
            color="#1f4e79",
        )

    plt.title(
        r"Tasa de Llegadas de Petroleros $\lambda(t)$ según la Hora del Día",
        fontsize=12,
        fontweight="bold",
    )
    plt.xlabel("Hora del Día (h)", fontsize=11)
    plt.ylabel(r"Tasa $\lambda(t)$ (barcos/hora)", fontsize=11)
    plt.xticks([0, 5, 8, 12, 15, 17, 24])
    plt.ylim(4.4, 9.8)
    plt.grid(True, linestyle="--", alpha=0.5)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()


def plot_port_time_evolution(output_path: Path | str = "imagenes/evolucion_puerto.png") -> None:
    """Genera la serie temporal real (escalonada) de barcos atracados y en cola durante 3 días."""
    sim = PortSimulation(
        num_tugs=10,
        num_berths=20,
        sim_duration_min=3 * 24 * 60,
        warmup_min=24 * 60,
        seed=1000,
    )
    res = sim.run(record_trace=True)
    times_h = res["trace_t_h"]  # type: ignore[assignment]
    docked = res["trace_docked"]  # type: ignore[assignment]
    queue = res["trace_queue"]  # type: ignore[assignment]

    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(10, 5.2),
        sharex=True,
        gridspec_kw={"height_ratios": [2.2, 1.0], "hspace": 0.14},
    )

    ax1.step(times_h, docked, where="post", color="#1f77b4", lw=1.2, label="Barcos atracados en muelles")
    ax1.axhline(
        float(res["mean_docked_ships"]),  # type: ignore[arg-type]
        color="#1f4e79",
        linestyle=":",
        lw=1.3,
        label=f"Media de la muestra ({float(res['mean_docked_ships']):.2f} barcos)",  # type: ignore[arg-type]
    )
    ax1.set_ylabel("Barcos Atracados", fontsize=10.5)
    ax1.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax1.legend(loc="upper right", fontsize=9)
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.set_title(
        "Evolución Temporal Real del Puerto (Caso Base, Muestra de 3 Días tras Warm-up)",
        fontsize=12,
        fontweight="bold",
    )

    ax2.step(times_h, queue, where="post", color="#d62728", lw=1.3, label="Barcos esperando a atracar")
    ax2.set_xlabel("Tiempo desde el fin del calentamiento (Horas)", fontsize=10.5)
    ax2.set_ylabel("Cola de Entrada", fontsize=10.5)
    ax2.set_ylim(-0.1, max(1.2, max(queue) + 0.4))  # type: ignore[arg-type]
    ax2.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax2.legend(loc="upper right", fontsize=9)
    ax2.grid(True, linestyle="--", alpha=0.5)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()


def plot_scenario_comparison(output_path: Path | str = "imagenes/comparativa_escenarios.png") -> None:
    """Genera gráficos comparativos por métrica a partir de las 30 replicaciones reales."""
    base = run_experiment("Caso Base", num_tugs=10, num_berths=20, verbose=False)
    opt_a = run_experiment("Opción A (+3 Rem.)", num_tugs=13, num_berths=20, verbose=False)
    opt_b = run_experiment("Opción B (+5 Muelles)", num_tugs=10, num_berths=25, verbose=False)

    scenarios = ["Caso Base\n(10 R, 20 M)", "Opción A\n(13 R, 20 M)", "Opción B\n(10 R, 25 M)"]
    colors = ["#1f77b4", "#2ca02c", "#ff7f0e"]
    results = [base, opt_a, opt_b]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))

    # Panel 1: Tiempo medio en atracar (min) con IC 95%
    vals1 = [r["mean_time_to_berth"] for r in results]
    err1 = [r["ci95_time_to_berth"] for r in results]
    bars1 = axes[0].bar(scenarios, vals1, yerr=err1, capsize=4, color=colors, width=0.55)
    axes[0].set_title("Tiempo Medio en Atracar (IC 95%)", fontsize=10.5, fontweight="bold")
    axes[0].set_ylabel("Minutos", fontsize=10)
    axes[0].set_ylim(0, 11.8)
    axes[0].grid(axis="y", linestyle="--", alpha=0.5)
    for b, v in zip(bars1, vals1):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 0.35, f"{v:.2f}", ha="center", fontsize=9)

    # Panel 2: Ocupación media de muelles (%) con IC 95%
    vals2 = [r["berth_occupancy_pct"] for r in results]
    err2 = [r["ci95_berth_occupancy_pct"] for r in results]
    bars2 = axes[1].bar(scenarios, vals2, yerr=err2, capsize=4, color=colors, width=0.55)
    axes[1].set_title("Ocupación Media de Muelles (IC 95%)", fontsize=10.5, fontweight="bold")
    axes[1].set_ylabel("Porcentaje (%)", fontsize=10)
    axes[1].set_ylim(0, 3.4)
    axes[1].grid(axis="y", linestyle="--", alpha=0.5)
    for b, v in zip(bars2, vals2):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 0.10, f"{v:.2f}%", ha="center", fontsize=9)

    # Panel 3: Máxima cola puntual observada (barcos)
    vals3 = [int(r["abs_max_queue"]) for r in results]
    bars3 = axes[2].bar(scenarios, vals3, color=colors, width=0.55)
    axes[2].set_title("Cola Máxima Absoluta (30 Rép.)", fontsize=10.5, fontweight="bold")
    axes[2].set_ylabel("Barcos en espera", fontsize=10)
    axes[2].set_ylim(0, max(3, max(vals3) + 1))
    axes[2].yaxis.set_major_locator(MaxNLocator(integer=True))
    axes[2].grid(axis="y", linestyle="--", alpha=0.5)
    for b, v in zip(bars3, vals3):
        axes[2].text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v}", ha="center", fontsize=9)

    fig.suptitle(
        "Comparativa de Rendimiento entre Escenarios (30 Replicaciones de 30 Días)",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()


def main() -> None:
    plot_lambda_arrival_rate("imagenes/tasa_llegadas.png")
    plot_port_time_evolution("imagenes/evolucion_puerto.png")
    plot_scenario_comparison("imagenes/comparativa_escenarios.png")
    print(
        "Imágenes reales del puerto ('tasa_llegadas.png', 'evolucion_puerto.png', "
        "'comparativa_escenarios.png') generadas correctamente."
    )


if __name__ == "__main__":
    main()
