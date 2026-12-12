from pathlib import Path
import matplotlib.pyplot as plt

from solve_13queens_ga import run_genetic_algorithm


def run_ga_and_plot(
    n: int = 13,
    pop_size: int = 200,
    max_gen: int = 500,
    p_mut: float = 0.3,
    k_tournament: int = 3,
    elitism: int = 2,
    seed: int = 123,
    output_filename: Path | str = "imagenes/convergencia_ag_13reinas.png",
) -> None:
    """Ejecuta el Algoritmo Genético desde solve_13queens_ga y genera la curva de convergencia."""
    res = run_genetic_algorithm(
        n=n,
        pop_size=pop_size,
        max_gen=max_gen,
        p_mut=p_mut,
        k_tournament=k_tournament,
        elitism=elitism,
        seed=seed,
    )
    best_history: list[int] = res["best_history"]  # type: ignore[assignment]
    mean_history: list[float] = res["mean_history"]  # type: ignore[assignment]
    gen_found = int(res["generation"])  # type: ignore[arg-type]

    if bool(res["solved"]):
        print(
            f"¡Solución óptima alcanzada en la generación {gen_found} "
            f"({float(res['elapsed_s']):.4f} s)!"
        )
    else:
        print(
            f"Máximo de {max_gen} generaciones alcanzado sin 0 colisiones "
            f"(mejor fitness={res['collisions']})."
        )

    plt.figure(figsize=(8, 4.5))
    generations = range(len(best_history))

    plt.plot(
        generations,
        best_history,
        color="#d62728",
        lw=2.5,
        label="Mínimas Colisiones (Mejor Individuo)",
    )
    plt.plot(
        generations,
        mean_history,
        color="#1f77b4",
        linestyle="--",
        lw=1.8,
        label="Colisiones Medias de la Población",
    )

    plt.title(
        f"Curva de Convergencia del Algoritmo Genético ({n}-Reinas)",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    plt.xlabel("Generación", fontsize=11)
    plt.ylabel("Número de Colisiones (Amenazas)", fontsize=11)
    plt.legend(loc="upper right", fontsize=10)
    plt.grid(True, linestyle="--", alpha=0.5)

    out = Path(output_filename)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Imagen guardada exitosamente como '{out}'.")


if __name__ == "__main__":
    run_ga_and_plot()
