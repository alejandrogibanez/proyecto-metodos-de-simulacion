from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import scipy.optimize as opt
import scipy.stats as stats


def fit_truncated_normal(data: np.ndarray) -> tuple[float, float]:
    """Estima por máxima verosimilitud (MLE) los parámetros (mu, sigma)

    de una distribución Normal truncada en (0, +inf).
    """
    mu0, std0 = stats.norm.fit(data)

    def nll(params: np.ndarray) -> float:
        mu, log_s = params
        s = float(np.exp(log_s))
        a = (0.0 - mu) / s
        return -float(np.sum(stats.truncnorm.logpdf(data, a, np.inf, loc=mu, scale=s)))

    res = opt.minimize(
        nll,
        x0=np.array([mu0, np.log(std0)]),
        method="Nelder-Mead",
        options={"xatol": 1e-10, "fatol": 1e-10},
    )
    mu_mle = float(res.x[0])
    std_mle = float(np.exp(res.x[1]))
    return mu_mle, std_mle


def chi2_equiprobable(
    data: np.ndarray,
    dist: stats.rv_continuous,
    num_params: int,
    num_bins: int = 15,
) -> tuple[float, int, float, float]:
    """Ejecuta el contraste Chi-cuadrado con clases equiprobables que cubren todo el soporte."""
    probs = np.linspace(0.0, 1.0, num_bins + 1)
    edges = dist.ppf(probs)
    observed, _ = np.histogram(data, bins=edges)
    expected = np.full(num_bins, len(data) / num_bins)
    chi2_stat = float(np.sum((observed - expected) ** 2 / expected))
    df = num_bins - 1 - num_params
    p_val = float(1.0 - stats.chi2.cdf(chi2_stat, df))
    return chi2_stat, df, p_val, float(expected[0])


def main() -> None:
    # 1. Cargar datos
    filename = Path("E5.desplazamientos.txt")
    try:
        data = np.loadtxt(filename)
    except FileNotFoundError:
        print(f"Error: No se encontró el archivo '{filename}'.")
        print(f"Asegúrate de colocar '{filename}' en el mismo directorio que este script.")
        return

    n = len(data)
    print("=" * 65)
    print(" ANÁLISIS ESTADÍSTICO Y AJUSTE DE DISTRIBUCIONES ")
    print("=" * 65)
    print(f"Número de observaciones (N) : {n}")
    print(f"Media empírica              : {np.mean(data):.4f} minutos")
    print(f"Desv. típica muestral (ddof=1): {np.std(data, ddof=1):.4f} minutos")
    print(f"Desv. típica pobl. (ddof=0) : {np.std(data, ddof=0):.4f} minutos")
    print(
        f"Mínimo: {np.min(data):.4f} | "
        f"Máximo: {np.max(data):.4f} | "
        f"Mediana: {np.median(data):.4f} | "
        f"Valores <= 0: {int(np.sum(data <= 0))}"
    )
    print("-" * 65, "\n")

    # 2. Ajuste de distribuciones por Máxima Verosimilitud (MLE)
    # A) Normal truncada en (0, +inf)
    mu_tn, std_tn = fit_truncated_normal(data)
    a_tn = (0.0 - mu_tn) / std_tn
    dist_tn = stats.truncnorm(a_tn, np.inf, loc=mu_tn, scale=std_tn)

    # Referencia: Normal sin truncar
    mu_norm, std_norm = stats.norm.fit(data)

    # B) Uniforme U(a, b)
    a_unif, b_unif = float(np.min(data)), float(np.max(data))
    dist_unif = stats.uniform(loc=a_unif, scale=b_unif - a_unif)

    # C) Exponencial estándar (soporte x >= 0, loc=0)
    loc_exp, scale_exp = stats.expon.fit(data, floc=0)
    lambda_exp = 1.0 / scale_exp
    dist_exp = stats.expon(loc=loc_exp, scale=scale_exp)

    # 3. Contrastes de Kolmogorov-Smirnov (usando .cdf de distribuciones congeladas)
    ks_tn = stats.kstest(data, dist_tn.cdf)
    ks_unif = stats.kstest(data, dist_unif.cdf)
    ks_exp = stats.kstest(data, dist_exp.cdf)

    print("--- 1. CONTRASTES DE KOLMOGOROV-SMIRNOV (K-S) ---")
    print(f"A) NORMAL TRUNCADA (x > 0) N+(mu={mu_tn:.4f}, sigma={std_tn:.4f}):")
    print(f"   (Referencia sin truncar: mu={mu_norm:.4f}, sigma={std_norm:.4f})")
    print(f"   - Estadístico D = {ks_tn.statistic:.4f}")
    print(f"   - p-valor       = {ks_tn.pvalue:.4f}")
    dec_tn = "ACEPTAR H0 (Normal Truncada)" if ks_tn.pvalue > 0.05 else "RECHAZAR H0"
    print(f"   - Decisión (alpha=0.05): {dec_tn}\n")

    print(f"B) UNIFORME U(a={a_unif:.4f}, b={b_unif:.4f}):")
    print(f"   - Estadístico D = {ks_unif.statistic:.4f}")
    print(f"   - p-valor       = {ks_unif.pvalue:.4e}")
    dec_unif = "ACEPTAR H0" if ks_unif.pvalue > 0.05 else "RECHAZAR H0 (No es Uniforme)"
    print(f"   - Decisión (alpha=0.05): {dec_unif}\n")

    print(f"C) EXPONENCIAL Exp(lambda={lambda_exp:.4f}):")
    print(f"   - Estadístico D = {ks_exp.statistic:.4f}")
    print(f"   - p-valor       = {ks_exp.pvalue:.4e}")
    dec_exp = "ACEPTAR H0" if ks_exp.pvalue > 0.05 else "RECHAZAR H0 (No es Exponencial)"
    print(f"   - Decisión (alpha=0.05): {dec_exp}\n")

    # 4. Contrastes Chi-cuadrado con k=15 clases equiprobables sobre todo el soporte
    print("--- 2. CONTRASTES CHI-CUADRADO (k=15 CLASES EQUIPROBABLES) ---")
    for label, dist, r_params in [
        ("Normal Truncada (x > 0)", dist_tn, 2),
        ("Uniforme", dist_unif, 2),
        ("Exponencial (loc=0)", dist_exp, 1),
    ]:
        chi2_stat, df, p_val_chi2, exp_bin = chi2_equiprobable(data, dist, r_params, num_bins=15)
        dec = "ACEPTAR H0" if p_val_chi2 > 0.05 else "RECHAZAR H0"
        print(
            f"   - {label:<24}: X2 = {chi2_stat:.4f} | df = {df} | "
            f"Ei = {exp_bin:.2f} | p-valor = {p_val_chi2:.4e} -> {dec}"
        )
    print()

    # 5. Generación del gráfico de histograma y densidades ajustadas
    plt.figure(figsize=(9, 5))
    plt.hist(
        data,
        bins=30,
        density=True,
        alpha=0.6,
        color="#1f77b4",
        edgecolor="black",
        label=f"Datos Empíricos (N={n})",
    )

    x = np.linspace(0.0, float(np.max(data)) + 2.0, 400)
    plt.plot(
        x,
        dist_tn.pdf(x),
        "r-",
        lw=2.5,
        label=rf"Ajuste Normal Truncada ($x > 0$): $\mu={mu_tn:.2f}, \sigma={std_tn:.2f}$",
    )
    plt.plot(
        x,
        dist_unif.pdf(x),
        color="#ff7f0e",
        linestyle="--",
        lw=1.6,
        alpha=0.85,
        label=rf"Ajuste Uniforme $\mathcal{{U}}({a_unif:.2f}, {b_unif:.2f})$",
    )
    plt.plot(
        x,
        dist_exp.pdf(x),
        color="#2ca02c",
        linestyle=":",
        lw=1.8,
        alpha=0.9,
        label=rf"Ajuste Exponencial $\mathrm{{Exp}}(\lambda={lambda_exp:.4f})$",
    )

    plt.title("Ajuste de la Distribución de Tiempos de Desplazamiento", fontsize=12, fontweight="bold")
    plt.xlabel("Tiempo de Desplazamiento (minutos)", fontsize=11)
    plt.ylabel("Densidad de Probabilidad", fontsize=11)
    plt.xlim(0.0, float(np.max(data)) + 2.0)
    plt.ylim(0.0, 0.165)
    plt.legend(loc="upper right", fontsize=9.0, framealpha=0.92)
    plt.grid(True, linestyle="--", alpha=0.5)

    output_img = Path("imagenes/ajuste_desplazamientos.png")
    output_img.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_img, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Gráfico del ajuste guardado exitosamente como '{output_img}'.")


if __name__ == "__main__":
    main()
