# Métodos de Simulación — Enunciado 5 (Ejercicio 2)

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![LaTeX](https://img.shields.io/badge/LaTeX-Memoria_Técnica-1f4e79.svg)](pdf/main.tex)

Solución al **Ejercicio 2 del Enunciado 5** de la asignatura **Métodos de Simulación** del *Máster Universitario en Inteligencia Artificial (MUIA)*.

El módulo resuelve el problema combinatorio de las **13 Reinas** ($n = 13$) mediante un **Algoritmo Genético permutacional** con selección por torneo ($k = 3$), cruce por orden (OX) adaptado, mutación *swap* ($p_m = 0.3$) y elitismo ($E = 2$).

---

## 📁 Estructura del Repositorio

```text
.
├── solve_13queens_ga.py            # AG permutacional, verificación, benchmark multi-semilla y tablero
├── generate_convergence_plot.py    # Curva de convergencia generada desde solve_13queens_ga.py
│
├── imagenes/                       # Salidas gráficas empleadas en la memoria técnica
│   ├── convergencia_ag_13reinas.png
│   └── tablero_13reinas.png
│
├── pdf/                            # Fuente y compilación de la memoria en LaTeX
│   ├── main.tex
│   └── build/main.pdf
│
└── README.md
```

---

## 🚀 Ejecución

```bash
python solve_13queens_ga.py
python generate_convergence_plot.py
```

La ejecución de referencia (`seed=123`) obtiene la solución $P^* = [9, 0, 2, 8, 6, 11, 1, 5, 12, 10, 4, 7, 3]$ con $0$ colisiones en la generación `104`, y el benchmark sobre 30 semillas independientes (`100..129`) alcanza un $100.0\%$ de éxito.
