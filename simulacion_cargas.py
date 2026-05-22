#!/usr/bin/env python3
"""
Simulacion de cargas electricas — Proyecto Fisica III
Minimizacion de energia electrostatica

Algoritmo (segun el proyecto):
  Seleccionar una carga aleatoria, moverla una pequena distancia delta
  en direccion aleatoria, y aceptar el movimiento solo si:
    - Permanece dentro del dominio [-L, L] x [-L, L]
    - Reduce la energia total del sistema

Formulas implementadas:
    U     = k * Sum(i<j) qi*qj / |ri - rj|          (energia total)
    V(r)  = k * Sum_i qi / |r - ri|                  (potencial electrico)
    E(r)  = k * Sum_i qi * (r - ri) / |r - ri|^3     (campo electrico)
"""

import sys
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from pathlib import Path

# ══════════════════════════════════════════════════════════════════════════════
# ESTILO GLOBAL
# ══════════════════════════════════════════════════════════════════════════════

plt.rcParams.update({
    'font.size': 14,
    'axes.titlesize': 16,
    'axes.labelsize': 14,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 11,
    'figure.titlesize': 18,
})

# ══════════════════════════════════════════════════════════════════════════════
# PARAMETROS
# ══════════════════════════════════════════════════════════════════════════════

K          = 1.0       # Constante de Coulomb (normalizada)
N          = 50        # Numero de cargas
L          = 10.0      # Dominio: [-L, L] x [-L, L]
DELTA      = 0.5       # Desplazamiento maximo por paso
MAX_ITER   = 200_000   # Iteraciones maximas
R_MIN      = 0.5       # Radio de exclusion: distancia minima entre cargas
GRID_N     = 200       # Resolucion de grilla para mapas
ANIM_FRAMES = 180      # Frames maximos en animacion GIF
N_SEEDS    = 5         # Configuraciones iniciales para comparacion

OUTPUT_DIR = Path("outputs")


# ══════════════════════════════════════════════════════════════════════════════
# FISICA
# ══════════════════════════════════════════════════════════════════════════════

def total_energy(positions, charges, k=K):
    """
    U = k * Sum(i<j) qi*qj / |ri - rj|

    Calcula la energia electrostatica total del sistema.
    """
    diff = positions[:, np.newaxis, :] - positions[np.newaxis, :, :]
    dist = np.sqrt((diff ** 2).sum(axis=-1))
    np.fill_diagonal(dist, np.inf)
    n = len(charges)
    mask = np.triu(np.ones((n, n), dtype=bool), k=1)
    qi_qj = np.outer(charges, charges)
    return float(k * np.sum(qi_qj[mask] / dist[mask]))


def delta_energy(positions, charges, idx, new_pos, k=K, r_min=R_MIN):
    """
    Cambio de energia O(N) al mover solo la carga idx.

    dU = k*qi * Sum(j!=i) qj * (1/r_new_j - 1/r_old_j)

    Si la nueva posicion esta a distancia < r_min de cualquier otra carga,
    se retorna inf (movimiento rechazado) para evitar singularidades
    y colapso de cargas opuestas.
    """
    r_new = np.linalg.norm(positions - new_pos, axis=1)
    mask = np.ones(len(charges), dtype=bool)
    mask[idx] = False

    if np.any(r_new[mask] < r_min):
        return float('inf')

    old_pos = positions[idx]
    r_old = np.linalg.norm(positions - old_pos, axis=1)
    r_old_safe = np.maximum(r_old[mask], 1e-10)
    r_new_safe = np.maximum(r_new[mask], 1e-10)
    dU = k * charges[idx] * np.sum(
        charges[mask] * (1.0 / r_new_safe - 1.0 / r_old_safe)
    )
    return float(dU)


def electric_potential_grid(positions, charges, gx, gy, k=K, reg=0.35):
    """
    V(r) = k * Sum_i qi / |r - ri|

    Calcula el potencial electrico en cada punto de la grilla.
    Se usa regularizacion (reg) para evitar singularidades en las cargas.
    """
    V = np.zeros_like(gx, dtype=float)
    for pos, q in zip(positions, charges):
        r = np.sqrt((gx - pos[0])**2 + (gy - pos[1])**2)
        r = np.maximum(r, reg)
        V += k * q / r
    return V


def electric_field_grid(positions, charges, gx, gy, k=K, reg=0.35):
    """
    E(r) = k * Sum_i qi * (r - ri) / |r - ri|^3

    Retorna (Ex, Ey) en cada punto de la grilla.
    """
    Ex = np.zeros_like(gx, dtype=float)
    Ey = np.zeros_like(gy, dtype=float)
    for pos, q in zip(positions, charges):
        dx = gx - pos[0]
        dy = gy - pos[1]
        r = np.sqrt(dx**2 + dy**2)
        r = np.maximum(r, reg)
        r3 = r ** 3
        Ex += k * q * dx / r3
        Ey += k * q * dy / r3
    return Ex, Ey


def avg_pairwise_distance(positions):
    """Distancia promedio entre todos los pares de cargas."""
    n = len(positions)
    total = 0.0
    count = 0
    for i in range(n):
        for j in range(i + 1, n):
            total += np.linalg.norm(positions[i] - positions[j])
            count += 1
    return total / count if count > 0 else 0.0


# ══════════════════════════════════════════════════════════════════════════════
# SIMULACION (Monte Carlo puro)
# ══════════════════════════════════════════════════════════════════════════════

def run_simulation(charge_mode="positive", seed=42, max_iter=MAX_ITER,
                   delta=DELTA, n_cargas=N, l_domain=L, k_const=K,
                   r_min=R_MIN, verbose=True):
    """
    Algoritmo del proyecto:
    1. Seleccionar una carga aleatoria
    2. Moverla una distancia aleatoria en [0, delta] en direccion aleatoria
    3. Aceptar solo si permanece dentro del dominio Y reduce la energia total

    Parametros:
        charge_mode: "positive" (todas +1) o "mixed" (+1 y -1)
        seed: semilla aleatoria para reproducibilidad
        max_iter: numero maximo de iteraciones
        delta: desplazamiento maximo por paso
        n_cargas: numero de cargas
        l_domain: semidimension del dominio [-L, L]
        k_const: constante de Coulomb
        r_min: radio de exclusion minima entre cargas
    """
    np.random.seed(seed)

    if verbose:
        print(f"  [{charge_mode:8s}] seed={seed} | N={n_cargas} | "
              f"delta={delta} | L={l_domain} | R_MIN={r_min} | max_iter={max_iter:,}")

    t0 = time.time()

    if charge_mode == "positive":
        charges = np.ones(n_cargas)
    elif charge_mode == "mixed":
        n_pos = n_cargas // 2
        n_neg = n_cargas - n_pos
        charges = np.concatenate([np.ones(n_pos), -np.ones(n_neg)])
        np.random.shuffle(charges)
    else:
        raise ValueError("Modo desconocido. Use 'positive' o 'mixed'.")

    positions = np.zeros((n_cargas, 2))
    for i in range(n_cargas):
        placed = False
        attempts = 0
        while not placed:
            pos = np.random.uniform(-l_domain, l_domain, 2)
            if i == 0:
                positions[i] = pos
                placed = True
            else:
                dists = np.linalg.norm(positions[:i] - pos, axis=1)
                if np.all(dists >= r_min):
                    positions[i] = pos
                    placed = True
            attempts += 1
            if attempts > 5000:
                positions[i] = pos
                placed = True

    U = total_energy(positions, charges, k=k_const)

    hist_energy = [U]
    hist_positions = [positions.copy()]
    hist_iters = [0]
    accepted = 0

    for iteration in range(max_iter):
        idx = np.random.randint(n_cargas)

        angle = np.random.uniform(0, 2 * np.pi)
        step = np.random.uniform(0, delta)
        direction = np.array([np.cos(angle), np.sin(angle)])
        new_pos = positions[idx] + step * direction

        if np.any(np.abs(new_pos) > l_domain):
            continue

        dU = delta_energy(positions, charges, idx, new_pos, k=k_const, r_min=r_min)

        if dU < 0:
            positions[idx] = new_pos
            U += dU
            accepted += 1
            hist_energy.append(U)
            hist_positions.append(positions.copy())
            hist_iters.append(accepted)

    elapsed = time.time() - t0

    if verbose:
        E0 = hist_energy[0]
        Ef = hist_energy[-1]
        pct = (E0 - Ef) / abs(E0) * 100 if E0 != 0 else 0
        print(f"  [{charge_mode:8s}] Aceptados={accepted:,}/{max_iter:,} | "
              f"U_0={E0:+.3f} -> U_f={Ef:+.3f} ({pct:+.1f}%) | {elapsed:.1f}s")

    return {
        "mode": charge_mode,
        "seed": seed,
        "charges": charges.copy(),
        "initial_positions": hist_positions[0].copy(),
        "final_positions": hist_positions[-1].copy(),
        "hist_positions": hist_positions,
        "hist_energy": np.array(hist_energy),
        "hist_iters": np.array(hist_iters),
        "accepted": accepted,
        "elapsed": elapsed,
        "l_domain": l_domain,
        "k_const": k_const,
        "n_cargas": n_cargas,
        "delta": delta,
        "r_min": r_min,
    }


# ══════════════════════════════════════════════════════════════════════════════
# VISUALIZACIONES
# ══════════════════════════════════════════════════════════════════════════════

def _scatter(ax, positions, charges, title, energy=None, l_domain=L):
    """Scatter plot: rojo = +1, azul = -1."""
    pos_m = charges > 0
    neg_m = charges < 0
    ax.scatter(positions[pos_m, 0], positions[pos_m, 1],
               c="red", s=70, zorder=5, edgecolors="darkred",
               linewidths=0.5, label="q = +1")
    if np.any(neg_m):
        ax.scatter(positions[neg_m, 0], positions[neg_m, 1],
                   c="blue", s=70, zorder=5, edgecolors="darkblue",
                   linewidths=0.5, label="q = -1")
    ax.set_xlim(-l_domain - 0.5, l_domain + 0.5)
    ax.set_ylim(-l_domain - 0.5, l_domain + 0.5)
    ax.set_aspect("equal")
    ax.set_xticks(np.arange(-l_domain, l_domain + 0.1, 2))
    ax.set_yticks(np.arange(-l_domain, l_domain + 0.1, 2))
    ax.set_xticks(np.arange(-l_domain, l_domain + 0.1, 0.5), minor=True)
    ax.set_yticks(np.arange(-l_domain, l_domain + 0.1, 0.5), minor=True)
    ax.grid(True, which='major', alpha=0.75, color='black', linewidth=0.9)
    ax.grid(True, which='minor', alpha=0.45, color='gray', linewidth=0.3)
    ax.tick_params(which='major', length=5)
    ax.tick_params(which='minor', length=2)
    label = title if energy is None else f"{title}\nU = {energy:+.3f}"
    ax.set_title(label, fontsize=10)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    if np.any(neg_m):
        ax.legend(fontsize=8, loc="upper right")


def plot_initial_final(result, path):
    """Configuracion inicial vs final (scatter plot)."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    l_domain = result["l_domain"]
    E0 = result["hist_energy"][0]
    Ef = result["hist_energy"][-1]
    _scatter(axes[0], result["initial_positions"], result["charges"],
             "Configuracion inicial", E0, l_domain)
    _scatter(axes[1], result["final_positions"], result["charges"],
             "Configuracion final", Ef, l_domain)
    mode_lbl = "Cargas positivas (+1)" if result["mode"] == "positive" else "Cargas mixtas (+/-1)"
    fig.suptitle(f"{mode_lbl} — Energia: {E0:+.2f} -> {Ef:+.2f}",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    _log(path)


def plot_energy_evolution(result, path):
    """U(t) en funcion de la iteracion aceptada."""
    fig, ax = plt.subplots(figsize=(11, 5))
    iters = result["hist_iters"]
    energies = result["hist_energy"]
    ax.plot(iters, energies, color="steelblue", linewidth=1.0, alpha=0.9,
            label="U(t)")
    ax.axhline(energies[-1], color="orange", linestyle="--", linewidth=1.2,
               label=f"U_final = {energies[-1]:+.3f}")
    ax.scatter([0], [energies[0]], c="green", s=80, zorder=6,
               label=f"U_0 = {energies[0]:+.3f}")
    ax.set_xlabel("Iteracion aceptada (t)", fontsize=12)
    ax.set_ylabel("Energia electrostatica U(t)", fontsize=12)
    mode_lbl = "cargas positivas" if result["mode"] == "positive" else "cargas mixtas"
    ax.set_title(f"Evolucion de la energia — {mode_lbl}\n"
                 f"(tendencia decreciente -> convergencia)", fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    _log(path)


def plot_energy_histogram(result, path):
    """
    Histograma de energias U_t en escala log-log con barras reales.
    Caso positivo (U > 0): ejes log(U) vs log(frecuencia).
    Caso mixto (U < 0): ejes log(-U) vs log(frecuencia).
    """
    energies = result["hist_energy"]
    mode_lbl = "positivas" if result["mode"] == "positive" else "mixtas"
    
    # Determinar variable para eje X logaritmico
    if np.all(energies > 0):
        x_data = energies
        x_label = "Energia U_t"
        x_sign = 1
    elif np.all(energies < 0):
        x_data = -energies
        x_label = "-U_t  (U_t < 0)"
        x_sign = -1
    else:
        x_data = np.abs(energies)
        x_label = "|U_t|"
        x_sign = 0
    
    # Calcular estadisticas
    e_mean = float(np.mean(energies))
    e_std = float(np.std(energies))
    e_skew = (float(np.mean((energies - e_mean)**3) / e_std**3)
              if e_std > 0 else 0)
    
    # Bins en escala logaritmica
    x_min = float(np.min(x_data[x_data > 0]))
    x_max = float(np.max(x_data))
    n_bins = 35
    bins = np.logspace(np.log10(x_min * 0.97), np.log10(x_max * 1.01), n_bins + 1)
    
    fig, axes = plt.subplots(1, 2, figsize=(17, 6))
    
    # Trans-x para las marcas verticales
    trans_x0 = x_data[0] if x_sign != 0 else energies[0]
    trans_xf = x_data[-1] if x_sign != 0 else energies[-1]
    trans_xm = abs(e_mean) if x_sign != 0 else abs(e_mean)
    
    # ---- Panel izquierdo: Histograma de frecuencias ----
    ax = axes[0]
    counts, _ = np.histogram(x_data, bins=bins)
    bin_centers = np.sqrt(bins[:-1] * bins[1:])
    bin_widths = bins[1:] - bins[:-1]
    mask = counts > 0
    ax.bar(bin_centers[mask], counts[mask], width=bin_widths[mask],
           color="steelblue", edgecolor="black", linewidth=0.4, alpha=0.8)
    ax.set_xscale('log')
    ax.set_yscale('log')
    
    ymax = counts.max() * 2.5
    ax.set_ylim(0.5, ymax)
    ax.axvline(trans_x0, color="green", linestyle="--", linewidth=2,
               label=f"U_0 (inicio) = {energies[0]:+.2f}")
    ax.axvline(trans_xf, color="orange", linestyle="--", linewidth=2,
               label=f"U_f (final)  = {energies[-1]:+.2f}")
    ax.axvline(trans_xm, color="red", linestyle=":", linewidth=1.8,
               label=f"Media = {e_mean:+.2f}")
    ax.set_xlabel(x_label + " (escala log)")
    ax.set_ylabel("Frecuencia (escala log)")
    ax.set_title(f"Distribucion de energias (log-log) — cargas {mode_lbl}")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, which='both', axis='y')
    
    # ---- Panel derecho: Densidad de probabilidad ----
    ax2 = axes[1]
    counts2, _ = np.histogram(x_data, bins=bins, density=True)
    mask2 = counts2 > 0
    ax2.bar(bin_centers[mask2], counts2[mask2], width=bin_widths[mask2],
            color="coral", edgecolor="black", linewidth=0.4, alpha=0.8)
    ax2.set_xscale('log')
    ax2.set_yscale('log')
    
    ymax2 = counts2.max() * 2.5
    ax2.set_ylim(max(counts2[counts2 > 0].min() if np.any(counts2 > 0) else 1e-10, 1e-10) * 0.5, ymax2)
    
    ax2.set_xlabel(x_label + " (escala log)")
    ax2.set_ylabel("Densidad de probabilidad (escala log)")
    ax2.set_title(f"Densidad de probabilidad — cargas {mode_lbl}\n"
                  f"(media={e_mean:+.2f}, desv.est={e_std:.2f}, "
                  f"asimetria={e_skew:.2f})")
    ax2.grid(True, alpha=0.3, which='both', axis='y')
    
    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    _log(path)


def plot_energy_vs_distance(result, path):
    """
    Energia vs distancia promedio entre cargas.
    El proyecto pide: graficar energia vs distancia promedio para analizar
    como la intensidad de la interaccion cambia al acercarse o separarse.
    """
    hist_pos = result["hist_positions"]
    energies = result["hist_energy"]
    n_frames = len(hist_pos)

    step = max(1, n_frames // 300)
    indices = list(range(0, n_frames, step))
    if indices[-1] != n_frames - 1:
        indices.append(n_frames - 1)

    mean_dists = []
    sampled_energies = []
    n = len(result["charges"])
    for i in indices:
        pos = hist_pos[i]
        dists = []
        for a in range(n):
            for b in range(a + 1, n):
                dists.append(np.linalg.norm(pos[a] - pos[b]))
        mean_dists.append(float(np.mean(dists)))
        sampled_energies.append(float(energies[i]))

    mean_dists = np.array(mean_dists)
    sampled_energies = np.array(sampled_energies)
    colors = np.linspace(0, 1, len(mean_dists))

    fig, ax = plt.subplots(figsize=(10, 6))
    sc = ax.scatter(mean_dists, sampled_energies, c=colors, cmap="coolwarm",
                    s=18, alpha=0.7, edgecolors="none")
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("Progreso temporal (azul=inicio -> rojo=final)", fontsize=10)
    ax.scatter([mean_dists[0]], [sampled_energies[0]],
               c="green", s=120, zorder=8, marker="^",
               label=f"Inicio: d={mean_dists[0]:.2f}, U={sampled_energies[0]:+.2f}")
    ax.scatter([mean_dists[-1]], [sampled_energies[-1]],
               c="black", s=120, zorder=8, marker="*",
               label=f"Final:  d={mean_dists[-1]:.2f}, U={sampled_energies[-1]:+.2f}")

    mode_lbl = "positivas" if result["mode"] == "positive" else "mixtas"
    ax.set_xlabel("Distancia promedio entre cargas [m]", fontsize=12)
    ax.set_ylabel("Energia electrostatica U(t)", fontsize=12)
    ax.set_title(f"Energia vs Distancia promedio — cargas {mode_lbl}", fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    _log(path)


def plot_mobile_charge_heatmap(result, path, mobile_idx=0, grid_n=50):
    """
    Mapa de calor U(x,y): fijar todas las cargas excepto una, desplazar esa
    carga en el plano y calcular la energia total en cada posicion.

    El proyecto pide: "Fijar todas las cargas excepto una, desplazar esa
    carga en el plano y calcular la energia total del sistema en cada nueva
    posicion y realizar el mapa de calor."
    """
    positions = result["final_positions"].copy()
    charges = result["charges"].copy()
    l_domain = result["l_domain"]
    sim_k = result["k_const"]
    mode_lbl = "positivas" if result["mode"] == "positive" else "mixtas"

    x_vals = np.linspace(-l_domain, l_domain, grid_n)
    y_vals = np.linspace(-l_domain, l_domain, grid_n)
    gx, gy = np.meshgrid(x_vals, y_vals)

    U_map = np.zeros_like(gx, dtype=float)
    saved_pos = positions[mobile_idx].copy()
    q_mobile = charges[mobile_idx]

    for i in range(grid_n):
        for j in range(grid_n):
            positions[mobile_idx] = np.array([gx[i, j], gy[i, j]])
            U_map[i, j] = total_energy(positions, charges, k=sim_k)

    positions[mobile_idx] = saved_pos

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(U_map, extent=[-l_domain, l_domain, -l_domain, l_domain],
                    origin="lower", cmap="viridis", aspect="equal")
    cbar = fig.colorbar(im, ax=ax, shrink=0.90)
    cbar.set_label("Energia total U(x,y)", fontsize=10)

    fixed_mask = np.ones(len(charges), dtype=bool)
    fixed_mask[mobile_idx] = False
    pos_m = charges[fixed_mask] > 0
    neg_m = charges[fixed_mask] < 0
    fixed_pos = positions[fixed_mask]
    ax.scatter(fixed_pos[pos_m, 0], fixed_pos[pos_m, 1],
               c="red", s=40, zorder=6, edgecolors="white", linewidths=0.8,
               label="q=+1 (fijas)")
    if np.any(neg_m):
        ax.scatter(fixed_pos[neg_m, 0], fixed_pos[neg_m, 1],
                   c="blue", s=40, zorder=6, edgecolors="white", linewidths=0.8,
                   label="q=-1 (fijas)")
    ax.scatter([saved_pos[0]], [saved_pos[1]], marker="*", s=300,
               color="gold", edgecolors="black", linewidths=1.5, zorder=10,
               label=f"Carga movil (q={q_mobile:+.0f})")

    ax.set_xlabel("x", fontsize=12)
    ax.set_ylabel("y", fontsize=12)
    ax.set_title(f"Energia total U(x,y) al mover una carga — {mode_lbl}\n"
                 f"(Carga movil q={q_mobile:+.0f}, "
                 f"{len(charges)-1} cargas fijas en config. final)", fontsize=11)
    ax.legend(fontsize=8, loc="upper right")
    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    _log(path)


def plot_potential_heatmap(result, path):
    """
    Mapa de calor del potencial electrico V(x,y) con curvas equipotenciales.
    Identifica regiones de maximo y minimo potencial, simetrias y singularidades.

    El proyecto pide: construir mapas de calor del potencial electrico V(x,y),
    identificando regiones de maximo y minimo potencial, simetrias y
    singularidades del sistema.
    """
    positions = result["final_positions"]
    charges = result["charges"]
    l_domain = result.get("l_domain", L)
    grid_n = GRID_N
    sim_k = result.get("k_const", K)

    x = np.linspace(-l_domain, l_domain, grid_n)
    y = np.linspace(-l_domain, l_domain, grid_n)
    gx, gy = np.meshgrid(x, y)

    V = electric_potential_grid(positions, charges, gx, gy, k=sim_k)

    v_data = V[np.isfinite(V)]
    v_min_real = float(np.nanmin(v_data))
    v_max_real = float(np.nanmax(v_data))

    if v_min_real >= 0:
        vmin_map, vmax_map = v_min_real, v_max_real
    elif v_max_real <= 0:
        vmin_map, vmax_map = v_min_real, v_max_real
    else:
        p96 = float(np.percentile(np.abs(v_data), 96))
        vmin_map, vmax_map = -p96, p96

    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(V, extent=[-l_domain, l_domain, -l_domain, l_domain],
                    origin="lower", cmap="RdBu_r", vmin=vmin_map, vmax=vmax_map,
                    aspect="equal")

    levels = np.linspace(vmin_map, vmax_map, 17)
    cs = ax.contour(gx, gy, np.clip(V, vmin_map, vmax_map), levels=levels,
                     colors="black", linewidths=0.6, alpha=0.8)
    ax.clabel(cs, inline=True, fontsize=7, fmt="%.1f V")

    pos_m = charges > 0
    neg_m = charges < 0
    ax.scatter(positions[pos_m, 0], positions[pos_m, 1],
               c="red", s=50, zorder=6, edgecolors="white", linewidths=1,
               label="q=+1")
    if np.any(neg_m):
        ax.scatter(positions[neg_m, 0], positions[neg_m, 1],
                   c="blue", s=50, zorder=6, edgecolors="white", linewidths=1,
                   label="q=-1")

    V_flat = V.ravel()
    v_max = float(np.nanmax(V_flat))
    v_min = float(np.nanmin(V_flat))
    idx_max = np.unravel_index(np.nanargmax(V_flat), V.shape)
    idx_min = np.unravel_index(np.nanargmin(V_flat), V.shape)
    x_vmax, y_vmax = x[idx_max[1]], y[idx_max[0]]
    x_vmin, y_vmin = x[idx_min[1]], y[idx_min[0]]

    ax.scatter([x_vmax], [y_vmax], marker="v", s=120, color="darkred",
               edgecolors="white", linewidths=1.2, zorder=11,
               label=f"V_max={v_max:+.2f} V")
    ax.scatter([x_vmin], [y_vmin], marker="^", s=120, color="darkblue",
               edgecolors="white", linewidths=1.2, zorder=11,
               label=f"V_min={v_min:+.2f} V")

    mode_lbl = "Cargas positivas" if result["mode"] == "positive" else "Cargas mixtas"
    ax.set_title(f"Potencial electrico V(x,y) — {mode_lbl}\n"
                 f"(lineas negras = superficies equipotenciales)\n"
                 f"V_max={v_max:+.2f} V en ({x_vmax:.1f},{y_vmax:.1f}) | "
                 f"V_min={v_min:+.2f} V en ({x_vmin:.1f},{y_vmin:.1f})",
                 fontsize=11)
    cbar = fig.colorbar(im, ax=ax, shrink=0.92)
    cbar.set_label("Potencial V(x,y) [V]", fontsize=10)
    ax.set_xlabel("x")
    ax.set_ylabel("y")

    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys(), fontsize=8, loc="upper right")

    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    _log(path)


def plot_electric_field(result, path):
    """
    Campo electrico E(x,y): mapa de calor de |E| + vectores (quiver) +
    lineas de campo (streamlines).

    El proyecto pide: representar el campo mediante vectores que indiquen
    direccion y magnitud, y/o representar la magnitud |E| mediante un
    mapa de calor. Se recomienda superponer con las posiciones de las cargas.
    NOTA: Solo para la configuracion final.
    """
    positions = result["final_positions"]
    charges = result["charges"]
    l_domain = result.get("l_domain", L)
    grid_n = GRID_N
    sim_k = result.get("k_const", K)

    xf = np.linspace(-l_domain, l_domain, grid_n)
    yf = np.linspace(-l_domain, l_domain, grid_n)
    gxf, gyf = np.meshgrid(xf, yf)
    Exf, Eyf = electric_field_grid(positions, charges, gxf, gyf, k=sim_k)
    E_magf = np.sqrt(Exf**2 + Eyf**2)

    n_arr = 22
    xa = np.linspace(-l_domain, l_domain, n_arr)
    ya = np.linspace(-l_domain, l_domain, n_arr)
    gxa, gya = np.meshgrid(xa, ya)
    Exa, Eya = electric_field_grid(positions, charges, gxa, gya, k=sim_k)
    E_mag_a = np.sqrt(Exa**2 + Eya**2)
    safe = np.where(E_mag_a > 0, E_mag_a, 1.0)
    Exa_n = Exa / safe
    Eya_n = Eya / safe

    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(np.log1p(E_magf),
                    extent=[-l_domain, l_domain, -l_domain, l_domain],
                    origin="lower", cmap="hot_r", aspect="equal", alpha=0.75)
    ax.quiver(gxa, gya, Exa_n, Eya_n, E_mag_a, cmap="plasma",
              scale=38, width=0.003, alpha=0.85, pivot="mid")
    ax.streamplot(xf, yf, Exf, Eyf, density=1.2, color="cyan",
                   linewidth=0.6, arrowsize=0.7)

    pos_m = charges > 0
    neg_m = charges < 0
    ax.scatter(positions[pos_m, 0], positions[pos_m, 1],
               c="red", s=55, zorder=8, edgecolors="white", linewidths=1,
               label="q=+1")
    if np.any(neg_m):
        ax.scatter(positions[neg_m, 0], positions[neg_m, 1],
                   c="blue", s=55, zorder=8, edgecolors="white", linewidths=1,
                   label="q=-1")

    cbar = fig.colorbar(im, ax=ax, shrink=0.92)
    cbar.set_label("log(1 + |E|) [N/C]", fontsize=10)
    mode_lbl = "Cargas positivas" if result["mode"] == "positive" else "Cargas mixtas"
    ax.set_title(f"Campo electrico E(x,y) — {mode_lbl}\n"
                 f"(cyan: lineas de campo, flechas: direccion y magnitud)",
                 fontsize=11)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    if np.any(neg_m):
        ax.legend(fontsize=8, loc="upper right")
    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    _log(path)


def create_animation(result, path, max_frames=ANIM_FRAMES):
    """GIF que muestra la evolucion de la configuracion al minimizar U,
    con malla de coordenadas y trazabilidad al CSV."""
    hist = result["hist_positions"]
    charges = result["charges"]
    energies = result["hist_energy"]
    iters_list = result["hist_iters"]
    l_domain = result["l_domain"]

    n_total = len(hist)
    n_frames = min(max_frames, n_total)
    indices = np.linspace(0, n_total - 1, n_frames, dtype=int)
    pos_m = charges > 0
    neg_m = charges < 0

    major_ticks = np.arange(-l_domain, l_domain + 0.1, 2)
    minor_ticks = np.arange(-l_domain, l_domain + 0.1, 0.5)

    fig, ax = plt.subplots(figsize=(8, 8.5))
    fig.subplots_adjust(bottom=0.06)

    def update(frame_i):
        ax.clear()
        idx = indices[frame_i]
        positions = hist[idx]
        U = energies[idx]
        it = iters_list[idx]
        csv_row = idx + 2
        mode_lbl = "positivas" if result["mode"] == "positive" else "mixtas"

        moved_idx = None
        if frame_i > 0:
            prev_idx = indices[frame_i - 1]
            diff = np.linalg.norm(positions - hist[prev_idx], axis=1)
            moved_idx = int(np.argmax(diff))

        ax.scatter(positions[pos_m, 0], positions[pos_m, 1],
                   c="red", s=55, zorder=5, edgecolors="darkred", linewidths=0.5)
        if np.any(neg_m):
            ax.scatter(positions[neg_m, 0], positions[neg_m, 1],
                       c="blue", s=55, zorder=5, edgecolors="darkblue", linewidths=0.5)

        if moved_idx is not None:
            ax.scatter([positions[moved_idx, 0]], [positions[moved_idx, 1]],
                       c="yellow", s=180, zorder=7, edgecolors="black",
                       linewidths=1.5, marker="*")

        ax.set_xlim(-l_domain - 0.5, l_domain + 0.5)
        ax.set_ylim(-l_domain - 0.5, l_domain + 0.5)
        ax.set_aspect("equal")
        ax.set_xticks(major_ticks)
        ax.set_yticks(major_ticks)
        ax.set_xticks(minor_ticks, minor=True)
        ax.set_yticks(minor_ticks, minor=True)
        ax.grid(True, which='major', alpha=0.75, color='black', linewidth=0.7)
        ax.grid(True, which='minor', alpha=0.4, color='gray', linewidth=0.2)
        ax.tick_params(which='major', length=4, labelsize=8)
        ax.tick_params(which='minor', length=2)

        line1 = f"Cargas {mode_lbl}  |  Frame {frame_i+1}/{n_frames}"
        line2 = f"Iter = {it}  |  U = {U:+.3f}  |  CSV fila {csv_row}"
        if moved_idx is not None:
            prev_idx2 = indices[frame_i - 1]
            dU = energies[idx] - energies[prev_idx2]
            q = charges[moved_idx]
            line3 = (f"Carga #{moved_idx+1} (q={q:+.0f}) movida  |  "
                     f"({hist[prev_idx2][moved_idx, 0]:+.2f},"
                     f"{hist[prev_idx2][moved_idx, 1]:+.2f})"
                     f" -> ({positions[moved_idx, 0]:+.2f},"
                     f"{positions[moved_idx, 1]:+.2f})  |  "
                     f"dU = {dU:+.4f}")
            ax.set_title(f"{line1}\n{line2}\n{line3}", fontsize=8)
        else:
            ax.set_title(f"{line1}\n{line2}", fontsize=9)

        ax.set_xlabel("x")
        ax.set_ylabel("y")

    anim = FuncAnimation(fig, update, frames=n_frames, interval=60)
    writer = PillowWriter(fps=12)
    anim.save(path, writer=writer, dpi=90)
    plt.close(fig)
    _log(path)


def create_potential_animation(result, path, max_frames=80, grid_n=80):
    """
    Animacion de la evolucion del potencial electrico V(x,y)
    con malla de coordenadas y trazabilidad al CSV.
    """
    hist_pos = result["hist_positions"]
    charges = result["charges"]
    energies = result["hist_energy"]
    iters_list = result["hist_iters"]
    l_domain = result.get("l_domain", L)
    sim_k = result.get("k_const", K)

    n_total = len(hist_pos)
    n_frames = min(max_frames, n_total)
    indices = np.linspace(0, n_total - 1, n_frames, dtype=int)

    x = np.linspace(-l_domain, l_domain, grid_n)
    y = np.linspace(-l_domain, l_domain, grid_n)
    gx, gy = np.meshgrid(x, y)

    V_frames = []
    v_global_max = -np.inf
    v_global_min = np.inf
    for idx in indices:
        V = electric_potential_grid(hist_pos[idx], charges, gx, gy, k=sim_k)
        V_frames.append(V)
        v_global_max = max(v_global_max, float(np.nanmax(V)))
        v_global_min = min(v_global_min, float(np.nanmin(V)))

    if v_global_min >= 0:
        vmin, vmax = v_global_min, v_global_max
    elif v_global_max <= 0:
        vmin, vmax = v_global_min, v_global_max
    else:
        v_abs_max = max(abs(v_global_max), abs(v_global_min))
        vmin, vmax = -v_abs_max, v_abs_max

    major_ticks = np.arange(-l_domain, l_domain + 0.1, 2)
    minor_ticks = np.arange(-l_domain, l_domain + 0.1, 0.5)

    fig, ax = plt.subplots(figsize=(8, 8))
    pos_m = charges > 0
    neg_m = charges < 0

    def update(frame_i):
        ax.clear()
        idx = indices[frame_i]
        V = V_frames[frame_i]
        positions = hist_pos[idx]
        U = energies[idx]
        it = iters_list[idx]
        csv_row = idx + 2
        ax.imshow(V, extent=[-l_domain, l_domain, -l_domain, l_domain],
                  origin="lower", cmap="RdBu_r", vmin=vmin, vmax=vmax,
                  aspect="equal")
        ax.scatter(positions[pos_m, 0], positions[pos_m, 1],
                   c="red", s=55, zorder=5, edgecolors="white", linewidths=0.5)
        if np.any(neg_m):
            ax.scatter(positions[neg_m, 0], positions[neg_m, 1],
                       c="blue", s=55, zorder=5, edgecolors="white", linewidths=0.5)
        ax.set_xlim(-l_domain - 0.5, l_domain + 0.5)
        ax.set_ylim(-l_domain - 0.5, l_domain + 0.5)
        ax.set_xticks(major_ticks)
        ax.set_yticks(major_ticks)
        ax.set_xticks(minor_ticks, minor=True)
        ax.set_yticks(minor_ticks, minor=True)
        ax.grid(True, which='major', alpha=0.65, color='white', linewidth=0.7)
        ax.grid(True, which='minor', alpha=0.3, color='white', linewidth=0.2)
        ax.tick_params(which='major', length=4, labelsize=8)
        ax.tick_params(which='minor', length=2)
        mode_lbl = "positivas" if result["mode"] == "positive" else "mixtas"
        ax.set_title(f"V(x,y) — cargas {mode_lbl}\n"
                     f"Frame {frame_i+1}/{n_frames}  |  "
                     f"Iter = {it}  |  U = {U:+.3f}  |  "
                     f"CSV fila {csv_row}", fontsize=9)
        ax.set_xlabel("x")
        ax.set_ylabel("y")

    anim = FuncAnimation(fig, update, frames=n_frames, interval=80)
    writer = PillowWriter(fps=10)
    anim.save(path, writer=writer, dpi=90)
    plt.close(fig)
    _log(path)


def extract_gif_frames(gif_path, output_dir, digits=3):
    """Extrae frames individuales de un GIF para el paquete animate de LaTeX."""
    from PIL import Image as PILImage
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with PILImage.open(gif_path) as img:
        n_frames = getattr(img, 'n_frames', 1)
        for i in range(n_frames):
            img.seek(i)
            frame = img.convert('RGB')
            frame.save(output_dir / f"frame_{i:0{digits}d}.png")
    print(f"   {output_dir.name}/ ({n_frames} frames para animate)")


def save_data_to_csv(result, path):
    """
    Guarda: numero de iteracion, energia total y posiciones (xi, yi)
    de las cargas en cada configuracion aceptada.
    """
    import csv
    with open(path, mode="w", newline="") as f:
        writer = csv.writer(f)
        header = ["Iteracion", "Energia"]
        for i in range(len(result["charges"])):
            header.extend([f"x{i+1}", f"y{i+1}"])
        writer.writerow(header)
        iters = result["hist_iters"]
        energies = result["hist_energy"]
        positions = result["hist_positions"]
        for it, u, pos in zip(iters, energies, positions):
            row = [it, f"{u:.6f}"]
            for p in pos:
                row.extend([f"{p[0]:.6f}", f"{p[1]:.6f}"])
            writer.writerow(row)
    _log(path)


# ══════════════════════════════════════════════════════════════════════════════
# COMPARACION DE DIFERENTES CONFIGURACIONES INICIALES
# ══════════════════════════════════════════════════════════════════════════════

def plot_energy_histogram_comparison(results, path):
    """
    Comparar histogramas de energia U_t en escala log-log con barras reales
    para multiples configuraciones iniciales.
    """
    mode_lbl = "positivas" if results[0]["mode"] == "positive" else "mixtas"
    colors = plt.cm.tab10(np.linspace(0, 1, len(results)))
    
    # Determinar variable X logaritmica
    all_energies = np.concatenate([r["hist_energy"] for r in results])
    all_positive = np.all(all_energies > 0)
    x_sign = 1 if all_positive else -1
    x_data_all = all_energies if all_positive else -all_energies
    x_min = float(np.min(x_data_all[x_data_all > 0]))
    x_max = float(np.max(x_data_all))
    n_bins = 30
    bins = np.logspace(np.log10(x_min * 0.97), np.log10(x_max * 1.01), n_bins + 1)
    bin_centers = np.sqrt(bins[:-1] * bins[1:])
    bin_widths = bins[1:] - bins[:-1]
    
    x_label = "U_t" if all_positive else "-U_t  (U_t < 0)"
    
    fig, axes = plt.subplots(1, 2, figsize=(19, 7))

    bar_w = bin_widths / len(results) * 0.85
    
    ax = axes[0]
    for i, res in enumerate(results):
        xd = res["hist_energy"] if all_positive else -res["hist_energy"]
        counts, _ = np.histogram(xd, bins=bins)
        mask = counts > 0
        offset = (i - (len(results) - 1) / 2) * bar_w[mask] * 0.3
        ax.bar(bin_centers[mask] + offset, counts[mask], width=bar_w[mask],
               color=colors[i], edgecolor=colors[i], linewidth=0.3, alpha=0.55,
               label=f"seed={res['seed']} (mu={np.mean(res['hist_energy']):+.1f})")
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_ylim(0.4, np.max([np.histogram(r["hist_energy"] if all_positive else -r["hist_energy"], bins=bins)[0].max() for r in results]) * 2.5)
    ax.set_xlabel(x_label + " (escala log)")
    ax.set_ylabel("Frecuencia (escala log)")
    ax.set_title(f"Comparacion de histogramas (log-log) — cargas {mode_lbl}\n"
                 f"({len(results)} configuraciones iniciales)")
    ax.legend(fontsize=7.5, ncol=2)
    ax.grid(True, alpha=0.3, which='both', axis='y')

    ax2 = axes[1]
    for i, res in enumerate(results):
        xd = res["hist_energy"] if all_positive else -res["hist_energy"]
        counts, _ = np.histogram(xd, bins=bins, density=True)
        mask = counts > 0
        offset = (i - (len(results) - 1) / 2) * bar_w[mask] * 0.3
        ax2.bar(bin_centers[mask] + offset, counts[mask], width=bar_w[mask],
                color=colors[i], edgecolor=colors[i], linewidth=0.3, alpha=0.55,
                label=f"seed={res['seed']}")
    ax2.set_xscale('log')
    ax2.set_yscale('log')
    ax2.set_xlabel(x_label + " (escala log)")
    ax2.set_ylabel("Densidad de probabilidad (escala log)")
    ax2.set_title(f"Densidades normalizadas (log-log) — cargas {mode_lbl}")
    ax2.legend(fontsize=7.5, ncol=2)
    ax2.grid(True, alpha=0.3, which='both', axis='y')

    fig.suptitle("Como afectan las condiciones iniciales la distribucion de energias?",
                  fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    _log(path)


def plot_multi_evolution_comparison(results, path):
    """Evolucion U(t) para multiples semillas (sensibilidad a condiciones iniciales)."""
    fig, ax = plt.subplots(figsize=(12, 6))
    colors = plt.cm.tab10(np.linspace(0, 1, len(results)))
    for i, res in enumerate(results):
        ax.plot(res["hist_iters"], res["hist_energy"], color=colors[i],
                linewidth=1.3, alpha=0.85,
                label=f"seed={res['seed']} | U_f={res['hist_energy'][-1]:+.2f}")
    mode_lbl = "positivas" if results[0]["mode"] == "positive" else "mixtas"
    ax.set_xlabel("Iteracion aceptada", fontsize=12)
    ax.set_ylabel("Energia U(t)", fontsize=12)
    ax.set_title(f"Comparacion de simulaciones — cargas {mode_lbl}\n"
                 f"(sensibilidad a condiciones iniciales)", fontsize=12)
    ax.legend(fontsize=8, ncol=3)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    _log(path)





# ══════════════════════════════════════════════════════════════════════════════
# CORTE DEL POTENCIAL EN FUNCION DE LA DISTANCIA
# ══════════════════════════════════════════════════════════════════════════════

def plot_potential_cross_section(result, path):
    """
    Corte del potencial V a lo largo de los ejes x e y.
    
    Muestra el comportamiento de V en funcion de la distancia, revelando
    el decaimiento 1/r y las singularidades en las posiciones de las cargas.
    
    Panel superior: V(x, y=0) — corte horizontal
    Panel inferior: V(y, x=0) — corte vertical
    Los picos corresponden a cargas cercanas al eje de corte.
    """
    positions = result["final_positions"]
    charges = result["charges"]
    l_domain = result.get("l_domain", L)
    sim_k = result.get("k_const", K)
    mode_lbl = "positivas" if result["mode"] == "positive" else "mixtas"
    
    n_pts = 1000
    x_vals = np.linspace(-l_domain, l_domain, n_pts)
    y_vals = np.linspace(-l_domain, l_domain, n_pts)
    
    # Corte horizontal: V(x, y=0)
    V_x = np.zeros(n_pts)
    for i, xi in enumerate(x_vals):
        r = np.sqrt((positions[:, 0] - xi)**2 + (positions[:, 1] - 0)**2)
        r = np.maximum(r, 0.35)
        V_x[i] = sim_k * np.sum(charges / r)
    
    # Corte vertical: V(y, x=0)
    V_y = np.zeros(n_pts)
    for i, yi in enumerate(y_vals):
        r = np.sqrt((positions[:, 0] - 0)**2 + (positions[:, 1] - yi)**2)
        r = np.maximum(r, 0.35)
        V_y[i] = sim_k * np.sum(charges / r)
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
    
    # ---- Panel 1: V(x, y=0) ----
    colors_v = ['darkred' if q > 0 else 'darkblue' for q in charges]
    
    # Marcar posiciones de cargas cercanas al eje y=0
    near_y = np.abs(positions[:, 1]) < 1.0  # cargas cerca de y=0
    for xi, qi, ci in zip(positions[near_y, 0], charges[near_y], 
                           np.array(colors_v)[near_y]):
        ax1.axvline(xi, color=ci, linestyle=':', linewidth=1.2, alpha=0.7,
                    label=f"q={qi:+.0f} en x≈{xi:.1f}")
    
    ax1.plot(x_vals, V_x, 'darkgreen', linewidth=2)
    ax1.axhline(0, color='gray', linewidth=0.5, linestyle='-', alpha=0.5)
    
    # Destacar picos
    peak_indices = []
    for i in range(1, n_pts - 1):
        if abs(V_x[i]) > abs(V_x[i-1]) and abs(V_x[i]) > abs(V_x[i+1]) and abs(V_x[i]) > np.std(V_x) * 3:
            peak_indices.append(i)
    for pi in peak_indices[:10]:
        ax1.scatter(x_vals[pi], V_x[pi], c='red', s=60, zorder=10,
                    marker='v', edgecolors='black', linewidths=0.5)
    
    ax1.set_xlabel("x (y = 0)")
    ax1.set_ylabel("Potencial V [V]")
    ax1.set_title(f"Corte horizontal del potencial: V(x, y=0) — {mode_lbl}\n"
                  f"(lineas punteadas = cargas cercanas al eje y=0)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8, loc='upper right')
    
    # ---- Panel 2: V(y, x=0) ----
    near_x = np.abs(positions[:, 0]) < 1.0
    for yi, qi, ci in zip(positions[near_x, 1], charges[near_x],
                           np.array(colors_v)[near_x]):
        ax2.axvline(yi, color=ci, linestyle=':', linewidth=1.2, alpha=0.7,
                    label=f"q={qi:+.0f} en y≈{yi:.1f}")
    
    ax2.plot(y_vals, V_y, 'darkgreen', linewidth=2)
    ax2.axhline(0, color='gray', linewidth=0.5, linestyle='-', alpha=0.5)
    
    peak_indices_y = []
    for i in range(1, n_pts - 1):
        if abs(V_y[i]) > abs(V_y[i-1]) and abs(V_y[i]) > abs(V_y[i+1]) and abs(V_y[i]) > np.std(V_y) * 3:
            peak_indices_y.append(i)
    for pi in peak_indices_y[:10]:
        ax2.scatter(y_vals[pi], V_y[pi], c='red', s=60, zorder=10,
                    marker='v', edgecolors='black', linewidths=0.5)
    
    ax2.set_xlabel("y (x = 0)")
    ax2.set_ylabel("Potencial V [V]")
    ax2.set_title(f"Corte vertical del potencial: V(y, x=0) — {mode_lbl}\n"
                  f"(lineas punteadas = cargas cercanas al eje x=0)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8, loc='upper right')
    
    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    _log(path)


# ══════════════════════════════════════════════════════════════════════════════
# CUADERNO DE MOVIMIENTOS (cuadricula tipo cuaderno de laboratorio)
# ══════════════════════════════════════════════════════════════════════════════

def plot_movement_notebook(result, path, max_rows=45):
    """
    Cuadricula tipo cuaderno que muestra cada movimiento aceptado con
    valores exactos (3 decimales): numero de movimiento, iteracion,
    carga movida, posiciones antes/despues, delta U y energia total.
    """
    mode_lbl = "positivas" if result["mode"] == "positive" else "mixtas"
    energies = result["hist_energy"]
    positions_list = result["hist_positions"]
    iters_list = result["hist_iters"]
    n_moves = min(max_rows, len(energies))
    
    # Determinar que carga se movio entre configuraciones consecutivas
    move_info = []
    for k in range(1, n_moves):
        pos_old = positions_list[k-1]
        pos_new = positions_list[k]
        diff = np.linalg.norm(pos_new - pos_old, axis=1)
        moved_idx = int(np.argmax(diff))
        move_info.append((
            k,                           # # movimiento
            iters_list[k],               # iteracion real
            moved_idx + 1,               # indice de carga (1-based)
            pos_old[moved_idx, 0],       # x_antes
            pos_old[moved_idx, 1],       # y_antes
            pos_new[moved_idx, 0],       # x_despues
            pos_new[moved_idx, 1],       # y_despues
            energies[k] - energies[k-1], # delta_U
            energies[k],                 # U_total
        ))
    
    # Construir tabla
    n_cols = 9
    col_labels = ["#", "Iter", "Carga", "x_antes", "y_antes",
                  "x_desp", "y_desp", "ΔU", "U_total"]
    
    cell_text = []
    for row in move_info:
        cell_text.append([
            f"{row[0]}",
            f"{row[1]}",
            f"{row[2]}",
            f"{row[3]:+.3f}",
            f"{row[4]:+.3f}",
            f"{row[5]:+.3f}",
            f"{row[6]:+.3f}",
            f"{row[7]:+.4f}",
            f"{row[8]:+.4f}",
        ])
    
    n_rows = len(cell_text) + 1
    row_height = 0.35
    fig, ax = plt.subplots(figsize=(18, row_height * n_rows + 2))
    ax.axis('off')
    
    # Colores: filas alternadas estilo cuaderno
    header_color = '#1a1a2e'
    alt_color_1 = '#ffffff'
    alt_color_2 = '#f0f0f5'
    check_green = '#e8f5e9'
    
    cell_colors = []
    for i in range(len(cell_text)):
        if i % 2 == 0:
            row_color = [alt_color_1] * n_cols
        else:
            row_color = [alt_color_2] * n_cols
        cell_colors.append(row_color)
    
    the_table = ax.table(
        cellText=cell_text,
        colLabels=col_labels,
        colColours=[header_color] * n_cols,
        cellColours=cell_colors,
        cellLoc='center',
        loc='center',
    )
    
    the_table.auto_set_font_size(False)
    the_table.set_fontsize(9)
    the_table.scale(1.0, 1.55)
    
    # Estilo del header
    for j in range(n_cols):
        the_table[0, j].set_text_props(color='white', fontweight='bold', fontsize=10)
        the_table[0, j].set_facecolor(header_color)
    
    # Lineas de cuadricula visibles
    for key, cell in the_table.get_celld().items():
        cell.set_edgecolor('#cccccc')
        cell.set_linewidth(0.4)
    
    E0 = energies[0]
    Ef = energies[-1]
    ax.set_title(f"Cuaderno de movimientos — Cargas {mode_lbl}\n"
                 f"U_0 = {E0:+.4f}  →  U_f = {Ef:+.4f}  |  "
                 f"Movimientos mostrados: {len(move_info)} de {len(energies)-1}",
                 fontsize=14, fontweight='bold', pad=25)
    
    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor='white')
    plt.close(fig)
    _log(path)


# ══════════════════════════════════════════════════════════════════════════════
# ANALISIS (respuestas a las preguntas del proyecto)
# ══════════════════════════════════════════════════════════════════════════════

def print_analysis(result):
    """Imprime el analisis cuantitativo y respuestas a las preguntas del proyecto."""
    E0 = result["hist_energy"][0]
    Ef = result["hist_energy"][-1]
    mode = result["mode"]
    n_cargas = len(result["charges"])
    n_pos = int(np.sum(result["charges"] > 0))
    n_neg = int(np.sum(result["charges"] < 0))
    l_domain = result["l_domain"]
    energies = result["hist_energy"]

    e_mean = float(np.mean(energies))
    e_std = float(np.std(energies))
    e_median = float(np.median(energies))
    e_skew = float(np.mean((energies - e_mean)**3) / e_std**3) if e_std > 0 else 0

    positions = result["final_positions"]
    charges = result["charges"]

    sep = "=" * 62

    print(f"\n{sep}")
    print("  ANALISIS DEL PROYECTO")
    print(sep)
    print(f"  Modo:             {mode}")
    print(f"  Cargas:           {n_cargas} (+: {n_pos}, -: {n_neg})")
    print(f"  Dominio:           [-{l_domain}, {l_domain}] x [-{l_domain}, {l_domain}]")
    print(f"  Energia inicial:  U_0 = {E0:+.4f}")
    print(f"  Energia final:    U_f = {Ef:+.4f}")
    delta_U = Ef - E0
    if E0 > 0 and Ef > 0:
        print(f"  Reduccion:        {abs(delta_U) / abs(E0) * 100:.1f}% "
              f"(de {E0:+.2f} a {Ef:+.2f})")
    elif E0 < 0 and Ef < 0:
        factor = abs(Ef) / abs(E0) if abs(E0) > 1e-10 else float('inf')
        print(f"  Cambio:           U paso de {E0:+.2f} a {Ef:+.2f} "
              f"({factor:.1f}x mas negativa)")
    else:
        print(f"  Cambio:           de {E0:+.4f} a {Ef:+.4f} "
              f"(cambio de signo)")
    print(f"  Movs. aceptados:  {result['accepted']:,}")

    # Pregunta 1: Distribucion de energias
    print(f"\n  PREGUNTA: Como es la distribucion de energias U_t?")
    print(f"  Media de U_t   = {e_mean:+.4f}")
    print(f"  Mediana        = {e_median:+.4f}")
    print(f"  Desv. estandar = {e_std:.4f}")
    print(f"  Asimetria      = {e_skew:.2f}")
    if e_skew < -0.5:
        print(f"  -> Distribucion SESGADA A LA IZQUIERDA (cola hacia energias bajas).")
        print(f"     El sistema pasa mas tiempo en estados de baja energia (cerca del minimo)")
        print(f"     porque el algoritmo solo acepta movimientos que reducen U.")
    elif e_skew > 0.5:
        print(f"  -> Distribucion SESGADA A LA DERECHA (cola hacia energias altas).")
        print(f"     El sistema visita mas estados de alta energia al inicio.")
    else:
        print(f"  -> Distribucion aproximadamente simetrica.")

    # Pregunta 2: Campo electrico - direccion y signo
    print(f"\n  PREGUNTA: Como se relaciona la direccion del campo con el signo?")
    print(f"  E(r) = k * Sum_i qi * (r - ri) / |r - ri|^3")
    if mode == "mixed":
        print(f"  Con cargas + y -, el campo E nace en las cargas + (fuentes)")
        print(f"  y muere en las cargas - (sumideros). Esto se observa en las")
        print(f"  streamlines del campo que van de rojo (+) a azul (-).")
    else:
        print(f"  Con solo cargas +, el campo E apunta radialmente hacia afuera")
        print(f"  de cada carga (son fuentes).")

    # Pregunta 3: Region donde el campo es mas intenso
    print(f"\n  PREGUNTA: En que regiones el campo es mas intenso? Por que?")
    print(f"  El campo es mas intenso cerca de las cargas puntuales (|E| ~ 1/r^2).")
    if mode == "mixed":
        print(f"  En modo mixto, |E| es maximo ENTRE pares de cargas opuestas")
        print(f"  adyacentes, donde los campos de ambas cargas se suman constructivamente.")
    else:
        print(f"  En modo positivo, |E| es maximo en las inmediaciones de cada carga,")
        print(f"  donde el campo sale radialmente.")

    # Pregunta 4: Como refleja el campo la configuracion final
    print(f"\n  PREGUNTA: Como refleja el campo electrico la configuracion final?")
    if mode == "positive":
        print(f"  Las cargas positivas se distribuyen uniformemente (red de Wigner).")
        print(f"  El campo sale radialmente de cada carga y es debil entre cargas.")
        print(f"  La configuracion simetrica del campo refleja la distribucion uniforme.")
    else:
        print(f"  Las cargas forman dipolos (+-) y cadenas alternadas (+-+-).")
        print(f"  El campo es dipolar entre cada par, con lineas que van de + a -.")
        print(f"  La estructura de dipolos se refleja en el campo: intenso entre")
        print(f"  cargas opuestas (estructura de dipolo) y debil lejos de los pares.")
    print(f"{sep}\n")


# ══════════════════════════════════════════════════════════════════════════════
# UTILIDADES
# ══════════════════════════════════════════════════════════════════════════════

def _log(path):
    name = path.name if hasattr(path, 'name') else str(path)
    print(f"   {name}")


# ══════════════════════════════════════════════════════════════════════════════
# EJECUCION PRINCIPAL
# ══════════════════════════════════════════════════════════════════════════════

def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    print("=" * 62)
    print("  Simulacion de Cargas Electricas — Proyecto Fisica III")
    print("  Algoritmo: Monte Carlo (mover carga aleatoria, aceptar si dU < 0)")
    print("=" * 62)
    print(f"\nParametros: N={N} cargas | delta={DELTA} | L={L}"
          f" | max_iter={MAX_ITER:,}\n")

    # ── ETAPA 1: Cargas positivas (+1) ──────────────────────────────
    print("-" * 62)
    print("ETAPA 1 — Cargas positivas (qi = +1)")
    print("-" * 62)
    res_pos = run_simulation("positive", seed=42)
    print("\nGenerando graficas...")
    plot_initial_final(res_pos,          OUTPUT_DIR / "pos_01_inicial_final.png")
    plot_energy_evolution(res_pos,       OUTPUT_DIR / "pos_02_energia.png")
    plot_energy_histogram(res_pos,       OUTPUT_DIR / "pos_03_energia_hist.png")
    plot_energy_vs_distance(res_pos,     OUTPUT_DIR / "pos_04_energia_vs_dist.png")
    plot_potential_heatmap(res_pos,      OUTPUT_DIR / "pos_05_potencial.png")
    plot_potential_cross_section(res_pos, OUTPUT_DIR / "pos_11_potencial_corte.png")
    plot_electric_field(res_pos,         OUTPUT_DIR / "pos_06_campo.png")
    plot_mobile_charge_heatmap(res_pos,  OUTPUT_DIR / "pos_07_carga_movil.png")
    save_data_to_csv(res_pos,            OUTPUT_DIR / "pos_08_datos.csv")
    plot_movement_notebook(res_pos,      OUTPUT_DIR / "pos_12_cuaderno_movimientos.png")
    create_animation(res_pos,            OUTPUT_DIR / "pos_09_animacion.gif")
    extract_gif_frames(OUTPUT_DIR / "pos_09_animacion.gif", OUTPUT_DIR / "pos_09_animacion")
    create_potential_animation(res_pos,  OUTPUT_DIR / "pos_10_potencial_anim.gif")
    extract_gif_frames(OUTPUT_DIR / "pos_10_potencial_anim.gif", OUTPUT_DIR / "pos_10_potencial_anim")
    print_analysis(res_pos)

    # ── ETAPA 2: Cargas mixtas (+1 y -1) ─────────────────────────────
    print("-" * 62)
    print("ETAPA 2 — Cargas mixtas (qi = +/-1)")
    print("-" * 62)
    res_mix = run_simulation("mixed", seed=42)
    print("\nGenerando graficas...")
    plot_initial_final(res_mix,          OUTPUT_DIR / "mix_01_inicial_final.png")
    plot_energy_evolution(res_mix,       OUTPUT_DIR / "mix_02_energia.png")
    plot_energy_histogram(res_mix,       OUTPUT_DIR / "mix_03_energia_hist.png")
    plot_energy_vs_distance(res_mix,     OUTPUT_DIR / "mix_04_energia_vs_dist.png")
    plot_potential_heatmap(res_mix,      OUTPUT_DIR / "mix_05_potencial.png")
    plot_potential_cross_section(res_mix, OUTPUT_DIR / "mix_11_potencial_corte.png")
    plot_electric_field(res_mix,         OUTPUT_DIR / "mix_06_campo.png")
    plot_mobile_charge_heatmap(res_mix,  OUTPUT_DIR / "mix_07_carga_movil.png")
    save_data_to_csv(res_mix,            OUTPUT_DIR / "mix_08_datos.csv")
    plot_movement_notebook(res_mix,      OUTPUT_DIR / "mix_12_cuaderno_movimientos.png")
    create_animation(res_mix,            OUTPUT_DIR / "mix_09_animacion.gif")
    extract_gif_frames(OUTPUT_DIR / "mix_09_animacion.gif", OUTPUT_DIR / "mix_09_animacion")
    create_potential_animation(res_mix,  OUTPUT_DIR / "mix_10_potencial_anim.gif")
    extract_gif_frames(OUTPUT_DIR / "mix_10_potencial_anim.gif", OUTPUT_DIR / "mix_10_potencial_anim")
    print_analysis(res_mix)

    # ── ETAPA 3: Comparacion de diferentes condiciones iniciales ──────
    print("-" * 62)
    print("ETAPA 3 — Comparacion de condiciones iniciales (5 semillas)")
    print("-" * 62)
    seeds = [42, 137, 256, 512, 1024]
    multi_pos = []
    multi_mix = []
    for i, s in enumerate(seeds):
        print(f"  seed={s} ({i+1}/{len(seeds)})...")
        rp = run_simulation("positive", seed=s, verbose=False)
        rm = run_simulation("mixed", seed=s, verbose=False)
        multi_pos.append(rp)
        multi_mix.append(rm)
        print(f"    pos U_f={rp['hist_energy'][-1]:+.3f} | "
              f"mix U_f={rm['hist_energy'][-1]:+.3f}")

    print("\nGenerando graficas de comparacion...")
    plot_multi_evolution_comparison(multi_pos, OUTPUT_DIR / "comp_01_evolucion_pos.png")
    plot_multi_evolution_comparison(multi_mix, OUTPUT_DIR / "comp_01_evolucion_mix.png")
    plot_energy_histogram_comparison(multi_pos, OUTPUT_DIR / "comp_02_hist_pos.png")
    plot_energy_histogram_comparison(multi_mix, OUTPUT_DIR / "comp_02_hist_mix.png")
    print("\n" + "=" * 62)
    print("  SIMULACION COMPLETADA")
    print("=" * 62)
    print(f"  Resultados en: {OUTPUT_DIR.resolve()}\n")
    for f in sorted(OUTPUT_DIR.iterdir()):
        if f.is_file():
            size_kb = f.stat().st_size / 1024
            print(f"    {f.name:<50} {size_kb:>6.1f} KB")
    print()


if __name__ == "__main__":
    main()