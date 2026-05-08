#!/usr/bin/env python3
"""
Simulación de Cargas Eléctricas y Minimización de Energía
Proyecto de Electricidad y Magnetismo
Universidad Cooperativa de Colombia — Ingeniería de Software
Docente: M.Sc. Alejandro Molina

Fórmulas físicas implementadas (del material del curso):
    U     = k · Σ(i<j) qi·qj / |ri − rj|          (energía total)
    V(r)  = k · Σi qi / |r − ri|                   (potencial eléctrico)
    E⃗(r)  = k · Σi qi · (r − ri) / |r − ri|³      (campo eléctrico)
"""

import sys
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")                           # headless — compatible con Mac sin display
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.animation import FuncAnimation, PillowWriter
from pathlib import Path

# ══════════════════════════════════════════════════════════════════════════════
# PARÁMETROS DE CONTROL
# ══════════════════════════════════════════════════════════════════════
K          = 1.0      # Constante de Coulomb normalizada
N          = 50       # Número de cargas
L          = 10.0     # Dominio: [−L, L] × [−L, L]
DELTA      = 0.5      # Desplazamiento máximo por paso
MAX_ITER   = 60_000   # Iteraciones máximas
GRID_N     = 220      # Resolución de grilla para mapas de campo/potencial
ANIM_FRAMES = 180     # Frames máximos en la animación GIF

# Parámetros de Early Stopping
EARLY_STOPPING_TOLERANCE = 1e-6  # Umbral de cambio en energía para considerar convergencia
EARLY_STOPPING_PATIENT = 500    # Número de iteraciones sin cambio significativo para detener

OUTPUT_DIR = Path("outputs")


# ══════════════════════════════════════════════════════════════════════════════
# FÍSICA
# ══════════════════════════════════════════════════════════════════════════════

def total_energy(positions: np.ndarray, charges: np.ndarray) -> float:
    """
    U = k · Σ(i<j) qi·qj / |ri − rj|

    Implementación vectorizada O(N²) para el cálculo inicial.
    """
    diff = positions[:, np.newaxis, :] - positions[np.newaxis, :, :]  # (N,N,2)
    dist = np.sqrt((diff ** 2).sum(axis=-1))                           # (N,N)
    np.fill_diagonal(dist, np.inf)                                     # evitar auto-interacción

    n_cargas = len(charges)
    mask    = np.triu(np.ones((n_cargas, n_cargas), dtype=bool), k=1)
    qi_qj   = np.outer(charges, charges)
    return float(K * np.sum(qi_qj[mask] / dist[mask]))


def delta_energy(positions: np.ndarray, charges: np.ndarray,
                 idx: int, new_pos: np.ndarray) -> float:
    """
    Cambio de energía O(N) al mover solo la carga `idx`.

    ΔU = k·qi · Σ(j≠i) qj · (1/r_new_j − 1/r_old_j)
    """
    old_pos = positions[idx]
    # Distancias desde todas las demás cargas
    r_old = np.linalg.norm(positions - old_pos, axis=1)
    r_new = np.linalg.norm(positions - new_pos, axis=1)

    mask       = np.ones(len(charges), dtype=bool)
    mask[idx]  = False

    # Singularidades: si alguna distancia es casi 0 la energía sería +inf → rechazar
    if np.any(r_new[mask] < 1e-6):
        return np.inf

    dU = K * charges[idx] * np.sum(
        charges[mask] * (1.0 / r_new[mask] - 1.0 / r_old[mask])
    )
    return float(dU)


def electric_potential_grid(positions: np.ndarray, charges: np.ndarray,
                             gx: np.ndarray, gy: np.ndarray,
                             reg: float = 0.35) -> np.ndarray:
    """
    V(r) = k · Σi qi / |r − ri|

    Regularizado cerca de cargas (evita singularidad numérica).
    """
    V = np.zeros_like(gx, dtype=float)
    for pos, q in zip(positions, charges):
        r = np.sqrt((gx - pos[0]) ** 2 + (gy - pos[1]) ** 2)
        r = np.maximum(r, reg)
        V += K * q / r
    return V


def electric_field_grid(positions: np.ndarray, charges: np.ndarray,
                         gx: np.ndarray, gy: np.ndarray,
                         reg: float = 0.35):
    """
    E⃗(r) = k · Σi qi · (r − ri) / |r − ri|³

    Retorna (Ex, Ey) en cada punto de la grilla.
    """
    Ex = np.zeros_like(gx, dtype=float)
    Ey = np.zeros_like(gy, dtype=float)
    for pos, q in zip(positions, charges):
        dx = gx - pos[0]
        dy = gy - pos[1]
        r  = np.sqrt(dx ** 2 + dy ** 2)
        r  = np.maximum(r, reg)
        r3 = r ** 3
        Ex += K * q * dx / r3
        Ey += K * q * dy / r3
    return Ex, Ey


# ══════════════════════════════════════════════════════════════════════════════
# SIMULACIÓN
# ══════════════════════════════════════════════════════════════════════════════

def run_simulation(charge_mode: str = "positive",
                   seed: int = 42,
                   max_iter: int = None,
                   delta: float = None,
                   n_cargas: int = None,
                   l_domain: float = None,
                   k_const: float = None,
                   verbose: bool = True,
                   use_early_stopping: bool = True) -> dict:
    """
    Ejecuta una simulación completa minimizando U con early stopping opcional.
    """
    global N, L, DELTA, MAX_ITER, K, EARLY_STOPPING_TOLERANCE, EARLY_STOPPING_PATIENT
    
    sim_max_iter = max_iter if max_iter is not None else MAX_ITER
    sim_delta    = delta if delta is not None else DELTA
    sim_n        = n_cargas if n_cargas is not None else N
    sim_l        = l_domain if l_domain is not None else L
    sim_k        = k_const if k_const is not None else K
    
    _K_original = K
    K = sim_k

    np.random.seed(seed)
    
    if verbose:
        print(f"  [{charge_mode[:8]:<8}] seed={seed} | ", end="", flush=True)

    t0 = time.time()
    
    if charge_mode == "positive":
        charges = np.ones(sim_n)
    elif charge_mode == "mixed":
        charges = np.concatenate([np.ones(sim_n // 2), -np.ones(sim_n - sim_n // 2)])
    else:
        raise ValueError("Modo desconocido. Use 'positive' o 'mixed'.")

    positions = np.random.uniform(-sim_l, sim_l, (sim_n, 2))
    
    U = total_energy(positions, charges) * (sim_k / _K_original)
    

    hist_energy    = [U]
    hist_positions = [positions.copy()]
    hist_iters     = [0]

    accepted = 0
    converged = False
    convergence_iter = sim_max_iter
    
    energy_window = []
    min_energy = U

    for iteration in range(sim_max_iter):
        idx   = np.random.randint(sim_n)
        angle = np.random.uniform(0.0, 2 * np.pi)
        step  = np.random.uniform(0.0, sim_delta)
        new_pos = positions[idx] + step * np.array([np.cos(angle), np.sin(angle)])

        if np.any(np.abs(new_pos) > sim_l):
            continue

        dU = delta_energy(positions, charges, idx, new_pos)

        if dU < -1e-12:
            positions[idx]  = new_pos
            U_new = U + dU
            
            energy_window.append(U_new)
            if len(energy_window) > EARLY_STOPPING_PATIENT:
                energy_window.pop(0)
            
            if use_early_stopping and len(energy_window) == EARLY_STOPPING_PATIENT:
                current_range = max(energy_window) - min(energy_window)
                if current_range < EARLY_STOPPING_TOLERANCE:
                    converged = True
                    convergence_iter = iteration + 1
                    if verbose:
                        print(f"\n  [EARLY STOPPING] Convergencia en iter {accepted}")
                    break
            
            if U_new < min_energy:
                min_energy = U_new
            
            U = U_new
            accepted += 1
            hist_energy.append(U)
            hist_positions.append(positions.copy())
            hist_iters.append(accepted)

    elapsed = time.time() - t0

    if verbose:
        pct = (hist_energy[0] - hist_energy[-1]) / abs(hist_energy[0]) * 100 if hist_energy[0] != 0 else 0
        stop_reason = "CONVERGIDA" if converged else "MAX_ITER"
        print(f"  [{charge_mode:8s}] seed={seed} | aceptados={accepted:5d}/{convergence_iter}"
              f" | U₀={hist_energy[0]:+.3f} → Uf={hist_energy[-1]:+.3f}"
              f" ({pct:+.1f}%) | {elapsed:.1f}s | {stop_reason}")

    return {
        "mode":              charge_mode,
        "seed":              seed,
        "charges":           charges.copy(),
        "initial_positions": hist_positions[0].copy(),
        "final_positions":   hist_positions[-1].copy(),
        "hist_positions":    hist_positions,
        "hist_energy":       np.array(hist_energy),
        "hist_iters":        np.array(hist_iters),
        "accepted":          accepted,
        "elapsed":           elapsed,
        "converged":         converged,
        "convergence_iter":  convergence_iter,
    }


# ══════════════════════════════════════════════════════════════════════════════
# ANÁLISIS ESTADÍSTICO
# ══════════════════════════════════════════════════════════════════════════════

def calculate_pairwise_distances(positions: np.ndarray) -> np.ndarray:
    """Calcula todas las distancias euclidianas entre pares de cargas."""
    diff = positions[:, np.newaxis, :] - positions[np.newaxis, :, :]
    dist = np.sqrt((diff ** 2).sum(axis=-1))
    n = len(positions)
    mask = np.triu(np.ones((n, n), dtype=bool), k=1)
    return dist[mask]


def plot_distance_histogram(result: dict, path: Path):
    """Genera histograma de distancias entre cargas."""
    final_positions = result["final_positions"]
    distances = calculate_pairwise_distances(final_positions)
    result["distances"] = distances
    result["mean_distance"] = float(np.mean(distances))
    result["std_distance"] = float(np.std(distances))
    result["min_distance"] = float(np.min(distances))
    result["max_distance"] = float(np.max(distances))

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(distances, bins=30, color="steelblue", edgecolor="black", alpha=0.7)
    ax.axvline(result["mean_distance"], color="red", linestyle="--", linewidth=2,
               label=f"Media = {result['mean_distance']:.2f}")
    ax.axvline(np.median(distances), color="green", linestyle=":", linewidth=2,
               label=f"Mediana = {np.median(distances):.2f}")
    ax.set_xlabel("Distancia entre cargas", fontsize=12)
    ax.set_ylabel("Frecuencia", fontsize=12)
    mode_lbl = "positivas" if result["mode"] == "positive" else "mixtas"
    ax.set_title(f"Histograma de distancias — Cargas {mode_lbl}\n(μ={result['mean_distance']:.2f}, σ={result['std_distance']:.2f})", fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    _log_saved(path)


def compute_statistics(result: dict):
    """Calcula estadísticas adicionales de la simulación."""
    distances = calculate_pairwise_distances(result["final_positions"])
    mean_dist = float(np.mean(distances))
    std_dist = float(np.std(distances))
    min_dist = float(np.min(distances))
    max_dist = float(np.max(distances))
    median_dist = float(np.median(distances))
    
    result["mean_distance"] = mean_dist
    result["std_distance"] = std_dist
    result["min_distance"] = min_dist
    result["max_distance"] = max_dist
    result["median_distance"] = median_dist
    
    return {
        "mean": mean_dist,
        "std": std_dist,
        "min": min_dist,
        "max": max_dist,
        "median": median_dist
    }


# ══════════════════════════════════════════════════════════════════════════════
# VISUALIZACIONES
# ══════════════════════════════════════════════════════════════════════════════

def _scatter(ax, positions, charges, title: str, energy: float = None):
    """Scatter plot de configuración con rojo=+1, azul=−1."""
    pos_m = charges > 0
    neg_m = charges < 0
    ax.scatter(positions[pos_m, 0], positions[pos_m, 1],
               c="red",  s=70, zorder=5, edgecolors="darkred",  linewidths=0.5, label="q = +1")
    ax.scatter(positions[neg_m, 0], positions[neg_m, 1],
               c="blue", s=70, zorder=5, edgecolors="darkblue", linewidths=0.5, label="q = −1")
    ax.set_xlim(-L - 0.5, L + 0.5)
    ax.set_ylim(-L - 0.5, L + 0.5)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    label = title if energy is None else f"{title}\nU = {energy:+.3f}"
    ax.set_title(label, fontsize=10)
    ax.set_xlabel("x"); ax.set_ylabel("y")
    # Mostrar leyenda solo si hay cargas de ambos signos
    if np.any(neg_m):
        ax.legend(fontsize=8, loc="upper right")


def plot_initial_final(result: dict, path: Path):
    """Comparación visual entre la configuración inicial y final."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    E0 = result["hist_energy"][0]
    Ef = result["hist_energy"][-1]
    _scatter(axes[0], result["initial_positions"], result["charges"], "Configuración inicial", E0)
    _scatter(axes[1], result["final_positions"],   result["charges"], "Configuración final",  Ef)
    label = "Cargas positivas (+1)" if result["mode"] == "positive" else "Cargas mixtas (±1)"
    fig.suptitle(f"{label} — Reducción de energía: {E0:+.2f} → {Ef:+.2f}", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    _log_saved(path)


def plot_energy_evolution(result: dict, path: Path):
    """U(t) en función de la iteración aceptada — muestra convergencia."""
    fig, ax = plt.subplots(figsize=(11, 5))
    iters = result["hist_iters"]
    energies = result["hist_energy"]
    ax.plot(iters, energies, color="steelblue", linewidth=1.5, alpha=0.9, label="U(t)")
    ax.axhline(energies[-1], color="orange", linestyle="--", linewidth=1.2,
               label=f"U_final = {energies[-1]:+.3f}")
    # Punto inicial
    ax.scatter([0], [energies[0]], c="green", s=80, zorder=6, label=f"U₀ = {energies[0]:+.3f}")
    ax.set_xlabel("Iteración aceptada (t)", fontsize=12)
    ax.set_ylabel("Energía electrostática U(t)", fontsize=12)
    mode_lbl = "cargas positivas" if result["mode"] == "positive" else "cargas mixtas"
    ax.set_title(f"Evolución de la energía — {mode_lbl}\n(tendencia decreciente → convergencia)", fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    _log_saved(path)


def plot_potential_heatmap(result: dict, path: Path):
    """
    Mapa de calor del potencial eléctrico V(x,y) con curvas equipotenciales etiquetadas.
    Las líneas de contorno muestran lugares donde V es constante.
    
    V(r) = k · Σi qi / |r − ri|
    """
    positions = result["final_positions"]
    charges   = result["charges"]
    x = np.linspace(-L, L, GRID_N)
    y = np.linspace(-L, L, GRID_N)
    gx, gy = np.meshgrid(x, y)
    V = electric_potential_grid(positions, charges, gx, gy)

    fig, ax = plt.subplots(figsize=(9, 8))
    vmax = float(np.percentile(np.abs(V[np.isfinite(V)]), 96))
    im = ax.imshow(V, extent=[-L, L, -L, L], origin="lower",
                   cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="equal")
    
    # Superficies equipotenciales con etiquetas
    levels = np.linspace(-vmax, vmax, 17)
    cs = ax.contour(gx, gy, np.clip(V, -vmax, vmax), levels=levels,
                    colors="black", linewidths=0.6, alpha=0.8)
    ax.clabel(cs, inline=True, fontsize=7, fmt="%.1f V")
    
    # Posición de las cargas superpuesta
    pos_m = charges > 0;  neg_m = charges < 0
    ax.scatter(positions[pos_m, 0], positions[pos_m, 1],
               c="red",  s=50, zorder=6, edgecolors="white", linewidths=1, label="q=+1")
    ax.scatter(positions[neg_m, 0], positions[neg_m, 1],
               c="blue", s=50, zorder=6, edgecolors="white", linewidths=1, label="q=−1")
    cbar = fig.colorbar(im, ax=ax, shrink=0.92)
    cbar.set_label("Potencial V(x,y) [V]", fontsize=10)
    mode_lbl = "Cargas positivas" if result["mode"] == "positive" else "Cargas mixtas"
    ax.set_title(f"Potencial eléctrico V(x,y) — {mode_lbl}\n(líneas negras = superficies equipotenciales)", fontsize=11)
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
    if np.any(neg_m):
        ax.legend(fontsize=8, loc="upper right")
    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    _log_saved(path)


def plot_electric_field(result: dict, path: Path, use_streamlines: bool = True):
    """
    Campo eléctrico E⃗(x,y): mapa de |E⃗| + streamlines + vectores.
    Las streamlines son perpendiculares a las superficies equipotenciales.
    
    E⃗(r) = k · Σi qi · (r − ri) / |r − ri|³
    """
    positions = result["final_positions"]
    charges   = result["charges"]

    xf = np.linspace(-L, L, GRID_N)
    yf = np.linspace(-L, L, GRID_N)
    gxf, gyf = np.meshgrid(xf, yf)
    Exf, Eyf = electric_field_grid(positions, charges, gxf, gyf)
    E_magf   = np.sqrt(Exf**2 + Eyf**2)

    n_arr  = 22
    xa = np.linspace(-L, L, n_arr)
    ya = np.linspace(-L, L, n_arr)
    gxa, gya = np.meshgrid(xa, ya)
    Exa, Eya = electric_field_grid(positions, charges, gxa, gya)
    E_mag_a  = np.sqrt(Exa**2 + Eya**2)
    safe    = np.where(E_mag_a > 0, E_mag_a, 1.0)
    Exa_n   = Exa / safe
    Eya_n   = Eya / safe

    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(np.log1p(E_magf), extent=[-L, L, -L, L], origin="lower",
                   cmap="hot_r", aspect="equal", alpha=0.75)
    ax.quiver(gxa, gya, Exa_n, Eya_n, E_mag_a, cmap="plasma",
              scale=38, width=0.003, alpha=0.85, pivot="mid")
    
    if use_streamlines:
        ax.streamplot(xf, yf, Exf, Eyf, density=1.2, color="cyan", 
                     linewidth=0.6, arrowsize=0.7)
    
    pos_m = charges > 0;  neg_m = charges < 0
    ax.scatter(positions[pos_m, 0], positions[pos_m, 1],
               c="red",  s=55, zorder=8, edgecolors="white", linewidths=1, label="q=+1")
    ax.scatter(positions[neg_m, 0], positions[neg_m, 1],
               c="lime", s=55, zorder=8, edgecolors="white", linewidths=1, label="q=−1")
    cbar = fig.colorbar(im, ax=ax, shrink=0.92)
    cbar.set_label("log(1 + |E⃗|) [N/C]", fontsize=10)
    mode_lbl = "Cargas positivas" if result["mode"] == "positive" else "Cargas mixtas"
    viz_type = "streamlines" if use_streamlines else "vectores"
    ax.set_title(f"Campo eléctrico E⃗(x,y) — {mode_lbl}\n(cyan: líneas de campo ⊥ equipotenciales)", fontsize=11)
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
    if np.any(neg_m):
        ax.legend(fontsize=8, loc="upper right")
    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    _log_saved(path)


def create_animation(result: dict, path: Path, max_frames: int = ANIM_FRAMES):
    """GIF que muestra la evolución de la configuración al minimizar U."""
    hist    = result["hist_positions"]
    charges = result["charges"]
    energies = result["hist_energy"]

    n_total   = len(hist)
    n_frames  = min(max_frames, n_total)
    indices   = np.linspace(0, n_total - 1, n_frames, dtype=int)
    pos_m     = charges > 0
    neg_m     = charges < 0

    fig, ax = plt.subplots(figsize=(6, 6))

    def update(frame_i):
        ax.clear()
        positions = hist[indices[frame_i]]
        U = energies[indices[frame_i]]
        ax.scatter(positions[pos_m, 0], positions[pos_m, 1],
                   c="red",  s=55, zorder=5, edgecolors="darkred",  linewidths=0.5)
        ax.scatter(positions[neg_m, 0], positions[neg_m, 1],
                   c="blue", s=55, zorder=5, edgecolors="darkblue", linewidths=0.5)
        ax.set_xlim(-L - 0.5, L + 0.5); ax.set_ylim(-L - 0.5, L + 0.5)
        ax.set_aspect("equal"); ax.grid(True, alpha=0.3)
        mode_lbl = "positivas" if result["mode"] == "positive" else "mixtas"
        ax.set_title(f"Cargas {mode_lbl} | iter={indices[frame_i]} | U={U:+.3f}", fontsize=9)
        ax.set_xlabel("x"); ax.set_ylabel("y")

    anim = FuncAnimation(fig, update, frames=n_frames, interval=60)
    writer = PillowWriter(fps=12)
    anim.save(path, writer=writer, dpi=90)
    plt.close(fig)
    _log_saved(path)


import csv

def save_data_to_csv(result: dict, path: Path):
    """Guarda en disco los datos: número de la iteración, energía y posiciones (xi, yi)."""
    with open(path, mode='w', newline='') as f:
        writer = csv.writer(f)
        
        n_cargas = len(result["charges"])
        header = ["Iteracion", "Energia"]
        for i in range(n_cargas):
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
    _log_saved(path)

def plot_multi_comparison(results: list, path: Path):
    """Evolución U(t) para múltiples semillas — sensibilidad a condiciones iniciales."""
    fig, ax = plt.subplots(figsize=(12, 6))
    colors = plt.cm.tab10(np.linspace(0, 1, len(results)))
    for i, res in enumerate(results):
        ax.plot(res["hist_iters"], res["hist_energy"], color=colors[i],
                linewidth=1.3, alpha=0.85,
                label=f"seed={res['seed']} | Uf={res['hist_energy'][-1]:+.2f}")
    mode_lbl = "positivas" if results[0]["mode"] == "positive" else "mixtas"
    ax.set_xlabel("Iteración aceptada", fontsize=12)
    ax.set_ylabel("Energía U(t)", fontsize=12)
    ax.set_title(f"Comparación de simulaciones — cargas {mode_lbl}\n(sensibilidad a condiciones iniciales)", fontsize=12)
    ax.legend(fontsize=8, ncol=3)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    _log_saved(path)


def plot_sensitivity_delta(path: Path):
    """Energía final vs δ para distintos pasos de desplazamiento."""
    deltas = [0.1, 0.3, 0.5, 1.0, 2.0, 3.5, 5.0]
    final_energies_pos = []
    final_energies_mix = []
    print("  Analizando sensibilidad al parámetro δ...")
    for d in deltas:
        rp = run_simulation("positive", seed=0, max_iter=30_000, delta=d, verbose=False)
        rm = run_simulation("mixed",    seed=0, max_iter=30_000, delta=d, verbose=False)
        final_energies_pos.append(rp["hist_energy"][-1])
        final_energies_mix.append(rm["hist_energy"][-1])

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(deltas, final_energies_pos, "ro-", label="Cargas positivas", linewidth=1.5)
    ax.plot(deltas, final_energies_mix, "bs-", label="Cargas mixtas",    linewidth=1.5)
    ax.set_xlabel("δ (paso de desplazamiento)", fontsize=12)
    ax.set_ylabel("Energía final U_f", fontsize=12)
    ax.set_title("Sensibilidad a parámetros: energía final vs δ", fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    _log_saved(path)


# ══════════════════════════════════════════════════════════════════════════════
# ANÁLISIS TEXTUAL
# ══════════════════════════════════════════════════════════════════════════════

def print_physical_analysis(result: dict):
    E0 = result["hist_energy"][0]
    Ef = result["hist_energy"][-1]
    mode = result["mode"]
    sep = "═" * 62

    # Cálculo del Trabajo realizado por el campo eléctrico
    # W = -(U_final - U_inicial) = U_inicial - U_final
    trabajo = E0 - Ef

    print(f"\n{sep}")
    print("  ANÁLISIS FÍSICO")
    print(sep)
    print(f"  Modo:             {mode}")
    print(f"  Cargas totales:   {N} (N/2 pos, N/2 neg si mixtas)")
    print(f"  Energía inicial:  U₀ = {E0:+.4f} J")
    print(f"  Energía final:    Uf = {Ef:+.4f} J")
    print(f"  TRABAJO (W):   {trabajo:+.4f} J")
    print(f"  Reducción:        {(E0 - Ef) / abs(E0) * 100:.1f}%")
    print(f"  Movs. aceptados:  {result['accepted']}")
    print(f"  Convergencia:    {'SÍ' if result.get('converged', False) else 'NO'}")
    
    if "mean_distance" in result:
        print(f"  Distancia prom:  {result['mean_distance']:.4f} m")
        print(f"  Desv. estándar: {result['std_distance']:.4f} m")
        print(f"  Distancia min:   {result['min_distance']:.4f} m")
        print(f"  Distancia max:    {result['max_distance']:.4f} m")

    print("")
    print("  TRABAJO REALIZADO POR EL CAMPO:")
    print(f"    W = -(U_f - U_0) = U_0 - U_f = {trabajo:+.4f} J")
    if trabajo > 0:
        print(f"    El sistema liberó {abs(trabajo):.2f} J de energía al minimizar U.")
        print(f"    Este trabajo es la energía que el campo eléctrico liberó")
        print(f"    al reorganizar las cargas hacia configuraciones de menor energía.")
    else:
        print(f"    No hay trabajo neto liberado (el sistema ganó energía).")
    
    if mode == "positive":
        print("""
  CARGAS DEL MISMO SIGNO (repulsión):
  • Las cargas positivas se repelen (U > 0 siempre).
  • El sistema minimiza U distribuyendo las cargas lo más
    lejos posible entre sí dentro del dominio cuadrado.
  • La configuración final asemeja una red de Wigner o una
    distribución uniforme tipo celosía.
  • Campo E⃗ apunta radialmente hacia afuera de cada carga.
  • V(x,y) > 0 en todo el dominio y cae lejos de las cargas.
  • Regiones de mayor intensidad |E⃗|: inmediatas a las cargas.
""")
    else:
        print(f"""
  CARGAS DE SIGNOS OPUESTOS (atracción + repulsión):
  • Pares +/−: se atraen (contribución U < 0 al total).
  • Pares ++/−−: se repelen (contribución U > 0).
  • El sistema minimiza U acercando cargas opuestas y separando iguales.
  • Configuración final: formación de "dipolos" o cadenas
    alternadas +−+−, maximizando atracción neta.
  • Energía final = {Ef:+.4f} {"(NEGATIVA: atracción domina)" if Ef < 0 else "(positiva)"}
  • V(x,y) tiene zonas positivas (cerca de +) y negativas (cerca de −).
  • El campo E⃗ va de cargas + hacia cargas − (dipolar).
  • |E⃗| máximo entre pares de cargas opuestas adyacentes.
""")

    print("  COMPARACIÓN INICIAL → FINAL:")
    print("  • Inicial: posiciones aleatorias, alta energía.")
    print("  • Final:   estructura ordenada, energía mínima local.")
    print("  • El algoritmo converge porque solo acepta ΔU < 0.")
    print(f"{sep}\n")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def _log_saved(path):
    name = path.name if hasattr(path, 'name') else str(path)
    print(f"  ✓ {name}")


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    print("╔══════════════════════════════════════════════════════════╗")
    print("║  Simulación de Cargas Eléctricas y Minimización de U    ║")
    print("║  Universidad Cooperativa de Colombia — Física II         ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print(f"\nParámetros: N={N} cargas | δ={DELTA} | L={L} | iter={MAX_ITER:,}\n")

    # ── ETAPA 1: Cargas positivas ──────────────────────────────────────────────
    print("─" * 60)
    print("ETAPA 1 — Cargas positivas (qi = +1)")
    print("─" * 60)
    res_pos = run_simulation("positive", seed=42, max_iter=MAX_ITER)
    print("\nGenerando gráficas...")
    plot_initial_final(res_pos,      OUTPUT_DIR / "01_pos_inicial_final.png")
    plot_energy_evolution(res_pos,   OUTPUT_DIR / "02_pos_energia.png")
    plot_potential_heatmap(res_pos,  OUTPUT_DIR / "03_pos_potencial.png")
    plot_electric_field(res_pos,     OUTPUT_DIR / "04_pos_campo.png")
    print("Guardando datos en CSV...")
    save_data_to_csv(res_pos,        OUTPUT_DIR / "04b_pos_datos.csv")
    print("Generando animación (esto puede tardar ~30 s)...")
    create_animation(res_pos,        OUTPUT_DIR / "05_pos_animacion.gif")
    print_physical_analysis(res_pos)

    # ── ETAPA 2: Cargas mixtas ─────────────────────────────────────────────────
    print("─" * 60)
    print("ETAPA 2 — Cargas mixtas (qi = ±1)")
    print("─" * 60)
    res_mix = run_simulation("mixed", seed=42, max_iter=MAX_ITER)
    print("\nGenerando gráficas...")
    plot_initial_final(res_mix,      OUTPUT_DIR / "06_mix_inicial_final.png")
    plot_energy_evolution(res_mix,   OUTPUT_DIR / "07_mix_energia.png")
    plot_potential_heatmap(res_mix,  OUTPUT_DIR / "08_mix_potencial.png")
    plot_electric_field(res_mix,     OUTPUT_DIR / "09_mix_campo.png")
    print("Guardando datos en CSV...")
    save_data_to_csv(res_mix,        OUTPUT_DIR / "09b_mix_datos.csv")
    print("Generando animación (esto puede tardar ~30 s)...")
    create_animation(res_mix,        OUTPUT_DIR / "10_mix_animacion.gif")
    print_physical_analysis(res_mix)

    # ── ETAPA 3: Múltiples simulaciones (sensibilidad) ─────────────────────────
    print("─" * 60)
    print("ETAPA 3 — Comparación múltiples simulaciones")
    print("─" * 60)
    seeds = [42, 123, 256, 777, 2025]
    multi_pos, multi_mix = [], []
    for s in seeds:
        multi_pos.append(run_simulation("positive", seed=s, max_iter=MAX_ITER, verbose=False))
        multi_mix.append(run_simulation("mixed",    seed=s, max_iter=MAX_ITER, verbose=False))
        print(f"  seed={s} → pos Uf={multi_pos[-1]['hist_energy'][-1]:+.3f}"
              f" | mix Uf={multi_mix[-1]['hist_energy'][-1]:+.3f}")

    plot_multi_comparison(multi_pos, OUTPUT_DIR / "11_comparacion_positivas.png")
    plot_multi_comparison(multi_mix, OUTPUT_DIR / "12_comparacion_mixtas.png")

    # ── ETAPA 4: Sensibilidad a δ ──────────────────────────────────────────────
    print("\n─" * 30)
    print("ETAPA 4 — Sensibilidad al parámetro δ")
    print("─" * 60)
    plot_sensitivity_delta(OUTPUT_DIR / "13_sensibilidad_delta.png")

    # ── Resumen ────────────────────────────────────────────────────────────────
    print("\n" + "═" * 62)
    print("  SIMULACIÓN COMPLETADA")
    print("═" * 62)
    print(f"  Resultados en: {OUTPUT_DIR.resolve()}")
    print("\n  Archivos generados:")
    for f in sorted(OUTPUT_DIR.iterdir()):
        size_kb = f.stat().st_size / 1024
        print(f"    {f.name:<45} {size_kb:>6.1f} KB")
    print()


if __name__ == "__main__":
    main()
