import tkinter as tk
from tkinter import ttk, messagebox
import threading
import sys
import os
import subprocess
from pathlib import Path
import datetime

import simulacion_cargas as sim


class SimuladorCargasGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Simulador de Cargas Electricas — Proyecto Fisica III")
        self.root.geometry("520x680")
        self.root.resizable(False, False)

        self.var_n = tk.IntVar(value=sim.N)
        self.var_l = tk.DoubleVar(value=sim.L)
        self.var_delta = tk.DoubleVar(value=sim.DELTA)
        self.var_iter = tk.IntVar(value=sim.MAX_ITER)
        self.var_seed = tk.IntVar(value=42)
        self.var_mode = tk.StringVar(value="positive")
        self.var_k = tk.DoubleVar(value=sim.K)
        self.var_rmin = tk.DoubleVar(value=sim.R_MIN)
        self.var_both = tk.BooleanVar(value=True)

        self.latest_run_dir = None
        self.create_widgets()

    def create_widgets(self):
        style = ttk.Style()
        style.configure("TLabel", font=("Helvetica", 11))
        style.configure("TButton", font=("Helvetica", 12, "bold"))

        main_frame = ttk.Frame(self.root, padding="15")
        main_frame.pack(fill=tk.BOTH, expand=True)

        ttk.Label(main_frame, text="Configuracion de Simulacion",
                  font=("Helvetica", 16, "bold")).pack(pady=(0, 10))

        grid_frame = ttk.Frame(main_frame)
        grid_frame.pack(fill=tk.X, pady=2)

        fields = [
            ("Numero de cargas (N):", self.var_n),
            ("Tamano del dominio [-L, L]:", self.var_l),
            ("Paso maximo (delta):", self.var_delta),
            ("Iteraciones Maximas:", self.var_iter),
            ("Constante de Coulomb (K):", self.var_k),
            ("Radio exclusion (R_MIN):", self.var_rmin),
            ("Semilla Aleatoria (Seed):", self.var_seed),
        ]
        for i, (label, var) in enumerate(fields):
            ttk.Label(grid_frame, text=label).grid(row=i, column=0, sticky=tk.W, pady=4)
            ttk.Entry(grid_frame, textvariable=var, width=15).grid(row=i, column=1, sticky=tk.E, pady=4)

        ttk.Label(grid_frame, text="Modo de Cargas:").grid(row=7, column=0, sticky=tk.W, pady=4)
        combo = ttk.Combobox(grid_frame, textvariable=self.var_mode,
                             values=["positive", "mixed"], state="readonly", width=13)
        combo.grid(row=7, column=1, sticky=tk.E, pady=4)

        ttk.Separator(main_frame, orient="horizontal").pack(fill=tk.X, pady=10)

        self.cb_both = ttk.Checkbutton(
            main_frame,
            text="Ejecutar ambas etapas (positiva + mixta)",
            variable=self.var_both)
        self.cb_both.pack(anchor=tk.W, pady=3)

        ttk.Separator(main_frame, orient="horizontal").pack(fill=tk.X, pady=10)

        ttk.Label(main_frame, text="Nota: La comparacion de 5 configuraciones\n"
                  "iniciales se ejecuta automaticamente en modo completo.",
                  font=("Helvetica", 10), foreground="#555").pack(anchor=tk.W, pady=(0, 5))

        btn_frame = ttk.Frame(main_frame)
        btn_frame.pack(fill=tk.X, pady=(10, 5))

        self.btn_run = ttk.Button(btn_frame, text="Ejecutar Simulacion Completa",
                                 command=self.start_simulation)
        self.btn_run.pack(fill=tk.X, pady=3)

        self.btn_folder = ttk.Button(btn_frame, text="Abrir Carpeta de Resultados",
                                     command=self.open_outputs)
        self.btn_folder.pack(fill=tk.X, pady=3)

        self.status_var = tk.StringVar(value="Listo. Configure parametros y presione Ejecutar.")
        self.status_label = ttk.Label(main_frame, textvariable=self.status_var,
                                      foreground="#0066cc", justify=tk.CENTER,
                                      wraplength=480)
        self.status_label.pack(pady=(10, 0))

        self.progress = ttk.Progressbar(main_frame, mode='indeterminate')
        self.progress.pack(fill=tk.X, pady=8)

    def start_simulation(self):
        try:
            n = self.var_n.get()
            l = self.var_l.get()
            delta = self.var_delta.get()
            iters = self.var_iter.get()
            seed = self.var_seed.get()
            mode = self.var_mode.get()
            k_const = self.var_k.get()
            r_min = self.var_rmin.get()
            both = self.var_both.get()

            if n <= 0 or l <= 0 or delta <= 0 or iters <= 0 or k_const <= 0 or r_min < 0:
                raise ValueError("Todos los valores deben ser positivos (R_MIN puede ser 0).")
            if n % 2 != 0 and (mode == "mixed" or both):
                raise ValueError("Para modo 'mixed', N debe ser un numero par.")
        except (ValueError, TypeError, tk.TclError) as e:
            messagebox.showerror("Error de Entrada", str(e))
            return

        self.btn_run.state(['disabled'])
        self.progress.start(12)

        n_modes = 2 if both else 1
        n_sims = n_modes + 10  # base + 5 seeds * 2 modes
        mins = max(1, n_sims * iters / 200000 * 2)
        self.status_var.set(f"Iniciando ~{n_sims} simulaciones (~{mins:.0f} min)...")

        thread = threading.Thread(
            target=self.run_logic,
            args=(n, l, delta, iters, seed, mode, k_const, r_min, both))
        thread.daemon = True
        thread.start()

    def run_logic(self, n, l, delta, iters, seed, mode, k_const, r_min, both):
        try:
            sim.OUTPUT_DIR.mkdir(exist_ok=True)
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            run_dir = sim.OUTPUT_DIR / f"simulacion_{timestamp}"
            run_dir.mkdir(exist_ok=True)
            self.latest_run_dir = run_dir
            results = {}

            modes_to_run = ["positive", "mixed"] if both else [mode]

            for mode_i in modes_to_run:
                self._status(f"Simulando {mode_i}...")
                result = sim.run_simulation(
                    charge_mode=mode_i, seed=seed, max_iter=iters,
                    delta=delta, n_cargas=n, l_domain=l,
                    k_const=k_const, r_min=r_min, verbose=False)
                results[mode_i] = result
                prefix = "pos" if mode_i == "positive" else "mix"
                self._generate_graphs(result, run_dir, prefix)

            self._status("Comparando condiciones iniciales...")
            seeds = [42, 137, 256, 512, 1024]
            multi_pos = []
            multi_mix = []
            for i, s in enumerate(seeds):
                self._status(f"Multi-seed ({i+1}/{len(seeds)})...")
                rp = sim.run_simulation("positive", seed=s, max_iter=iters,
                                       delta=delta, n_cargas=n, l_domain=l,
                                       k_const=k_const, r_min=r_min, verbose=False)
                rm = sim.run_simulation("mixed", seed=s, max_iter=iters,
                                       delta=delta, n_cargas=n, l_domain=l,
                                       k_const=k_const, r_min=r_min, verbose=False)
                multi_pos.append(rp)
                multi_mix.append(rm)

            sim.plot_multi_evolution_comparison(multi_pos, run_dir / "comp_01_evolucion_pos.png")
            sim.plot_multi_evolution_comparison(multi_mix, run_dir / "comp_01_evolucion_mix.png")
            sim.plot_energy_histogram_comparison(multi_pos, run_dir / "comp_02_hist_pos.png")
            sim.plot_energy_histogram_comparison(multi_mix, run_dir / "comp_02_hist_mix.png")

            self.root.after(0, self.simulation_finished)

        except Exception as e:
            import traceback
            traceback.print_exc()
            self.root.after(0, lambda: self.simulation_error(str(e)))

    def _generate_graphs(self, result, run_dir, prefix):
        self._status(f"Graficando {prefix}...")
        sim.plot_initial_final(result,          run_dir / f"{prefix}_01_inicial_final.png")
        sim.plot_energy_evolution(result,       run_dir / f"{prefix}_02_energia.png")
        sim.plot_energy_histogram(result,       run_dir / f"{prefix}_03_energia_hist.png")
        sim.plot_energy_vs_distance(result,     run_dir / f"{prefix}_04_energia_vs_dist.png")
        sim.plot_potential_heatmap(result,      run_dir / f"{prefix}_05_potencial.png")
        sim.plot_electric_field(result,          run_dir / f"{prefix}_06_campo.png")
        sim.plot_mobile_charge_heatmap(result,  run_dir / f"{prefix}_07_carga_movil.png")
        sim.save_data_to_csv(result,            run_dir / f"{prefix}_08_datos.csv")
        sim.create_animation(result,            run_dir / f"{prefix}_09_animacion.gif")
        sim.create_potential_animation(result,  run_dir / f"{prefix}_10_potencial_anim.gif")

        report_path = run_dir / f"{prefix}_11_analisis.txt"
        with open(report_path, "w", encoding="utf-8") as f:
            import io
            old_stdout = sys.stdout
            new_stdout = io.StringIO()
            sys.stdout = new_stdout
            sim.print_analysis(result)
            sys.stdout = old_stdout
            f.write(new_stdout.getvalue())

    def _status(self, msg):
        self.root.after(0, lambda m=msg: self.status_var.set(m))

    def simulation_finished(self):
        self.progress.stop()
        self.btn_run.state(['!disabled'])
        self.status_var.set("Simulacion completada. Resultados guardados.")
        self.status_label.configure(foreground="#009900")
        folder = self.latest_run_dir.name if self.latest_run_dir else "outputs"
        messagebox.showinfo("Exito",
                            f"Simulacion completada.\n\n"
                            f"Archivos guardados en: '{folder}'")

    def simulation_error(self, msg):
        self.progress.stop()
        self.btn_run.state(['!disabled'])
        self.status_var.set(f"Error: {msg[:80]}")
        self.status_label.configure(foreground="#cc0000")
        messagebox.showerror("Error", f"Ocurrio un error:\n\n{msg}")

    def open_outputs(self):
        if self.latest_run_dir and self.latest_run_dir.exists():
            out_path = str(self.latest_run_dir.absolute())
        else:
            out_path = str(sim.OUTPUT_DIR.absolute())
            if not os.path.exists(out_path):
                os.makedirs(out_path)
        if sys.platform == "darwin":
            subprocess.call(["open", out_path])
        elif sys.platform == "win32":
            os.startfile(out_path)
        else:
            subprocess.call(["xdg-open", out_path])


if __name__ == "__main__":
    root = tk.Tk()
    app = SimuladorCargasGUI(root)

    def on_closing():
        root.quit()
        root.destroy()
        sys.exit(0)

    root.protocol("WM_DELETE_WINDOW", on_closing)
    root.mainloop()