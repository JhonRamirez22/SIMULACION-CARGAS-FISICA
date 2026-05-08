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
        self.root.title("Simulador de Minimización de Energía")
        self.root.geometry("500x600")
        self.root.resizable(False, False)
        
        self.var_n = tk.IntVar(value=sim.N)
        self.var_l = tk.DoubleVar(value=sim.L)
        self.var_delta = tk.DoubleVar(value=sim.DELTA)
        self.var_iter = tk.IntVar(value=sim.MAX_ITER)
        self.var_seed = tk.IntVar(value=42)
        self.var_mode = tk.StringVar(value="positive")
        self.var_k = tk.DoubleVar(value=1.0)
        
        self.latest_run_dir = None
        
        self.create_widgets()
        
    def create_widgets(self):
        style = ttk.Style()
        style.configure("TLabel", font=("Helvetica", 11))
        style.configure("TButton", font=("Helvetica", 12, "bold"))
        
        main_frame = ttk.Frame(self.root, padding="15")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        ttk.Label(main_frame, text="Configuración de Simulación", font=("Helvetica", 16, "bold")).pack(pady=(0, 15))
        
        grid_frame = ttk.Frame(main_frame)
        grid_frame.pack(fill=tk.X, pady=5)
        
        ttk.Label(grid_frame, text="Número de cargas (N):").grid(row=0, column=0, sticky=tk.W, pady=6)
        ttk.Entry(grid_frame, textvariable=self.var_n, width=15).grid(row=0, column=1, sticky=tk.E, pady=6)
        
        ttk.Label(grid_frame, text="Tamaño del dominio [-L, L]:").grid(row=1, column=0, sticky=tk.W, pady=6)
        ttk.Entry(grid_frame, textvariable=self.var_l, width=15).grid(row=1, column=1, sticky=tk.E, pady=6)
        
        ttk.Label(grid_frame, text="Paso máx aleatorio (δ):").grid(row=2, column=0, sticky=tk.W, pady=6)
        ttk.Entry(grid_frame, textvariable=self.var_delta, width=15).grid(row=2, column=1, sticky=tk.E, pady=6)
        
        ttk.Label(grid_frame, text="Iteraciones Máximas:").grid(row=3, column=0, sticky=tk.W, pady=6)
        ttk.Entry(grid_frame, textvariable=self.var_iter, width=15).grid(row=3, column=1, sticky=tk.E, pady=6)
        
        ttk.Label(grid_frame, text="Constante de Coulomb (K):").grid(row=4, column=0, sticky=tk.W, pady=6)
        ttk.Entry(grid_frame, textvariable=self.var_k, width=15).grid(row=4, column=1, sticky=tk.E, pady=6)
        
        ttk.Label(grid_frame, text="Semilla Aleatoria (Seed):").grid(row=5, column=0, sticky=tk.W, pady=6)
        ttk.Entry(grid_frame, textvariable=self.var_seed, width=15).grid(row=5, column=1, sticky=tk.E, pady=6)
        
        ttk.Label(grid_frame, text="Modo de Cargas:").grid(row=6, column=0, sticky=tk.W, pady=6)
        combo = ttk.Combobox(grid_frame, textvariable=self.var_mode, values=["positive", "mixed"], state="readonly", width=13)
        combo.grid(row=6, column=1, sticky=tk.E, pady=6)
        
        self.btn_run = ttk.Button(main_frame, text="▶ Ejecutar Simulación", command=self.start_simulation)
        self.btn_run.pack(fill=tk.X, pady=(20, 8))
        
        self.btn_folder = ttk.Button(main_frame, text="📂 Abrir Carpeta de Resultados", command=self.open_outputs)
        self.btn_folder.pack(fill=tk.X, pady=5)
        
        self.status_var = tk.StringVar(value="Esperando para iniciar...")
        self.status_label = ttk.Label(main_frame, textvariable=self.status_var, foreground="#0066cc", justify=tk.CENTER)
        self.status_label.pack(pady=(10, 0))
        
        self.progress = ttk.Progressbar(main_frame, mode='indeterminate')
        self.progress.pack(fill=tk.X, pady=10)
        
    def start_simulation(self):
        try:
            n = self.var_n.get()
            l = self.var_l.get()
            delta = self.var_delta.get()
            iters = self.var_iter.get()
            seed = self.var_seed.get()
            mode = self.var_mode.get()
            k_const = self.var_k.get()
            
            if n <= 0 or l <= 0 or delta <= 0 or iters <= 0 or k_const <= 0:
                raise ValueError("Todos los valores (N, L, δ, iteraciones y K) deben ser positivos y mayores que 0.")
            if n % 2 != 0 and mode == "mixed":
                raise ValueError("Para el modo 'mixed', N debe ser un número par.")
                
        except ValueError as e:
            messagebox.showerror("Error de Entrada", str(e))
            return
            
        self.btn_run.state(['disabled'])
        self.status_var.set(f"Simulando {mode}... calculando energías...")
        self.status_label.configure(foreground="#cc0000")
        self.progress.start(15)
        
        thread = threading.Thread(target=self.run_logic, args=(n, l, delta, iters, seed, mode, k_const))
        thread.daemon = True
        thread.start()
        
    def run_logic(self, n, l, delta, iters, seed, mode, k_const):
        try:
            sim.OUTPUT_DIR.mkdir(exist_ok=True)
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            run_dir = sim.OUTPUT_DIR / f"simulacion_{mode}_{timestamp}"
            run_dir.mkdir(exist_ok=True)
            
            self.latest_run_dir = run_dir
            
            self.root.after(0, lambda: self.status_var.set("Optimizando posiciones por gradiente (greedy)..."))
            result = sim.run_simulation(
                charge_mode=mode, 
                seed=seed, 
                max_iter=iters, 
                delta=delta, 
                n_cargas=n,
                l_domain=l,
                k_const=k_const,
                verbose=False,
                use_early_stopping=True
            )
            
            self.root.after(0, lambda: self.status_var.set("Generando gráfica Inicial/Final..."))
            sim.plot_initial_final(result, run_dir / "01_inicial_final.png")
            
            self.root.after(0, lambda: self.status_var.set("Generando gráfica de Energía..."))
            sim.plot_energy_evolution(result, run_dir / "02_energia.png")
            
            self.root.after(0, lambda: self.status_var.set("Generando mapa de Potencial..."))
            sim.plot_potential_heatmap(result, run_dir / "03_potencial.png")
            
            self.root.after(0, lambda: self.status_var.set("Generando mapa de Campo Eléctrico con Streamlines..."))
            sim.plot_electric_field(result, run_dir / "04_campo.png", use_streamlines=True)
            
            # Análisis estadístico de distancias
            self.root.after(0, lambda: self.status_var.set("Generando histograma de distancias..."))
            sim.plot_distance_histogram(result, run_dir / "08_distancias_hist.png")
            
            # Calcular estadísticas
            sim.compute_statistics(result)
            
            self.root.after(0, lambda: self.status_var.set("Exportando datos a CSV..."))
            sim.save_data_to_csv(result, run_dir / "05_datos.csv")
            
            self.root.after(0, lambda: self.status_var.set("Renderizando Animación GIF (tarda un poco)..."))
            sim.create_animation(result, run_dir / "06_animacion.gif")
            
            self.root.after(0, lambda: self.status_var.set("Guardando reporte físico..."))
            report_path = run_dir / "07_analisis.txt"
            with open(report_path, "w", encoding="utf-8") as f:
                import io
                old_stdout = sys.stdout
                new_stdout = io.StringIO()
                sys.stdout = new_stdout
                sim.print_physical_analysis(result)
                sys.stdout = old_stdout
                f.write(new_stdout.getvalue())

            self.root.after(0, self.simulation_finished)
            
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.root.after(0, lambda: self.simulation_error(str(e)))
            
    def simulation_finished(self):
        self.progress.stop()
        self.btn_run.state(['!disabled'])
        self.status_var.set("¡Simulación completada y guardada!")
        self.status_label.configure(foreground="#009900")
        
        folder_name = self.latest_run_dir.name if self.latest_run_dir else "outputs"
        messagebox.showinfo("Éxito", f"Simulación completada.\nTodos los archivos (CSV, imágenes, GIF) se guardaron en la carpeta:\n\n'{folder_name}'")
        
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
        os._exit(0)
        
    root.protocol("WM_DELETE_WINDOW", on_closing)
    root.mainloop()