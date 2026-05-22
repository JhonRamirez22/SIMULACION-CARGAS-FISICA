# Simulacion de Cargas Electricas — Proyecto Fisica III
**Universidad Cooperativa de Colombia**

---

## Algoritmo

El proyecto implementa el algoritmo exacto especificado:

1. Seleccionar una carga aleatoria
2. Moverla una distancia aleatoria en [0, delta] en una direccion aleatoria
3. Aceptar el movimiento solo si:
   - Permanece dentro del dominio [-L, L] x [-L, L]
   - Reduce la energia total del sistema (dU < 0)

## Como ejecutar

### Opcion 1 — Analisis completo (linea de comandos)
```bash
cd /Users/jhon/Documents/FISICA
pip3 install numpy matplotlib pillow
python3 simulacion_cargas.py
```

### Opcion 2 — Interfaz grafica (GUI)
```bash
python3 app_gui.py
```

### Opcion 3 — Doble click (macOS)
Abrir `Ejecutar_Simulacion.command`

---

## Requisitos del proyecto y archivos generados

| Requisito del proyecto | Archivo generado |
|-------------------------|-------------------|
| Configuracion inicial vs final (scatter rojo/azul) | `pos_01_inicial_final.png`, `mix_01_inicial_final.png` |
| U(t) vs iteracion aceptada | `pos_02_energia.png`, `mix_02_energia.png` |
| Histograma de energias U_t | `pos_03_energia_hist.png`, `mix_03_energia_hist.png` |
| Energia vs distancia promedio | `pos_04_energia_vs_dist.png`, `mix_04_energia_vs_dist.png` |
| Mapa de calor V(x,y) + V_max/V_min | `pos_05_potencial.png`, `mix_05_potencial.png` |
| Campo electrico (vectores + mapa de calor) | `pos_06_campo.png`, `mix_06_campo.png` |
| Mapa U(x,y) con carga movil | `pos_07_carga_movil.png`, `mix_07_carga_movil.png` |
| Datos CSV (iteracion, energia, posiciones) | `pos_08_datos.csv`, `mix_08_datos.csv` |
| Video de evolucion (GIF) | `pos_09_animacion.gif`, `mix_09_animacion.gif` |
| Animacion del potencial V(x,y) | `pos_10_potencial_anim.gif`, `mix_10_potencial_anim.gif` |
| Comparacion U(t) con diferentes semillas | `comp_01_evolucion_pos.png`, `comp_01_evolucion_mix.png` |
| Comparacion histogramas de energia | `comp_02_hist_pos.png`, `comp_02_hist_mix.png` |

---

## Formulas implementadas

```
U     = k * Sum(i<j) qi*qj / |ri - rj|         (energia total)
dU    = k*qi * Sum(j!=i) qj*(1/r_new - 1/r_old) (cambio de energia O(N))
V(r)  = k * Sum_i qi / |r - ri|                  (potencial electrico)
E(r)  = k * Sum_i qi * (r - ri) / |r - ri|^3     (campo electrico)
```

---

## Parametros por defecto

- N = 50 cargas
- L = 10.0 (dominio [-10, 10] x [-10, 10])
- delta = 0.5 (desplazamiento maximo)
- max_iter = 200,000
- K = 1.0 (constante de Coulomb normalizada)
- Semillas para comparacion: [42, 137, 256, 512, 1024]