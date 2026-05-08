# Simulación de Cargas Eléctricas y Minimización de Energía
**Universidad Cooperativa de Colombia — Física II**
Docente: M.Sc. Alejandro Molina

---

## Cómo ejecutar en macOS

### Opción 1 — Doble click (más fácil)
1. Abre Finder y navega hasta esta carpeta
2. Haz clic derecho en **`Ejecutar_Simulacion.command`**
3. Selecciona **"Abrir"** → confirma en el diálogo de seguridad
4. El programa instala dependencias automáticamente y corre la simulación
5. Al terminar, se abre la carpeta `outputs/` con todos los resultados

### Opción 2 — Terminal
```bash
cd ruta/a/esta/carpeta
pip3 install numpy matplotlib pillow
python3 simulacion_cargas.py
```

---

## Archivos del proyecto

| Archivo | Descripción |
|---------|-------------|
| `simulacion_cargas.py` | Código principal de la simulación |
| `Ejecutar_Simulacion.command` | Lanzador doble-click para macOS |
| `prompt_gemini.txt` | Prompt completo para Gemini 2.5 Pro |
| `outputs/` | Resultados generados (PNG + GIF) |

---

## Resultados generados

| Archivo | Contenido |
|---------|-----------|
| `01_pos_inicial_final.png` | Config. inicial vs final (cargas +) |
| `02_pos_energia.png` | Curva U(t) cargas positivas |
| `03_pos_potencial.png` | Mapa de calor V(x,y) |
| `04_pos_campo.png` | Campo eléctrico E⃗ con flechas |
| `05_pos_animacion.gif` | Video de la evolución |
| `06_mix_inicial_final.png` | Config. inicial vs final (mixtas) |
| `07_mix_energia.png` | Curva U(t) cargas mixtas |
| `08_mix_potencial.png` | Mapa de calor V(x,y) mixtas |
| `09_mix_campo.png` | Campo eléctrico E⃗ mixtas |
| `10_mix_animacion.gif` | Video evolución mixtas |
| `11_comparacion_positivas.png` | 5 semillas diferentes (positivas) |
| `12_comparacion_mixtas.png` | 5 semillas diferentes (mixtas) |
| `13_sensibilidad_delta.png` | U_final vs δ para ambos modos |

---

## Fórmulas implementadas

```
U     = k · Σ(i<j) qi·qj / |ri − rj|       (energía total)
ΔU    = k·qi · Σ(j≠i) qj·(1/r_new − 1/r_old)  (cambio O(N))
V(r)  = k · Σi qi / |r − ri|               (potencial)
E⃗(r)  = k · Σi qi·(r−ri) / |r−ri|³         (campo)
```

---

## Tiempo estimado de ejecución

- MacBook M1/M2: ~3-4 minutos
- MacBook Intel: ~5-8 minutos
