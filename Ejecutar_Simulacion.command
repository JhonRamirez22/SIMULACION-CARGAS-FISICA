#!/bin/bash
# ══════════════════════════════════════════════════════════════
# Simulación de Cargas Eléctricas — Lanzador macOS
# Doble click en Finder para ejecutar
# ══════════════════════════════════════════════════════════════

# Posicionarse en la carpeta donde está este archivo
cd "$(dirname "$0")"

echo "╔══════════════════════════════════════════════════════════╗"
echo "║  Simulación de Cargas Eléctricas — U. Cooperativa de CO ║"
echo "╚══════════════════════════════════════════════════════════╝"
echo ""

# ── Verificar Python 3 ────────────────────────────────────────
if command -v python3 &> /dev/null; then
    PYTHON=python3
elif command -v python &> /dev/null; then
    PYTHON=python
else
    echo "❌  Python 3 no encontrado."
    echo "    Instálelo desde: https://www.python.org/downloads/"
    echo ""
    read -p "Presione Enter para cerrar..."
    exit 1
fi

PY_VERSION=$($PYTHON --version 2>&1)
echo "✓  $PY_VERSION detectado"

# ── Instalar dependencias si faltan ───────────────────────────
echo "   Verificando dependencias (numpy, matplotlib, pillow)..."
$PYTHON -c "import numpy, matplotlib, PIL" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "   Instalando dependencias..."
    $PYTHON -m pip install --quiet numpy matplotlib pillow
    if [ $? -ne 0 ]; then
        echo "❌  Error al instalar dependencias."
        echo "    Ejecute manualmente: pip3 install numpy matplotlib pillow"
        read -p "Presione Enter para cerrar..."
        exit 1
    fi
fi
echo "✓  Dependencias listas"
echo ""

# ── Ejecutar simulación ───────────────────────────────────────
echo "   Iniciando simulación (puede tardar 3-8 minutos)..."
echo "   Los resultados se guardarán en: $(pwd)/outputs/"
echo ""
$PYTHON simulacion_cargas.py

if [ $? -eq 0 ]; then
    echo ""
    echo "✓  Simulación completada exitosamente."
    echo "   Abre la carpeta 'outputs/' para ver los resultados."
    echo ""
    # Abrir la carpeta outputs en Finder automáticamente
    open outputs/ 2>/dev/null || true
else
    echo ""
    echo "❌  La simulación terminó con error."
fi

read -p "Presione Enter para cerrar esta ventana..."
