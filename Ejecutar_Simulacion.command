#!/bin/bash
# Simulacion de Cargas Electricas — Proyecto Fisica III
# Doble click en Finder para ejecutar

cd "$(dirname "$0")"

if command -v python3 &> /dev/null; then
    PYTHON=python3
elif command -v python &> /dev/null; then
    PYTHON=python
else
    osascript -e 'display dialog "Python 3 no encontrado.\nInstalelo desde python.org" buttons {"OK"} with icon stop'
    exit 1
fi

$PYTHON -c "import numpy, matplotlib, PIL" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "Instalando dependencias..."
    $PYTHON -m pip install --quiet numpy matplotlib pillow
fi

$PYTHON simulacion_cargas.py