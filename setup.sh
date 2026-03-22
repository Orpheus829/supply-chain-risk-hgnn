#!/bin/bash
# Setup script for Supply Chain Risk Prediction

echo "=========================================="
echo "Supply Chain Risk - Setup"
echo "=========================================="
echo ""

# Check Python version
python3 --version || { echo "Error: Python 3 not found"; exit 1; }

# Install dependencies
echo "[1/2] Installing Python dependencies..."
pip3 install -r requirements.txt --quiet

if [ $? -eq 0 ]; then
    echo "  ✓ Dependencies installed"
else
    echo "  ✗ Installation failed"
    exit 1
fi

# Test data loading
echo ""
echo "[2/2] Testing data loading..."
python3 -c "
import sys
sys.path.insert(0, 'src')
from data_loader import load_supply_chain_data
try:
    countries, dataset = load_supply_chain_data()
    print(f'  ✓ Loaded {len(countries)} countries, {len(dataset)} scenarios')
except Exception as e:
    print(f'  ✗ Error: {e}')
    sys.exit(1)
"

if [ $? -eq 0 ]; then
    echo ""
    echo "=========================================="
    echo "✓ Setup complete!"
    echo "=========================================="
    echo ""
    echo "Run the pipeline:"
    echo "  python3 main.py"
    echo ""
else
    echo "  ✗ Setup failed"
    exit 1
fi
