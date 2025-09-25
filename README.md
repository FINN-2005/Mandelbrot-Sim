# Mandelbrot-Sim
Simulating the 2D Mandlebrot set in pygame (CPU and GPU) with Numpy and Cupy.

## Requirements
Install numpy pygame-ce
```bash
pip install numpy pygame-ce
```
additionally, if you have the nvidia cuda toolkit, install cupy
```bash
pip install cupy-cuda12x    # change for your cuda toolkit version
```

## Run
1. Numpy only (CPU)
```bash
python mandle.py
```
2. Cupy (CPU + GPU)
```bash
python mandle_cupy.py
```

## Keys
Use `Up` and `Down` arrow keys to change mandle brot function iteration limit (Higher Valuse --> more detail, harder to process).
Use `Left` and `Right` arrow keys to rotate the shape to get a trippy effect.