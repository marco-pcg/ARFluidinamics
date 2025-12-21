============================================================
SPH SOLVER BENCHMARK
Comparing Original (O(n²)) vs Optimized (O(n)) Spatial Hashing
============================================================


############################################################
TESTING WITH 3000 PARTICLES
############################################################
[Taichi] version 1.7.4, llvm 15.0.1, commit b4b956fd, win, python 3.11.5
[Taichi] Starting on arch=cuda

==================================================
Benchmarking: Original (O(n²))
Particles: 3000, Frames: 50
==================================================
Loaded SPH config from: C:\ARFluidinamics\physics\sph_config.json
Initialization time: 0.32s
Warming up...
Running benchmark...
  Frame 20/50 - Current FPS: 97.4
  Frame 40/50 - Current FPS: 81.5

Results for Original (O(n²)):
  Total time: 0.64s
  Average FPS: 77.6
  ms/frame: 12.89
[Taichi] Starting on arch=cuda

==================================================
Benchmarking: Optimized (O(n))
Particles: 3000, Frames: 50
==================================================
Loaded SPH config from: C:\ARFluidinamics\physics\sph_config.json
[Optimized SPH] Grid: 64x64x64, Cell size: 0.020
Initialization time: 0.30s
Warming up...
Running benchmark...
  Frame 20/50 - Current FPS: 39.6
  Frame 40/50 - Current FPS: 41.0

Results for Optimized (O(n)):
  Total time: 1.23s
  Average FPS: 40.6
  ms/frame: 24.62

Speedup: 0.52x


############################################################
TESTING WITH 5000 PARTICLES
############################################################

==================================================
Benchmarking: Original (O(n²))
Particles: 5000, Frames: 50
==================================================
Loaded SPH config from: C:\ARFluidinamics\physics\sph_config.json
Initialization time: 1.08s
Warming up...
Running benchmark...
  Frame 20/50 - Current FPS: 32.1
  Frame 40/50 - Current FPS: 33.4

Results for Original (O(n²)):
  Total time: 1.48s
  Average FPS: 33.7
  ms/frame: 29.69

==================================================
Benchmarking: Optimized (O(n))
Particles: 5000, Frames: 50
==================================================
Loaded SPH config from: C:\ARFluidinamics\physics\sph_config.json
[Optimized SPH] Grid: 64x64x64, Cell size: 0.020
Initialization time: 1.29s
Warming up...
Running benchmark...
  Frame 20/50 - Current FPS: 61.3
  Frame 40/50 - Current FPS: 58.6

Results for Optimized (O(n)):
  Total time: 0.86s
  Average FPS: 58.3
  ms/frame: 17.17

Speedup: 1.73x


############################################################
TESTING WITH 10000 PARTICLES
############################################################

==================================================
Benchmarking: Original (O(n²))
Particles: 10000, Frames: 50
==================================================
Loaded SPH config from: C:\ARFluidinamics\physics\sph_config.json
Initialization time: 0.90s
Warming up...
Running benchmark...
  Frame 20/50 - Current FPS: 23.9
  Frame 40/50 - Current FPS: 18.1

Results for Original (O(n²)):
  Total time: 2.89s
  Average FPS: 17.3
  ms/frame: 57.70

==================================================
Benchmarking: Optimized (O(n))
Particles: 10000, Frames: 50
==================================================
Loaded SPH config from: C:\ARFluidinamics\physics\sph_config.json
[Optimized SPH] Grid: 64x64x64, Cell size: 0.020
Initialization time: 1.63s
Warming up...
Running benchmark...
  Frame 20/50 - Current FPS: 61.5
  Frame 40/50 - Current FPS: 58.2

Results for Optimized (O(n)):
  Total time: 0.86s
  Average FPS: 57.9
  ms/frame: 17.28

Speedup: 3.34x


############################################################
TESTING WITH 15000 PARTICLES
############################################################

==================================================
Benchmarking: Original (O(n²))
Particles: 15000, Frames: 50
==================================================
Loaded SPH config from: C:\ARFluidinamics\physics\sph_config.json
Initialization time: 0.89s
Warming up...
Running benchmark...
  Frame 20/50 - Current FPS: 12.2
  Frame 40/50 - Current FPS: 8.7

Results for Original (O(n²)):
  Total time: 6.11s
  Average FPS: 8.2
  ms/frame: 122.20

==================================================
Benchmarking: Optimized (O(n))
Particles: 15000, Frames: 50
==================================================
Loaded SPH config from: C:\ARFluidinamics\physics\sph_config.json
[Optimized SPH] Grid: 64x64x64, Cell size: 0.020
Initialization time: 2.54s
Warming up...
Running benchmark...
  Frame 20/50 - Current FPS: 58.1
  Frame 40/50 - Current FPS: 58.0

Results for Optimized (O(n)):
  Total time: 0.87s
  Average FPS: 57.7
  ms/frame: 17.34

Speedup: 7.05x


############################################################
TESTING WITH 20000 PARTICLES
############################################################

==================================================
Benchmarking: Original (O(n²))
Particles: 20000, Frames: 50
==================================================
Loaded SPH config from: C:\ARFluidinamics\physics\sph_config.json
Initialization time: 0.98s
Warming up...
Running benchmark...
  Frame 20/50 - Current FPS: 7.6
  Frame 40/50 - Current FPS: 5.1

Results for Original (O(n²)):
  Total time: 10.35s
  Average FPS: 4.8
  ms/frame: 207.08

==================================================
Benchmarking: Optimized (O(n))
Particles: 20000, Frames: 50
==================================================
Loaded SPH config from: C:\ARFluidinamics\physics\sph_config.json
[Optimized SPH] Grid: 64x64x64, Cell size: 0.020
Initialization time: 4.16s
Warming up...
Running benchmark...
  Frame 20/50 - Current FPS: 43.9
  Frame 40/50 - Current FPS: 48.6

Results for Optimized (O(n)):
  Total time: 1.00s
  Average FPS: 49.9
  ms/frame: 20.04

Speedup: 10.33x


======================================================================
SUMMARY
======================================================================
 Particles | Original FPS | Optimized FPS |    Speedup
----------------------------------------------------------------------
      3000 |         77.6 |          40.6 |      0.52x
      5000 |         33.7 |          58.3 |      1.73x
     10000 |         17.3 |          57.9 |      3.34x
     15000 |          8.2 |          57.7 |      7.05x
     20000 |          4.8 |          49.9 |     10.33x
======================================================================