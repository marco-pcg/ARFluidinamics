"""
SPH Solver Benchmark
Compare performance between original O(n²) and optimized O(n) spatial hashing solver.
"""

import time
import sys

def benchmark_solver(solver_class, name: str, num_particles: int, num_frames: int = 100):
    """Benchmark a solver and return average FPS."""
    print(f"\n{'='*50}")
    print(f"Benchmarking: {name}")
    print(f"Particles: {num_particles}, Frames: {num_frames}")
    print('='*50)
    
    # Create solver
    start_init = time.time()
    solver = solver_class(num_particles=num_particles)
    init_time = time.time() - start_init
    print(f"Initialization time: {init_time:.2f}s")
    
    # Warmup (first frame compiles kernels)
    print("Warming up...")
    solver.step()
    
    # Benchmark
    print("Running benchmark...")
    start = time.time()
    
    for i in range(num_frames):
        solver.step()
        if (i + 1) % 20 == 0:
            elapsed = time.time() - start
            fps = (i + 1) / elapsed
            print(f"  Frame {i+1}/{num_frames} - Current FPS: {fps:.1f}")
    
    total_time = time.time() - start
    avg_fps = num_frames / total_time
    ms_per_frame = (total_time / num_frames) * 1000
    
    print(f"\nResults for {name}:")
    print(f"  Total time: {total_time:.2f}s")
    print(f"  Average FPS: {avg_fps:.1f}")
    print(f"  ms/frame: {ms_per_frame:.2f}")
    
    return avg_fps, ms_per_frame


def main():
    print("\n" + "="*60)
    print("SPH SOLVER BENCHMARK")
    print("Comparing Original (O(n²)) vs Optimized (O(n)) Spatial Hashing")
    print("="*60)
    
    # Test configurations
    particle_counts = [3000, 5000, 10000, 15000, 20000]
    num_frames = 50
    
    results = []
    
    for num_particles in particle_counts:
        print(f"\n\n{'#'*60}")
        print(f"TESTING WITH {num_particles} PARTICLES")
        print('#'*60)
        
        # Import solvers (do this inside loop to reset Taichi state)
        # Original solver
        try:
            from sph_solver import SPHSolver3D
            fps_orig, ms_orig = benchmark_solver(SPHSolver3D, "Original (O(n²))", 
                                                  num_particles, num_frames)
        except Exception as e:
            print(f"Original solver failed: {e}")
            fps_orig, ms_orig = 0, 0
        
        # Optimized solver
        try:
            from sph_solver_optimized import SPHSolverOptimized
            fps_opt, ms_opt = benchmark_solver(SPHSolverOptimized, "Optimized (O(n))", 
                                                num_particles, num_frames)
        except Exception as e:
            print(f"Optimized solver failed: {e}")
            fps_opt, ms_opt = 0, 0
        
        # Calculate speedup
        if fps_orig > 0:
            speedup = fps_opt / fps_orig
        else:
            speedup = 0
        
        results.append({
            'particles': num_particles,
            'fps_original': fps_orig,
            'fps_optimized': fps_opt,
            'speedup': speedup
        })
        
        print(f"\nSpeedup: {speedup:.2f}x")
    
    # Print summary table
    print("\n\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print(f"{'Particles':>10} | {'Original FPS':>12} | {'Optimized FPS':>13} | {'Speedup':>10}")
    print("-"*70)
    
    for r in results:
        print(f"{r['particles']:>10} | {r['fps_original']:>12.1f} | {r['fps_optimized']:>13.1f} | {r['speedup']:>9.2f}x")
    
    print("="*70)
    print("\nBenchmark complete!")


if __name__ == "__main__":
    main()
