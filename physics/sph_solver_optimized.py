"""
SPH (Smoothed Particle Hydrodynamics) Fluid Solver - Optimized Version
GPU-accelerated using Taichi with Spatial Hashing for O(n) neighbor search.
"""

import taichi as ti
import numpy as np
import json
import os

# Initialize Taichi with GPU backend
ti.init(arch=ti.gpu)


@ti.data_oriented
class SPHSolverOptimized:
    """
    Optimized SPH fluid dynamics solver using Spatial Hashing.
    
    Instead of O(n²) neighbor search, particles are sorted into a grid,
    allowing O(n) lookups by only checking adjacent cells.
    """
    
    def __init__(
        self,
        num_particles: int = 3000,
        particle_radius: float = 0.008,
    ):
        self.num_particles = num_particles
        self.particle_radius = particle_radius
        
        # SPH Parameters
        self.h = 0.04  # Smoothing radius
        self.mass = 1.0
        self.rho0 = 300.0
        self.k = 200.0
        self.mu = 100.0
        self.dt = 0.0002
        self.substeps = 5
        self.damping = 0.3
        
        # Load config
        self._load_config()
        
        # Spatial hashing parameters
        self.cell_size = self.h  # Cell size = kernel radius
        self.grid_size = 64  # 64x64x64 grid
        self.max_particles_per_cell = 64
        
        # Gravity and bounds
        self.gravity = ti.Vector.field(3, dtype=ti.f32, shape=())
        self.gravity[None] = ti.Vector([0.0, -9.81, 0.0])
        
        self.bounds_min = ti.Vector.field(3, dtype=ti.f32, shape=())
        self.bounds_max = ti.Vector.field(3, dtype=ti.f32, shape=())
        self.bounds_min[None] = ti.Vector([0.1, 0.1, 0.1])
        self.bounds_max[None] = ti.Vector([0.9, 0.9, 0.9])
        
        # Particle fields
        self.positions = ti.Vector.field(3, dtype=ti.f32, shape=num_particles)
        self.velocities = ti.Vector.field(3, dtype=ti.f32, shape=num_particles)
        self.forces = ti.Vector.field(3, dtype=ti.f32, shape=num_particles)
        self.densities = ti.field(dtype=ti.f32, shape=num_particles)
        self.pressures = ti.field(dtype=ti.f32, shape=num_particles)
        
        # Spatial hash grid: stores particle indices in each cell
        # grid_particles[cell_x, cell_y, cell_z, slot] = particle_index
        self.grid_particles = ti.field(dtype=ti.i32, 
                                        shape=(self.grid_size, self.grid_size, 
                                               self.grid_size, self.max_particles_per_cell))
        # Count of particles in each cell
        self.grid_count = ti.field(dtype=ti.i32,
                                   shape=(self.grid_size, self.grid_size, self.grid_size))
        
        # Precompute kernel coefficients
        self.poly6_coeff = 315.0 / (64.0 * np.pi * self.h ** 9)
        self.spiky_coeff = -45.0 / (np.pi * self.h ** 6)
        self.visc_coeff = 45.0 / (np.pi * self.h ** 6)
        
        # Initialize
        self._init_particles()
        
        print(f"[Optimized SPH] Grid: {self.grid_size}x{self.grid_size}x{self.grid_size}, "
              f"Cell size: {self.cell_size:.3f}")
    
    @ti.func
    def get_cell(self, pos: ti.template()) -> ti.template():
        """Convert position to grid cell index."""
        cell = ti.Vector([0, 0, 0], dt=ti.i32)
        for d in ti.static(range(3)):
            cell[d] = int(ti.floor(pos[d] / self.cell_size))
            cell[d] = ti.max(0, ti.min(cell[d], self.grid_size - 1))
        return cell
    
    @ti.kernel
    def clear_grid(self):
        """Clear the spatial hash grid."""
        for i, j, k in self.grid_count:
            self.grid_count[i, j, k] = 0
    
    @ti.kernel
    def build_grid(self):
        """Insert particles into spatial hash grid."""
        for p in range(self.num_particles):
            cell = self.get_cell(self.positions[p])
            idx = ti.atomic_add(self.grid_count[cell[0], cell[1], cell[2]], 1)
            if idx < self.max_particles_per_cell:
                self.grid_particles[cell[0], cell[1], cell[2], idx] = p
    
    @ti.kernel
    def _init_particles(self):
        """Initialize particles in a 3D grid pattern."""
        spacing = self.h * 0.6
        particles_per_dim = int(ti.ceil(self.num_particles ** (1.0/3.0)))
        
        for i in range(self.num_particles):
            ix = i % particles_per_dim
            iy = (i // particles_per_dim) % particles_per_dim
            iz = i // (particles_per_dim * particles_per_dim)
            
            x = 0.2 + ix * spacing
            y = 0.3 + iy * spacing
            z = 0.3 + iz * spacing
            
            self.positions[i] = ti.Vector([x, y, z])
            self.velocities[i] = ti.Vector([0.0, 0.0, 0.0])
            self.forces[i] = ti.Vector([0.0, 0.0, 0.0])
            self.densities[i] = self.rho0
            self.pressures[i] = 0.0
    
    @ti.func
    def poly6_kernel(self, r_sq: ti.f32) -> ti.f32:
        """Poly6 kernel for density estimation."""
        result = 0.0
        h_sq = self.h * self.h
        if r_sq < h_sq:
            diff = h_sq - r_sq
            result = self.poly6_coeff * diff * diff * diff
        return result
    
    @ti.func
    def spiky_gradient(self, r: ti.template(), r_len: ti.f32) -> ti.template():
        """Spiky kernel gradient for pressure force."""
        result = ti.Vector([0.0, 0.0, 0.0])
        if 0.0 < r_len < self.h:
            diff = self.h - r_len
            result = self.spiky_coeff * diff * diff * (r / r_len)
        return result
    
    @ti.func
    def viscosity_laplacian(self, r_len: ti.f32) -> ti.f32:
        """Viscosity kernel laplacian."""
        result = 0.0
        if 0.0 < r_len < self.h:
            result = self.visc_coeff * (self.h - r_len)
        return result
    
    @ti.kernel
    def compute_density_pressure(self):
        """Compute density using spatial hashing (O(n) instead of O(n²))."""
        for i in range(self.num_particles):
            pos_i = self.positions[i]
            cell = self.get_cell(pos_i)
            density = 0.0
            
            # Only check 27 neighboring cells (3x3x3)
            for di in ti.static(range(-1, 2)):
                for dj in ti.static(range(-1, 2)):
                    for dk in ti.static(range(-1, 2)):
                        ni = cell[0] + di
                        nj = cell[1] + dj
                        nk = cell[2] + dk
                        
                        if 0 <= ni < self.grid_size and \
                           0 <= nj < self.grid_size and \
                           0 <= nk < self.grid_size:
                            
                            for slot in range(self.grid_count[ni, nj, nk]):
                                j = self.grid_particles[ni, nj, nk, slot]
                                r = pos_i - self.positions[j]
                                r_sq = r.dot(r)
                                density += self.mass * self.poly6_kernel(r_sq)
            
            self.densities[i] = density
            self.pressures[i] = ti.max(self.k * (density - self.rho0), 0.0)
    
    @ti.kernel
    def compute_forces(self):
        """Compute forces using spatial hashing (O(n) instead of O(n²))."""
        for i in range(self.num_particles):
            pos_i = self.positions[i]
            vel_i = self.velocities[i]
            cell = self.get_cell(pos_i)
            pressure_force = ti.Vector([0.0, 0.0, 0.0])
            viscosity_force = ti.Vector([0.0, 0.0, 0.0])
            
            # Only check 27 neighboring cells
            for di in ti.static(range(-1, 2)):
                for dj in ti.static(range(-1, 2)):
                    for dk in ti.static(range(-1, 2)):
                        ni = cell[0] + di
                        nj = cell[1] + dj
                        nk = cell[2] + dk
                        
                        if 0 <= ni < self.grid_size and \
                           0 <= nj < self.grid_size and \
                           0 <= nk < self.grid_size:
                            
                            for slot in range(self.grid_count[ni, nj, nk]):
                                j = self.grid_particles[ni, nj, nk, slot]
                                if i != j:
                                    r = pos_i - self.positions[j]
                                    r_len = r.norm()
                                    
                                    if r_len > 0.0 and r_len < self.h:
                                        # Pressure force
                                        avg_p = (self.pressures[i] + self.pressures[j]) / 2.0
                                        pressure_force -= self.mass * avg_p / self.densities[j] * \
                                                         self.spiky_gradient(r, r_len)
                                        
                                        # Viscosity force
                                        vel_diff = self.velocities[j] - vel_i
                                        viscosity_force += self.mu * self.mass * vel_diff / \
                                                          self.densities[j] * self.viscosity_laplacian(r_len)
            
            gravity = self.gravity[None] * self.densities[i]
            self.forces[i] = pressure_force + viscosity_force + gravity
    
    @ti.kernel
    def integrate(self):
        """Euler integration and boundary handling."""
        for i in range(self.num_particles):
            self.velocities[i] += self.dt * self.forces[i] / self.densities[i]
            self.positions[i] += self.dt * self.velocities[i]
            
            bmin = self.bounds_min[None]
            bmax = self.bounds_max[None]
            
            # X boundaries
            if self.positions[i][0] < bmin[0]:
                self.positions[i][0] = bmin[0]
                self.velocities[i][0] *= -self.damping
            elif self.positions[i][0] > bmax[0]:
                self.positions[i][0] = bmax[0]
                self.velocities[i][0] *= -self.damping
            
            # Y boundaries
            if self.positions[i][1] < bmin[1]:
                self.positions[i][1] = bmin[1]
                self.velocities[i][1] *= -self.damping
            elif self.positions[i][1] > bmax[1]:
                self.positions[i][1] = bmax[1]
                self.velocities[i][1] *= -self.damping
            
            # Z boundaries
            if self.positions[i][2] < bmin[2]:
                self.positions[i][2] = bmin[2]
                self.velocities[i][2] *= -self.damping
            elif self.positions[i][2] > bmax[2]:
                self.positions[i][2] = bmax[2]
                self.velocities[i][2] *= -self.damping
    
    def step(self):
        """Perform one simulation step with spatial hashing."""
        for _ in range(self.substeps):
            # Rebuild spatial hash grid each substep
            self.clear_grid()
            self.build_grid()
            self.compute_density_pressure()
            self.compute_forces()
            self.integrate()
    
    def set_gravity(self, gx: float, gy: float, gz: float):
        """Set 3D gravity vector."""
        self.gravity[None] = ti.Vector([gx, gy, gz])
    
    def set_bounds(self, min_x: float, min_y: float, min_z: float,
                   max_x: float, max_y: float, max_z: float):
        """Set 3D container bounds."""
        self.bounds_min[None] = ti.Vector([min_x, min_y, min_z])
        self.bounds_max[None] = ti.Vector([max_x, max_y, max_z])
    
    def get_positions_numpy(self) -> np.ndarray:
        """Get particle positions as numpy array."""
        return self.positions.to_numpy()
    
    def get_velocities_numpy(self) -> np.ndarray:
        """Get particle velocities as numpy array."""
        return self.velocities.to_numpy()
    
    def get_bounds(self) -> tuple:
        """Get current container bounds."""
        bmin = self.bounds_min[None]
        bmax = self.bounds_max[None]
        return (bmin[0], bmin[1], bmin[2], bmax[0], bmax[1], bmax[2])
    
    def reset(self):
        """Reset simulation to initial state."""
        self._init_particles()
    
    def _load_config(self):
        """Load parameters from sph_config.json if it exists."""
        config_path = os.path.join(os.path.dirname(__file__), "sph_config.json")
        if os.path.exists(config_path):
            try:
                with open(config_path, 'r') as f:
                    config = json.load(f)
                
                if 'mu' in config:
                    self.mu = float(config['mu'])
                if 'k' in config:
                    self.k = float(config['k'])
                if 'dt' in config:
                    self.dt = float(config['dt'])
                if 'substeps' in config:
                    self.substeps = int(config['substeps'])
                if 'damping' in config:
                    self.damping = float(config['damping'])
                if 'h' in config:
                    self.h = float(config['h'])
                if 'rho0' in config:
                    self.rho0 = float(config['rho0'])
                
                print(f"Loaded SPH config from: {config_path}")
            except Exception as e:
                print(f"Could not load config: {e}")
    
    def save_config(self, path: str = None):
        """Save current parameters to JSON config file."""
        if path is None:
            path = os.path.join(os.path.dirname(__file__), "sph_config.json")
        
        config = {
            'mu': self.mu,
            'k': self.k,
            'dt': self.dt,
            'substeps': self.substeps,
            'damping': self.damping,
            'h': self.h,
            'rho0': self.rho0
        }
        
        with open(path, 'w') as f:
            json.dump(config, f, indent=2)
        
        print(f"Config saved to: {path}")
