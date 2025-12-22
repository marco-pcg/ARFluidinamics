# Algoritmo SPH

O **SPH (Smoothed Particle Hydrodynamics)** é um método lagrangiano para simular fluidos representando-os como partículas que interagem entre si.

---

## Equações de Navier-Stokes

O SPH discretiza as equações de Navier-Stokes, que governam o movimento de fluidos:

$$
\rho \frac{D\mathbf{v}}{Dt} = -\nabla P + \mu \nabla^2 \mathbf{v} + \mathbf{f}_{ext}
$$

Onde:
- $\rho$ = densidade
- $\mathbf{v}$ = velocidade
- $P$ = pressão
- $\mu$ = viscosidade
- $\mathbf{f}_{ext}$ = forças externas (gravidade)

---

## Pipeline do SPH

Cada timestep do SPH executa os seguintes passos:

```mermaid
flowchart TB
    subgraph Step["Um Timestep SPH"]
        A[1. Build Grid<br/>Spatial Hashing] --> B[2. Compute Density<br/>ρ = Σ m W]
        B --> C[3. Compute Pressure<br/>P = k(ρ - ρ₀)]
        C --> D[4. Compute Forces<br/>Pressão + Viscosidade]
        D --> E[5. Integrate<br/>Euler]
        E --> F[6. Boundary<br/>Collision]
    end
```

---

## Passo 1: Densidade

A densidade de cada partícula é calculada somando a contribuição de todos os vizinhos:

$$
\rho_i = \sum_j m_j W(\mathbf{r}_i - \mathbf{r}_j, h)
$$

```python
@ti.kernel
def compute_density_pressure(self):
    for i in range(self.num_particles):
        self.density[i] = 0.0
        pos_i = self.positions[i]
        cell = self.get_cell(pos_i)
        
        # Itera sobre células vizinhas (3x3x3)
        for di in range(-1, 2):
            for dj in range(-1, 2):
                for dk in range(-1, 2):
                    neighbor_cell = cell + ti.Vector([di, dj, dk])
                    
                    # Itera sobre partículas na célula
                    for idx in range(self.grid_count[neighbor_cell]):
                        j = self.grid_particles[neighbor_cell, idx]
                        
                        r = pos_i - self.positions[j]
                        r_sq = r.dot(r)
                        
                        if r_sq < self.h * self.h:
                            self.density[i] += self.mass * self.poly6_kernel(r_sq)
        
        # Pressão: P = k(ρ - ρ₀)
        self.pressure[i] = self.k * (self.density[i] - self.rho0)
```

!!! info "Kernel Poly6"
    Usamos o kernel **Poly6** para densidade porque ele é suave e simétrico.

---

## Passo 2: Pressão

A pressão é calculada usando a equação de estado:

$$
P = k (\rho - \rho_0)
$$

Onde:
- $k$ = constante de rigidez (400 no projeto)
- $\rho_0$ = densidade de repouso (1000 kg/m³ para água)

!!! tip "Física"
    - $\rho > \rho_0$: Partículas muito próximas → pressão positiva → repulsão
    - $\rho < \rho_0$: Partículas muito distantes → pressão negativa → atração

---

## Passo 3: Forças

As forças são divididas em três componentes:

### Força de Pressão

$$
\mathbf{f}_i^{pressure} = -\sum_j m_j \frac{P_i + P_j}{2\rho_j} \nabla W_{spiky}(\mathbf{r}_i - \mathbf{r}_j, h)
$$

```python
# Força de pressão
r_len = ti.sqrt(r_sq)
if r_len > 0:
    pressure_force = -self.mass * (self.pressure[i] + self.pressure[j]) \
                     / (2.0 * self.density[j]) * self.spiky_gradient(r, r_len)
    f_pressure += pressure_force
```

!!! warning "Kernel Spiky"
    Usamos o kernel **Spiky** para pressão porque seu gradiente tem um "pico" que evita que partículas se sobreponham.

### Força de Viscosidade

$$
\mathbf{f}_i^{viscosity} = \mu \sum_j m_j \frac{\mathbf{v}_j - \mathbf{v}_i}{\rho_j} \nabla^2 W_{visc}(\mathbf{r}_i - \mathbf{r}_j, h)
$$

```python
# Força de viscosidade
viscosity_force = self.mu * self.mass * \
    (self.velocities[j] - self.velocities[i]) / self.density[j] * \
    self.viscosity_laplacian(r_len)
f_viscosity += viscosity_force
```

### Gravidade

$$
\mathbf{f}_i^{gravity} = \rho_i \mathbf{g}
$$

```python
# Gravidade (constante no frame mundial)
f_gravity = self.density[i] * self.gravity
```

### Força Total

```python
self.forces[i] = f_pressure + f_viscosity + f_gravity
```

---

## Passo 4: Integração

Usamos integração de Euler semi-implícita:

$$
\mathbf{v}_{new} = \mathbf{v}_{old} + \Delta t \frac{\mathbf{f}}{\rho}
$$

$$
\mathbf{x}_{new} = \mathbf{x}_{old} + \Delta t \cdot \mathbf{v}_{new}
$$

```python
@ti.kernel
def integrate(self):
    for i in range(self.num_particles):
        # Aceleração = Força / Densidade
        if self.density[i] > 0:
            accel = self.forces[i] / self.density[i]
        else:
            accel = ti.Vector([0.0, 0.0, 0.0])
        
        # Atualiza velocidade (com damping)
        self.velocities[i] = (self.velocities[i] + self.dt * accel) * self.damping
        
        # Atualiza posição
        self.positions[i] += self.dt * self.velocities[i]
```

!!! info "Damping"
    O fator `damping = 0.8` simula perda de energia por atrito e estabiliza a simulação.

---

## Passo 5: Condições de Contorno

Partículas são mantidas dentro do cubo com colisão nas paredes:

```python
# Colisão com paredes
for dim in ti.static(range(3)):
    if self.positions[i][dim] < self.bounds_min[dim]:
        self.positions[i][dim] = self.bounds_min[dim]
        self.velocities[i][dim] *= -0.5  # Reflete com perda de energia
    
    if self.positions[i][dim] > self.bounds_max[dim]:
        self.positions[i][dim] = self.bounds_max[dim]
        self.velocities[i][dim] *= -0.5
```

---

## Substeps

Para estabilidade, cada frame executa **múltiplos substeps**:

```python
def step(self):
    """Um frame de simulação."""
    for _ in range(self.substeps):  # 30 substeps
        self.clear_grid()
        self.build_grid()
        self.compute_density_pressure()
        self.compute_forces()
        self.integrate()
```

!!! warning "Estabilidade"
    Com `dt = 0.0003` e `substeps = 30`, o timestep efetivo por frame é:
    
    $$\Delta t_{total} = 30 \times 0.0003 = 0.009s$$
    
    Isso é ~9ms de tempo simulado por frame real (~30fps).

---

## Parâmetros do Projeto

| Parâmetro | Valor | Significado |
|-----------|-------|-------------|
| `num_particles` | 12000 | Quantidade de partículas |
| `dt` | 0.0003 | Timestep por substep |
| `substeps` | 30 | Substeps por frame |
| `h` | 0.020 | Raio do kernel (smoothing length) |
| `k` | 400 | Rigidez da pressão |
| `mu` | 1000 | Viscosidade |
| `rho0` | 1000 | Densidade de repouso (água) |
| `damping` | 0.8 | Fator de amortecimento |

---

## Aprofundamento Teórico

### Formulação SPH

O SPH é um método de discretização espacial baseado em partículas, onde qualquer propriedade contínua $A$ pode ser aproximada por uma soma ponderada sobre partículas vizinhas. De acordo com Koschier et al. (2019):

$$
A(\mathbf{r}) = \sum_j \frac{m_j}{\rho_j} A_j W(\mathbf{r} - \mathbf{r}_j, h)
$$

Esta formulação permite calcular:
- **Densidade** (somando massas)
- **Gradientes** (usando gradiente do kernel)
- **Laplacianos** (usando laplaciano do kernel)

### Kernels Otimizados para Gráficos

O trabalho de Müller et al. (2003) foi fundamental para adaptar o SPH para aplicações interativas em computação gráfica. As principais contribuições incluíram:

1. **Kernel Poly6** para estimativa de densidade - suave e simétrico
2. **Kernel Spiky** para força de pressão - evita clustering de partículas
3. **Kernels separados** para diferentes quantidades físicas

### Aceleração GPU

Implementações modernas de SPH, como discutido em Harada (2007), utilizam GPUs para acelerar os cálculos:

- **Paralelização**: Cada partícula é processada independentemente
- **Spatial Hashing**: Reduz busca de vizinhos de O(n²) para O(n)
- **Memória compartilhada**: Otimiza acesso a dados de vizinhos

O framework Taichi usado neste projeto abstrai essas otimizações, permitindo código Python que compila para CUDA/OpenGL.

### Estabilidade Numérica

Para garantir estabilidade, o timestep deve satisfazer a condição CFL (Courant-Friedrichs-Lewy):

$$
\Delta t \leq \frac{h}{c}
$$

Onde $c$ é a velocidade do som no fluido. No projeto usamos `dt = 0.0003` com `substeps = 30` para garantir estabilidade.

---

## Referências

1. Müller, M., Charypar, D., & Gross, M. (2003). *Particle-based fluid simulation for interactive applications*. Eurographics/SIGGRAPH Symposium on Computer Animation. [PDF](https://matthias-research.github.io/pages/publications/sca03.pdf)

2. Koschier, D., Bender, J., Solenthaler, B., & Teschner, M. (2019). *Smoothed Particle Hydrodynamics Techniques for the Physics Based Simulation of Fluids and Solids*. Eurographics Tutorial. [arXiv:2009.06944](https://arxiv.org/abs/2009.06944)

3. Harada, T., Koshizuka, S., & Kawaguchi, Y. (2007). *Smoothed Particle Hydrodynamics on GPUs*. Computer Graphics International.

4. Monaghan, J. J. (1992). *Smoothed Particle Hydrodynamics*. Annual Review of Astronomy and Astrophysics, 30(1), 543-574.
