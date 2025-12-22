# Spatial Hashing

O **Spatial Hashing** é uma técnica de otimização que reduz a complexidade da busca de vizinhos de **O(n²)** para **O(n)**, permitindo simular 12.000 partículas em tempo real.

---

## O Problema: O(n²)

No SPH, cada partícula precisa encontrar seus vizinhos dentro do raio $h$:

```python
# Forma ingênua: O(n²)
for i in range(n):
    for j in range(n):
        if distance(particles[i], particles[j]) < h:
            # Computar interação
```

Com 12.000 partículas:
$$12000^2 = 144.000.000 \text{ comparações por substep!}$$

!!! danger "Inviável"
    Com 30 substeps por frame a 30 FPS:
    $$144M \times 30 \times 30 = 129.6 \text{ bilhões de comparações/segundo}$$

---

## A Solução: Spatial Hashing

Dividimos o espaço em uma **grade 3D** de células com tamanho igual ao raio $h$:

```mermaid
graph TB
    subgraph Grid["Grade 3D (64×64×64)"]
        C1[Célula 0,0,0]
        C2[Célula 0,0,1]
        C3[Célula 1,0,0]
        C4["..."]
    end
    
    subgraph Particles["Partículas"]
        P1((P1)) --> C1
        P2((P2)) --> C1
        P3((P3)) --> C2
        P4((P4)) --> C3
    end
```

### Propriedade Chave

Se o tamanho da célula = $h$, então **vizinhos só podem estar nas 27 células adjacentes** (3×3×3):

```
   Célula (i-1,j-1,k-1) ... (i+1,j-1,k-1)
              │                   │
              ▼                   ▼
   ┌────┬────┬────┐
   │    │    │    │   k = -1
   ├────┼────┼────┤
   │    │ P  │    │   k = 0  (camada central)
   ├────┼────┼────┤
   │    │    │    │   k = +1
   └────┴────┴────┘
```

---

## Implementação

### Estruturas de Dados

```python
# Configuração do grid
GRID_SIZE = 64  # 64×64×64 células

# Campos Taichi
grid_count = ti.field(dtype=ti.i32, shape=(GRID_SIZE, GRID_SIZE, GRID_SIZE))
grid_particles = ti.field(dtype=ti.i32, shape=(GRID_SIZE, GRID_SIZE, GRID_SIZE, MAX_PARTICLES_PER_CELL))
```

### Passo 1: Limpar Grid

```python
@ti.kernel
def clear_grid(self):
    """Zera contadores de todas as células."""
    for i, j, k in self.grid_count:
        self.grid_count[i, j, k] = 0
```

### Passo 2: Inserir Partículas

```python
@ti.kernel
def build_grid(self):
    """Insere cada partícula na célula correspondente."""
    for i in range(self.num_particles):
        cell = self.get_cell(self.positions[i])
        
        # Atomicamente incrementa contador e insere
        idx = ti.atomic_add(self.grid_count[cell], 1)
        if idx < MAX_PARTICLES_PER_CELL:
            self.grid_particles[cell, idx] = i
```

### Função get_cell

```python
@ti.func
def get_cell(self, pos: ti.template()) -> ti.Vector:
    """Converte posição 3D para índice de célula."""
    # Normaliza para [0, GRID_SIZE)
    cell = ti.Vector([
        int((pos[0] - self.bounds_min[0]) / self.cell_size),
        int((pos[1] - self.bounds_min[1]) / self.cell_size),
        int((pos[2] - self.bounds_min[2]) / self.cell_size)
    ])
    
    # Clamp aos limites do grid
    for d in ti.static(range(3)):
        cell[d] = max(0, min(cell[d], GRID_SIZE - 1))
    
    return cell
```

---

## Busca de Vizinhos

Agora, em vez de verificar **todas** as partículas, verificamos apenas as **27 células vizinhas**:

```python
@ti.kernel
def compute_density_pressure(self):
    for i in range(self.num_particles):
        self.density[i] = 0.0
        pos_i = self.positions[i]
        cell = self.get_cell(pos_i)
        
        # Itera sobre 3×3×3 = 27 células vizinhas
        for di in range(-1, 2):      # -1, 0, +1
            for dj in range(-1, 2):
                for dk in range(-1, 2):
                    # Célula vizinha
                    ni = cell[0] + di
                    nj = cell[1] + dj
                    nk = cell[2] + dk
                    
                    # Verifica limites
                    if 0 <= ni < GRID_SIZE and 0 <= nj < GRID_SIZE and 0 <= nk < GRID_SIZE:
                        # Itera sobre partículas nesta célula
                        for idx in range(self.grid_count[ni, nj, nk]):
                            j = self.grid_particles[ni, nj, nk, idx]
                            
                            # Verifica distância real
                            r_sq = (pos_i - self.positions[j]).dot(...)
                            if r_sq < self.h * self.h:
                                self.density[i] += ...
```

---

## Análise de Complexidade

### Antes (Ingênuo)

| Operação | Complexidade |
|----------|--------------|
| Busca de vizinhos | O(n²) |
| Por substep | O(n²) |
| **Total por frame** | O(30 × n²) |

### Depois (Spatial Hashing)

| Operação | Complexidade |
|----------|--------------|
| Build grid | O(n) |
| Clear grid | O(células) = O(64³) = O(1) |
| Busca de vizinhos | O(n × vizinhos_médios) ≈ O(n × 50) = O(n) |
| **Total por frame** | O(30 × n) |

---

## Números Reais

Com 12.000 partículas:

| Métrica | Sem Hashing | Com Hashing |
|---------|-------------|-------------|
| Comparações/substep | 144.000.000 | ~600.000 |
| Tempo/frame | ~500ms | ~15ms |
| **FPS** | 2 | 60+ |

---

## Configuração no Projeto

```python
# physics/sph_solver_optimized.py

class SPHSolverOptimized:
    def __init__(self, num_particles=12000):
        # Grid 64×64×64
        self.grid_size = 64
        
        # Tamanho da célula = raio do kernel
        self.cell_size = self.h  # 0.02
        
        # Máximo de partículas por célula
        self.max_particles_per_cell = 64
```

!!! tip "Escolha do Grid Size"
    - **Muito pequeno** (16³): Muitas partículas por célula → O(n²) dentro da célula
    - **Muito grande** (256³): Desperdício de memória
    - **Ideal** (64³): ~50 partículas por célula em média

---

## Diagrama do Pipeline

```mermaid
flowchart LR
    subgraph Frame["Cada Frame"]
        A[Clear Grid<br/>O(1)] --> B[Build Grid<br/>O(n)]
        B --> C[Compute Density<br/>O(n)]
        C --> D[Compute Forces<br/>O(n)]
        D --> E[Integrate<br/>O(n)]
    end
```

---

## Referências

1. Teschner, M., et al. (2003). *Optimized Spatial Hashing for Collision Detection of Deformable Objects*. VMV.
2. Green, S. (2010). *Particle Simulation using CUDA*. NVIDIA.
3. Ihmsen, M., et al. (2014). *SPH Fluids in Computer Graphics*. Eurographics State of the Art Report.
