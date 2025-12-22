# Simulação de Fluidos

A simulação de fluidos no AR Fluidinamics usa o método **SPH (Smoothed Particle Hydrodynamics)** para simular milhares de partículas de água em tempo real.

---

## O que é Simulação de Fluidos?

Simulação de fluidos é a representação computacional do comportamento de líquidos e gases. Existem duas abordagens principais:

```mermaid
graph TB
    subgraph Eulerian["Método Euleriano (Grid)"]
        G1[Campo de<br/>velocidade] --> G2[Divisão em<br/>células fixas]
        G2 --> G3[Resolve<br/>equações no grid]
    end
    
    subgraph Lagrangian["Método Lagrangiano (Partículas)"]
        P1[Partículas<br/>individuais] --> P2[Movimento<br/>livre]
        P2 --> P3[Interação<br/>entre vizinhos]
    end
    
    Lagrangian --> SPH["SPH ✓"]
```

| Método | Vantagens | Desvantagens |
|--------|-----------|--------------|
| **Euleriano** | Bom para fluidos incompressíveis | Difícil de rastrear superfícies livres |
| **Lagrangiano** | Natural para splash, spray | Busca de vizinhos custosa |

---

## Por que SPH?

O **SPH** é ideal para nosso caso de uso:

!!! success "Vantagens do SPH para AR"
    - **Visual**: Partículas são fáceis de renderizar
    - **Interativo**: Responde bem a forças externas (mãos)
    - **GPU**: Altamente paralelizável
    - **Superfície livre**: Natural para água "solta" no cubo

---

## História do SPH

O SPH foi inventado em **1977** por dois grupos independentes:

- **Gingold & Monaghan** - Para simular estrelas e galáxias
- **Lucy** - Para astrofísica computacional

Em **2003**, Müller et al. adaptaram o SPH para **fluidos interativos** em computação gráfica, introduzindo os kernels que usamos hoje.

```mermaid
timeline
    title Evolução do SPH
    1977 : Gingold & Monaghan inventam SPH
         : Aplicação: Astrofísica
    1992 : Monaghan adapta para fluidos
         : Primeiro uso em simulação de água
    2003 : Müller et al. publicam<br/>"Particle-based fluid simulation"
         : Kernels Poly6 e Spiky
    2010+ : GPU acceleration (CUDA, OpenCL)
         : Milhões de partículas em tempo real
    2020+ : Taichi, Warp, etc.
         : DSLs para física
```

---

## Conceitos Fundamentais

### Partículas

No SPH, o fluido é representado por **partículas** com propriedades:

```python
@dataclass
class Particle:
    position: np.array  # [x, y, z]
    velocity: np.array  # [vx, vy, vz]
    density: float      # ρ (rho)
    pressure: float     # P
    force: np.array     # [fx, fy, fz]
    mass: float = 1.0   # m (constante)
```

### Kernel (Núcleo de Suavização)

O **kernel** define como partículas "sentem" umas às outras:

$$
A(\mathbf{r}) = \sum_j m_j \frac{A_j}{\rho_j} W(\mathbf{r} - \mathbf{r}_j, h)
$$

Onde:
- $A$ = propriedade sendo calculada (densidade, pressão, etc.)
- $W$ = função kernel
- $h$ = raio de suporte (smoothing length)

```mermaid
graph LR
    C((Partícula<br/>central)) --> R[Raio h]
    R --> V1((Vizinho 1))
    R --> V2((Vizinho 2))
    R --> V3((Vizinho 3))
    
    style C fill:#00ff00
    style V1 fill:#ffff00
    style V2 fill:#ffff00
    style V3 fill:#ffff00
```

---

## Próximos Passos

- [Algoritmo SPH](sph.md) - Equações e implementação
- [Funções Kernel](kernels.md) - Poly6, Spiky, Viscosidade
- [Spatial Hashing](spatial-hashing.md) - Otimização O(n²) → O(n)
