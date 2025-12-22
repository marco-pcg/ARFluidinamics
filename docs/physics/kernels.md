# Funções Kernel

As **funções kernel** (ou núcleos de suavização) são o coração do SPH. Elas definem como as propriedades de uma partícula são influenciadas pelos vizinhos.

---

## O que é um Kernel?

Um kernel $W(\mathbf{r}, h)$ é uma função que:

1. **É máxima** quando $r = 0$ (partícula sobre si mesma)
2. **Decai** suavemente com a distância
3. **É zero** para $r > h$ (suporte compacto)
4. **Integra a 1** (normalização)

```mermaid
graph LR
    subgraph Kernel["Função Kernel W(r,h)"]
        direction TB
        A["W(0) = máximo"]
        B["W(h) = 0"]
        C["∫W dr = 1"]
    end
```

---

## Kernel Poly6

O kernel **Poly6** é usado para calcular **densidade**:

$$
W_{poly6}(r, h) = \frac{315}{64 \pi h^9} (h^2 - r^2)^3 \quad \text{para } 0 \leq r \leq h
$$

### Implementação

```python
@ti.func
def poly6_kernel(self, r_sq: ti.f32) -> ti.f32:
    """Poly6 kernel para estimativa de densidade."""
    h_sq = self.h * self.h
    
    if r_sq < h_sq:
        diff = h_sq - r_sq
        # Constante: 315 / (64 * π * h^9)
        return self.poly6_coeff * diff * diff * diff
    else:
        return 0.0
```

### Por que Poly6 para Densidade?

!!! success "Vantagens"
    - **Suave**: Não tem descontinuidades
    - **Simétrico**: Igual em todas as direções
    - **Eficiente**: Usa $r^2$ diretamente (evita `sqrt`)

!!! warning "Problema"
    O gradiente do Poly6 é muito suave perto de $r = 0$, o que não gera repulsão suficiente entre partículas muito próximas.

---

## Kernel Spiky

O kernel **Spiky** é usado para calcular **força de pressão**:

$$
W_{spiky}(r, h) = \frac{15}{\pi h^6} (h - r)^3 \quad \text{para } 0 \leq r \leq h
$$

### Gradiente do Spiky

A força de pressão usa o **gradiente** do kernel:

$$
\nabla W_{spiky}(r, h) = -\frac{45}{\pi h^6} (h - r)^2 \frac{\mathbf{r}}{r}
$$

### Implementação

```python
@ti.func
def spiky_gradient(self, r: ti.template(), r_len: ti.f32) -> ti.template():
    """Gradiente do kernel Spiky para força de pressão."""
    if r_len > 0 and r_len < self.h:
        diff = self.h - r_len
        # Constante: -45 / (π * h^6)
        return self.spiky_grad_coeff * diff * diff * (r / r_len)
    else:
        return ti.Vector([0.0, 0.0, 0.0])
```

### Por que Spiky para Pressão?

O nome "Spiky" vem do formato do gradiente:

```
Gradiente do Poly6:          Gradiente do Spiky:
                              │
    ╭───────╮                 │╲
   ╱         ╲                │ ╲
──╱───────────╲──→ r       ───│──╲──────→ r
  0           h               0   h
  
  Suave demais!               "Spike" = repulsão forte!
```

!!! tip "Física"
    O "spike" no gradiente significa que partículas muito próximas ($r \approx 0$) sentem uma força de repulsão muito forte, evitando que se sobreponham.

---

## Kernel de Viscosidade

Para **viscosidade**, usamos o Laplaciano de um kernel especial:

$$
\nabla^2 W_{visc}(r, h) = \frac{45}{\pi h^6} (h - r)
$$

### Implementação

```python
@ti.func
def viscosity_laplacian(self, r_len: ti.f32) -> ti.f32:
    """Laplaciano do kernel de viscosidade."""
    if r_len < self.h:
        # Constante: 45 / (π * h^6)
        return self.visc_lap_coeff * (self.h - r_len)
    else:
        return 0.0
```

### Por que um kernel separado?

!!! info "Estabilidade"
    O Laplaciano dos kernels Poly6/Spiky pode ser negativo em certas regiões, causando **anti-viscosidade** (instabilidade). O kernel de viscosidade é projetado para ter Laplaciano sempre positivo.

---

## Comparação Visual

```mermaid
xychart-beta
    title "Comparação dos Kernels (h=1)"
    x-axis "Distância r" [0, 0.2, 0.4, 0.6, 0.8, 1.0]
    y-axis "W(r)" 0 --> 1
    line "Poly6" [1.0, 0.73, 0.34, 0.1, 0.01, 0]
    line "Spiky" [1.0, 0.51, 0.22, 0.06, 0.01, 0]
```

---

## Resumo: Qual Kernel Usar?

| Quantidade | Kernel | Motivo |
|------------|--------|--------|
| **Densidade** ($\rho$) | Poly6 | Suave, simétrico |
| **Pressão** ($\nabla P$) | Spiky (gradiente) | Repulsão forte perto de r=0 |
| **Viscosidade** ($\mu \nabla^2 \mathbf{v}$) | Viscosidade (Laplaciano) | Sempre positivo |

---

## Constantes Pré-calculadas

Para evitar recalcular a cada partícula, as constantes são computadas uma vez:

```python
def __init__(self):
    h = self.h
    
    # Poly6: 315 / (64 * π * h^9)
    self.poly6_coeff = 315.0 / (64.0 * np.pi * h**9)
    
    # Spiky gradient: -45 / (π * h^6)
    self.spiky_grad_coeff = -45.0 / (np.pi * h**6)
    
    # Viscosity Laplacian: 45 / (π * h^6)
    self.visc_lap_coeff = 45.0 / (np.pi * h**6)
```

!!! tip "Performance"
    Com $h = 0.02$ e 12000 partículas, cada kernel é chamado milhões de vezes por segundo. Pré-calcular constantes economiza ~20% de tempo!

---

## Referências

1. Müller, M., Charypar, D., & Gross, M. (2003). *Particle-based fluid simulation for interactive applications*. Eurographics/SIGGRAPH. [PDF](https://matthias-research.github.io/pages/publications/sca03.pdf)

2. Koschier, D., Bender, J., Solenthaler, B., & Teschner, M. (2019). *Smoothed Particle Hydrodynamics Techniques for the Physics Based Simulation of Fluids and Solids*. Eurographics Tutorial. [arXiv:2009.06944](https://arxiv.org/abs/2009.06944)

3. Desbrun, M., & Gascuel, M.-P. (1996). *Smoothed particles: A new paradigm for animating highly deformable bodies*. Eurographics Workshop on Computer Animation.

4. Kelager, M. (2006). *Lagrangian Fluid Dynamics Using Smoothed Particle Hydrodynamics*. University of Copenhagen. [PDF](http://image.diku.dk/projects/media/kelager.06.pdf)
