# Renderização 3D

A renderização é o processo de **transformar dados 3D em uma imagem 2D** que pode ser exibida na tela. No AR Fluidinamics, renderizamos um cubo 3D com partículas de fluido sobre a imagem da webcam.

---

## Conceitos Fundamentais

### O Problema: 3D → 2D

Temos:
- **Partículas** com posições 3D (x, y, z)
- **Cubo** com 8 vértices 3D
- **Tela** que é 2D (x, y)

Precisamos "achatar" o mundo 3D para caber na tela 2D. Isso é chamado de **projeção**.

```mermaid
flowchart LR
    subgraph World3D["Mundo 3D"]
        P1["Partícula (0.5, 0.3, 0.7)"]
        P2["Cubo"]
    end
    
    subgraph Screen2D["Tela 2D"]
        S1["Pixel (320, 240)"]
        S2["Imagem 2D"]
    end
    
    World3D -->|"Projeção"| Screen2D
```

---

## Sistemas de Coordenadas

### Coordenadas do Mundo 3D

No nosso projeto, o mundo 3D é um cubo unitário normalizado:

```
        Y (cima)
        ↑
        │    Z (profundidade)
        │   ╱
        │  ╱
        │ ╱
        └───────→ X (direita)
       
Intervalo: [0, 1] para cada eixo
```

| Eixo | Direção | Range |
|------|---------|-------|
| **X** | Esquerda → Direita | 0 → 1 |
| **Y** | Baixo → Cima | 0 → 1 |
| **Z** | Frente → Trás | 0 → 1 |

### Coordenadas da Tela 2D

A tela usa coordenadas de pixels com origem no canto superior esquerdo:

```
(0,0) ─────────────→ X (640)
  │
  │
  │
  ↓
  Y (480)
```

!!! warning "Y Invertido!"
    No mundo 3D, Y aumenta para **cima**. Na tela, Y aumenta para **baixo**. Por isso invertemos Y na projeção: `y_tela = centro_y - y_3d * escala`

---

## Tipos de Projeção

Existem dois tipos principais de projeção:

### Projeção Ortográfica (usada no projeto)

- Objetos **não diminuem** com a distância
- Linhas paralelas permanecem paralelas
- Mais simples de implementar

```mermaid
flowchart LR
    subgraph World["Mundo 3D"]
        direction TB
        W1["Cubo perto"]
        W2["Cubo longe"]
    end
    
    subgraph Screen["Tela 2D"]
        direction TB
        S1["Mesmo tamanho"]
        S2["Mesmo tamanho"]
    end
    
    W1 --> S1
    W2 --> S2
```

> Na projeção ortográfica, o cubo fica do **mesmo tamanho** independente da distância.

### Projeção Perspectiva

- Objetos **diminuem** com a distância
- Mais realista (como olho humano)
- Mais complexa (requer divisão por Z)

```mermaid
flowchart LR
    subgraph World["Mundo 3D"]
        direction TB
        W1["Cubo perto"]
        W2["Cubo longe"]
    end
    
    subgraph Screen["Tela 2D"]
        direction TB
        S1["Grande"]
        S2["Pequeno"]
    end
    
    W1 --> S1
    W2 --> S2
```

> Na projeção perspectiva, o cubo **mais longe parece menor** (como na vida real).

!!! info "Por que ortográfica?"
    Usamos ortográfica porque:
    
    1. **Simplicidade**: Não precisa de divisão por Z
    2. **Performance**: Menos cálculos
    3. **Clareza**: O cubo fica sempre visível inteiramente
    4. **Interação**: Mais fácil mapear cliques para handles

---

## Rotação 3D

Para rotacionar o cubo quando o usuário arrasta, usamos **matrizes de rotação**.

### O que é uma Matriz de Rotação?

Uma matriz de rotação é uma tabela 3×3 de números que, quando multiplicada por um ponto 3D, produz o ponto rotacionado.

### Rotação em torno do Eixo X

Quando você inclina o cubo "para frente" ou "para trás":

$$
R_x(\theta) = \begin{pmatrix}
1 & 0 & 0 \\
0 & \cos\theta & -\sin\theta \\
0 & \sin\theta & \cos\theta
\end{pmatrix}
$$

!!! example "Efeito da Rotação X"
    Imagine o cubo como uma porta de geladeira. A rotação X faz ele **inclinar para frente ou para trás**, como se estivesse "tombando" em sua direção.

### Rotação em torno do Eixo Y

Quando você gira o cubo "para os lados":

$$
R_y(\theta) = \begin{pmatrix}
\cos\theta & 0 & \sin\theta \\
0 & 1 & 0 \\
-\sin\theta & 0 & \cos\theta
\end{pmatrix}
$$

!!! example "Efeito da Rotação Y"
    Imagine o cubo como um pião. A rotação Y faz ele **girar para a esquerda ou direita**, como se estivesse rodando em torno de um eixo vertical.

### Aplicando Rotações

As rotações são aplicadas multiplicando o ponto pela matriz:

```python
# Ponto original
ponto = [x, y, z]

# Centralizar em torno da origem (importante!)
ponto_centrado = ponto - 0.5  # [0,1] → [-0.5, 0.5]

# Aplicar rotação X, depois Y
ponto_rotacionado = ponto_centrado @ R_x.T @ R_y.T

# Ou em notação matemática: p' = R_y · R_x · p
```

!!! tip "Por que centralizar?"
    Se não centralizarmos, o cubo rotaciona em torno do canto (0,0,0) ao invés do centro. Centralizar garante rotação "no lugar".

---

## Pipeline Completo de Projeção

Aqui está o processo completo passo a passo:

```mermaid
flowchart TB
    subgraph Input["1. Entrada"]
        A["Ponto 3D<br/>(0.7, 0.3, 0.5)"]
    end
    
    subgraph Center["2. Centralizar"]
        B["Subtrair 0.5<br/>(0.2, -0.2, 0.0)"]
    end
    
    subgraph Rotate["3. Rotacionar"]
        C["Multiplicar por R_x e R_y<br/>(0.18, -0.24, 0.05)"]
    end
    
    subgraph Project["4. Projetar"]
        D["Ignorar Z<br/>Aplicar escala<br/>Inverter Y"]
    end
    
    subgraph Output["5. Saída"]
        E["Pixel 2D<br/>(356, 308)"]
    end
    
    A --> B --> C --> D --> E
```

### Código Comentado

```python
def project_3d_to_2d(
    self, 
    points_3d: np.ndarray,      # Array de pontos (N, 3)
    center: Tuple[int, int],    # Centro da tela (ex: 320, 240)
    scale: float,               # Fator de escala (ex: 200)
    rotation_x: float = 0,      # Ângulo X em radianos
    rotation_y: float = 0       # Ângulo Y em radianos
) -> np.ndarray:
    """
    Projeta pontos 3D para coordenadas de tela 2D.
    
    Exemplo:
        points_3d = [[0.5, 0.5, 0.5]]  # Centro do cubo
        center = (320, 240)             # Centro da tela 640x480
        scale = 200                     # Cubo terá ~200 pixels de lado
        
        result = [[320, 240]]           # Ponto fica no centro da tela
    """
    
    # PASSO 1: Centralizar em torno da origem
    # Isso faz o cubo [0,1]³ virar [-0.5, 0.5]³
    centered = points_3d - 0.5
    
    # PASSO 2: Construir matrizes de rotação
    cos_x, sin_x = np.cos(rotation_x), np.sin(rotation_x)
    rot_x = np.array([
        [1,     0,      0     ],
        [0,     cos_x,  -sin_x],
        [0,     sin_x,  cos_x ]
    ])
    
    cos_y, sin_y = np.cos(rotation_y), np.sin(rotation_y)
    rot_y = np.array([
        [cos_y,  0,  sin_y],
        [0,      1,  0    ],
        [-sin_y, 0,  cos_y]
    ])
    
    # PASSO 3: Aplicar rotações
    # @ é multiplicação de matrizes em NumPy
    # .T é transposta (necessário pela convenção de linha/coluna)
    rotated = centered @ rot_x.T @ rot_y.T
    
    # PASSO 4: Projeção ortográfica
    # - Pegamos X e Y do ponto rotacionado
    # - Multiplicamos pela escala
    # - Adicionamos ao centro da tela
    # - INVERTEMOS Y (tela tem Y crescendo para baixo)
    x_2d = center[0] + rotated[:, 0] * scale
    y_2d = center[1] - rotated[:, 1] * scale  # Note o MENOS!
    
    # Retorna como inteiros (pixels são discretos)
    return np.column_stack([x_2d, y_2d]).astype(int)
```

---

## Renderização do Cubo

### Estrutura do Cubo

O cubo tem 8 vértices (cantos) e 12 arestas (linhas):

```mermaid
graph TB
    subgraph Face_Frontal["Face Frontal (Z = 0.1)"]
        V0["0: frente-baixo-esq"]
        V1["1: frente-baixo-dir"]
        V2["2: frente-cima-dir"]
        V3["3: frente-cima-esq"]
    end
    
    subgraph Face_Traseira["Face Traseira (Z = 0.9)"]
        V4["4: trás-baixo-esq"]
        V5["5: trás-baixo-dir"]
        V6["6: trás-cima-dir"]
        V7["7: trás-cima-esq"]
    end
    
    V0 --- V1 --- V2 --- V3 --- V0
    V4 --- V5 --- V6 --- V7 --- V4
    V0 --- V4
    V1 --- V5
    V2 --- V6
    V3 --- V7
```

> O cubo é definido por **8 vértices** conectados por **12 arestas** (4 na face frontal, 4 na traseira, 4 conectando as faces).

### Vértices

```python
# Vértices definidos no espaço [0.1, 0.9]³
# (um pouco menor que [0,1] para deixar margem para partículas)
VERTICES = np.array([
    [0.1, 0.1, 0.1],  # 0: frente-baixo-esquerda
    [0.9, 0.1, 0.1],  # 1: frente-baixo-direita
    [0.9, 0.9, 0.1],  # 2: frente-cima-direita
    [0.1, 0.9, 0.1],  # 3: frente-cima-esquerda
    [0.1, 0.1, 0.9],  # 4: trás-baixo-esquerda
    [0.9, 0.1, 0.9],  # 5: trás-baixo-direita
    [0.9, 0.9, 0.9],  # 6: trás-cima-direita
    [0.1, 0.9, 0.9],  # 7: trás-cima-esquerda
])
```

### Arestas

```python
# Cada aresta conecta dois vértices
EDGES = [
    # Face frontal (Z = 0.1)
    (0, 1), (1, 2), (2, 3), (3, 0),
    # Face traseira (Z = 0.9)
    (4, 5), (5, 6), (6, 7), (7, 4),
    # Conectando frente com trás
    (0, 4), (1, 5), (2, 6), (3, 7),
]
```

### Handles (Pontos de Interação)

Os 8 cantos do cubo são **handles** que o usuário pode "agarrar":

```python
# Desenha círculos nos cantos
for i, pt in enumerate(projected_vertices):
    if i == grabbed_handle:
        color = (0, 255, 0)   # Verde = sendo segurado
    else:
        color = (0, 0, 255)   # Vermelho = disponível
    
    cv2.circle(frame, tuple(pt), radius=8, color=color, thickness=-1)
```

---

## Renderização de Partículas

### Colorização por Velocidade

Partículas se movem com velocidades diferentes. Usamos cor para visualizar isso:

| Velocidade | Cor | Significado |
|------------|-----|-------------|
| Baixa (0) | Azul `(50, 150, 255)` | Fluido em repouso |
| Alta (máx) | Laranja `(255, 100, 50)` | Fluido em movimento rápido |

### Interpolação Linear de Cores

Para velocidades intermediárias, **interpolamos** entre as duas cores:

```python
# t = 0 → cor lenta (azul)
# t = 1 → cor rápida (laranja)
# t = 0.5 → mistura (roxo/rosa)

def interpolate_color(color_slow, color_fast, t):
    r = color_slow[0] + t * (color_fast[0] - color_slow[0])
    g = color_slow[1] + t * (color_fast[1] - color_slow[1])
    b = color_slow[2] + t * (color_fast[2] - color_slow[2])
    return (int(r), int(g), int(b))
```

**Escala de cores:**

| t | Cor | Descrição |
|---|-----|-----------|
| 0.0 | Azul | Parado |
| 0.5 | Roxo | Velocidade média |
| 1.0 | Laranja | Velocidade máxima |

### Cálculo da Velocidade

```python
# Velocidade é um vetor 3D
vel = velocities[i]  # [vx, vy, vz]

# Magnitude (comprimento do vetor)
vel_mag = np.sqrt(vel[0]**2 + vel[1]**2 + vel[2]**2)

# Normaliza para [0, 1] usando velocity_scale
t = min(vel_mag / velocity_scale, 1.0)

# t = 0 se parado, t = 1 se muito rápido
```

---

## Iluminação Fake (Depth Cueing)

Para dar sensação de profundidade sem ray tracing, escurecemos partículas mais "atrás":

```mermaid
graph LR
    subgraph Front["Frente (Z = 0.1)"]
        F["Brilhante<br/>brightness = 1.0"]
    end
    
    subgraph Back["Trás (Z = 0.9)"]
        B["Escuro<br/>brightness = 0.5"]
    end
    
    Front --- Back
```

### Implementação

```python
# Normaliza Z para [0, 1]
# Z = 0.1 → z_norm = 0 (mais próximo)
# Z = 0.9 → z_norm = 1 (mais distante)
z_norm = (positions_3d[i][2] - 0.1) / 0.8

# Calcula brilho: frente = brilhante, trás = escuro
# light_intensity = 0.5 no projeto
brightness = 0.5 + (1.0 - z_norm) * light_intensity

# Aplica brilho à cor
color = (
    int(color[0] * brightness),
    int(color[1] * brightness),
    int(color[2] * brightness)
)
```

---

## Transparência com Alpha Blending

Para desenhar faces semi-transparentes do cubo:

### O que é Alpha Blending?

Mistura duas imagens com base em um valor de opacidade (alpha):

$$
\text{resultado} = \alpha \cdot \text{overlay} + (1 - \alpha) \cdot \text{original}
$$

### Implementação

```python
def draw_transparent_faces(frame, projected, opacity=0.3):
    # Cria cópia para desenhar por cima
    overlay = frame.copy()
    
    # Desenha faces preenchidas no overlay
    for face_indices in FACES:
        # Pega os 4 pontos que formam a face
        pts = np.array([projected[i] for i in face_indices])
        cv2.fillPoly(overlay, [pts], color=(255, 220, 200))
    
    # Mistura overlay com original
    # opacity = 0.3 → 30% overlay, 70% original
    cv2.addWeighted(overlay, opacity, frame, 1 - opacity, 0, frame)
```

!!! success "Resultado"
    A imagem da webcam continua visível "por trás" das faces coloridas do cubo, criando um efeito de vidro translúcido.

---

## Parâmetros Configuráveis

Todos os parâmetros visuais ficam em `sph_config.json`:

```json
{
  "visual": {
    "velocity_color": true,
    "color_slow": [50, 150, 255],
    "color_fast": [255, 100, 50],
    "velocity_scale": 2.0,
    "transparent_faces": true,
    "face_opacity": 0.3,
    "face_color": [200, 220, 255],
    "fake_lighting": true,
    "light_intensity": 0.5,
    "particle_radius": 1
  }
}
```

| Parâmetro | Tipo | Descrição |
|-----------|------|-----------|
| `velocity_color` | bool | Ativar colorização por velocidade |
| `color_slow` | RGB | Cor para velocidade zero |
| `color_fast` | RGB | Cor para velocidade máxima |
| `velocity_scale` | float | Velocidade considerada "máxima" |
| `transparent_faces` | bool | Desenhar faces semi-transparentes |
| `face_opacity` | float | 0 = invisível, 1 = opaco |
| `fake_lighting` | bool | Ativar escurecimento por profundidade |
| `light_intensity` | float | Intensidade do efeito de iluminação |
| `particle_radius` | int | Raio das partículas em pixels |

---

## Performance

| Etapa | Tempo (12k partículas) |
|-------|------------------------|
| Projeção 3D→2D | ~2ms |
| Desenho de cubo | ~0.5ms |
| Desenho de partículas | ~5ms |
| **Total Renderização** | **~7.5ms** |

!!! success "30+ FPS"
    Com ~7.5ms para renderização:
    
    - Sobram **~25ms** para visão + física (a 30 FPS)
    - O gargalo geralmente é a **física**, não a renderização
    - OpenCV é otimizado para este tipo de operação

---

## Referências

1. Foley, J. D., et al. (1990). *Computer Graphics: Principles and Practice*. Addison-Wesley.
2. OpenCV Documentation. *Drawing Functions*. [docs.opencv.org](https://docs.opencv.org/4.x/d6/d6e/group__imgproc__draw.html)
3. Shirley, P., & Marschner, S. (2009). *Fundamentals of Computer Graphics*. CRC Press.
