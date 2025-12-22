# Visão Computacional

A visão computacional é responsável por **capturar e interpretar** os movimentos das mãos do usuário em tempo real, transformando gestos físicos em comandos para a simulação.

---

## O que é Visão Computacional?

A **visão computacional** (computer vision) é um subcampo da inteligência artificial (IA) que equipa máquinas com a capacidade de processar, analisar e interpretar entradas visuais, como imagens e vídeos. Ela usa **aprendizado de máquina** para ajudar computadores e outros sistemas a obter informações significativas a partir de dados visuais[^1].

A experimentação com visão computacional começou nas décadas de 1950 a 1960, quando neurofisiologistas descobriram que animais respondiam primeiro às linhas e edges em imagens, concluindo que o processamento visual começa com formas simples. Em 2012, a criação do **AlexNet CNN** (treinado no conjunto de dados ImageNet) reduziu significativamente a taxa de erro no reconhecimento de imagens, abrindo caminho para os modelos de visão computacional atuais[^1].

### Principais Tarefas

Os algoritmos de visão computacional podem ser treinados em diversas tarefas[^1]:

| Tarefa | Descrição |
|--------|-----------|
| **Detecção de objetos** | Identificar onde os objetos estão nas imagens, combinando localização e classificação |
| **Rastreamento de objetos** | Seguir um objeto à medida que ele migra por uma sequência de frames de vídeo |
| **Estimativa de poses** | Medir a posição espacial de diferentes partes do corpo para reconhecer gestos |
| **Reconhecimento facial** | Aplicar reconhecimento de imagem às funcionalidades faciais |
| **Segmentação de imagens** | Particionar uma imagem em grupos discretos de pixels |

!!! tip "Neste Projeto"
    Usamos principalmente **detecção de objetos** (para localizar mãos), **rastreamento de objetos** (para seguir mãos entre frames) e **estimativa de poses** (para identificar os 21 landmarks da mão).

---

## Aplicação no Projeto

No contexto deste projeto, usamos visão computacional para:

1. **Detectar** a presença de mãos no frame
2. **Localizar** 21 pontos-chave (landmarks) em cada mão
3. **Rastrear** esses pontos ao longo do tempo
4. **Interpretar** gestos como pinça, rotação, etc.

```mermaid
flowchart LR
    subgraph Input
        A[Frame BGR<br/>640×480]
    end
    
    subgraph Detection["Detecção"]
        B[Palm Detector<br/>CNN 256×256]
        C[Bounding Box]
    end
    
    subgraph Landmarks["Landmarks"]
        D[Hand Landmarker<br/>CNN]
        E[21 pontos 3D]
    end
    
    subgraph Output["Saída"]
        F[HandData]
    end
    
    A --> B --> C --> D --> E --> F
```

---

## Stack Tecnológico

| Biblioteca | Versão | Função |
|------------|--------|--------|
| **OpenCV** | 4.x | Captura de vídeo, manipulação de imagem |
| **MediaPipe** | 0.10+ | Detecção e rastreamento de mãos |
| **NumPy** | 1.x | Operações vetoriais e matemáticas |

---

## Por que MediaPipe?

O **MediaPipe** foi escolhido por várias razões:

!!! success "Vantagens"
    - **Tempo real**: < 10ms por frame em GPU
    - **Precisão**: 21 landmarks 3D por mão
    - **Robustez**: Funciona com oclusão parcial
    - **Cross-platform**: Funciona em desktop, mobile, web

!!! info "Alternativas consideradas"
    - **OpenPose**: Mais pesado, focado em corpo inteiro
    - **Hand tracking manual**: Muito complexo, menos robusto
    - **Leap Motion**: Requer hardware adicional

---

## Conceitos Fundamentais

### Landmarks

Um **landmark** é um ponto de referência na mão. O MediaPipe detecta 21 landmarks por mão:

```
        8   12  16  20    ← Pontas dos dedos
        |   |   |   |
        7   11  15  19
        |   |   |   |
        6   10  14  18
        |   |   |   |
        5   9   13  17    ← MCPs (base dos dedos)
         \  |   |  /
          \ |   | /
           \|   |/
      4     \   /
      |      \ /
      3       0           ← Pulso (WRIST)
      |
      2
      |
      1                   ← Polegar
```

### Coordenadas Normalizadas

Cada landmark tem coordenadas `(x, y, z)`:

- **x, y**: Normalizados de 0 a 1 (proporção da imagem)
- **z**: Profundidade relativa ao pulso (negativo = mais perto da câmera)

```python
# Converter para pixels
pixel_x = int(landmark.x * frame_width)
pixel_y = int(landmark.y * frame_height)
```

---

## Próximos Passos

- [MediaPipe em Profundidade](mediapipe.md) - Arquitetura dos modelos neurais
- [Rastreamento de Mãos](hand-tracking.md) - Implementação no projeto

---

## Referências

[^1]: IBM. *O que é computer vision?* Disponível em: [https://www.ibm.com/br-pt/think/topics/computer-vision](https://www.ibm.com/br-pt/think/topics/computer-vision). Acesso em: 21 dez. 2024.
