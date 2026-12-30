# `social_perception` — Percepção Social Multi-Modal Compensada por Ego-Motion para ROS 2

Pacote C++17 de percepção de pedestres e grupos sociais para robôs móveis diferenciais operando em CPU ($\ge 10\text{ Hz}$), totalmente compatível com o ecossistema **ROS4HRI (REP-155)** (`libhri`, `hri_msgs`) e integrado à camada proxêmica [`nav2_proxemic_layer`](../nav2_proxemic_layer/README.md) e aos controladores locais de navegação social (`nav2_orca_controller` e `social_mppi_critics`).

O pacote foi projetado especificamente para resolver os desafios empíricos de percepção embarcada em plataformas móveis reais (`slinky_pro`):
1. **Distorção intra-scan e falsos positivos por ego-motion**: compensação exata de movimento durante a varredura do LiDAR via interpolação SLERP no intervalo $[t_{\text{start}}, t_{\text{end}}]$ e inflação anisotrópica da covariância tangencial sob rotação do robô.
2. **Supressão estrutural de paredes e quinas em "L" + detecção frontal densa**: extração recursiva de retas (*Iterative End-Point Fit*) e rejeição de tocos de quina executadas sobre o scan completo *antes* da filtragem por mapa estático (`/map` e `/keepout_filter_mask`), preservando pernas frontais densas a curta distância ($< 1\text{ m}$).
3. **Fusão sensorial heterogênea *Bearing-Only* com descoberta a longa distância (6–8 m) e confirmação *Soft → Hard***: combinação de um LiDAR 2D horizontal ($z \approx 0.20\text{ m}$), uma câmera RGB monocular superior ($z \approx 1.41\text{–}1.50\text{ m}$, inferência em **ONNX Runtime C++ 1.19.0** autocontido) e validação opcional de profundidade alinhada 2D em câmera RGB-D frontal ($z \approx 0.30\text{ m}$, sem custo de `PointCloud2`). A câmera monocular atua exclusivamente como **pista angular 1D** (*bearing-only*) — eliminando pistas fantasmas por erro radial monocular — e guia a descoberta de clusters LiDAR esparsos a 6–8 m com promoção progressiva de confirmação **Soft** (pedestre parado sob cone visual) para **Hard** (após movimento real em `odom`).
4. **Rastreamento contínuo via *Track-Guided Point-Cluster Lock* (`PointClusterLocker`)**: após a confirmação *Hard* de um pedestre, o rastreamento contínuo desacopla-se da geometria rígida de círculos de canela, acompanhando o cluster euclidiano voxelizado ($3\text{ cm}$) dentro da zona pessoal adaptativa — robusto tanto a segmentos retos densos de perto quanto a contornos em "U" ou nuvens amorfas a 4–8 m.
5. **Estabilidade numérica estrita e consciência de oclusão**: filtragem via **SR-EKF (*Square-Root Extended Kalman Filter*)**, associação **MHT (*Multiple Hypothesis Tracking*)** pelas $K$-melhores hipóteses de Murty, *raycasting* polar de oclusão `[OCC]` e detecção sociológica de grupos conversacionais (**F-formations de Kendon**).

---

## Sumário

1. [Arquitetura do Sistema](#1-arquitetura-do-sistema)
2. [Fundamentação Matemática e Algorítmica por Nó](#2-fundamentação-matemática-e-algorítmica-por-nó)
   - [2.1 `lidar_leg_detector_node` — Detecção 2D no LiDAR e Covariância de Ego-Motion](#21-lidar_leg_detector_node--detecção-2d-no-lidar-e-covariância-de-ego-motion)
   - [2.2 `body_detector_2d_node` — Inferência ONNX Runtime CPU e Estimação Angular Horizontal](#22-body_detector_2d_node--inferência-onnx-runtime-cpu-e-estimação-angular-horizontal)
   - [2.3 `pedestrian_tracker_node` — SR-EKF, Fusão Bearing-Only, Confirmação Soft → Hard, Point-Cluster Lock, MHT e F-Formations](#23-pedestrian_tracker_node--sr-ekf-fusão-bearing-only-confirmação-soft--hard-point-cluster-lock-mht-e-f-formations)
3. [Tópicos ROS 2 e Árvore TF](#3-tópicos-ros-2-e-árvore-tf)
4. [Referência Completa de Parâmetros](#4-referência-completa-de-parâmetros)
5. [Protocolo Passo a Passo de Validação Individual e Tuning com Rosbags](#5-protocolo-passo-a-passo-de-validação-individual-e-tuning-com-rosbags)
6. [Empacotamento Autocontido, Modelos ONNX e Testes Unitários](#6-empacotamento-autocontido-modelos-onnx-e-testes-unitários)
7. [Referências Bibliográficas](#7-referências-bibliográficas)

---

## 1. Arquitetura do Sistema

A camada de percepção é decomposta em **três nós independentes** comunicando-se de forma assíncrona sobre o referencial fixo contínuo `odom` (evitando saltos discretos de localização global do AMCL em `map -> odom` durante o cálculo de velocidades e deslocamentos):

```mermaid
flowchart TD
  subgraph Sensores["Sensores Embarcados (slinky_pro)"]
    SCAN["/base_scan_front_filtered<br/>(LiDAR 2D @ 20cm, 10 Hz)"]
    ODOM["/odometry/filtered<br/>(EKF 60 Hz: v_robô, ω_robô)"]
    MAP["/map &amp; /keepout_filter_mask<br/>(OccupancyGrid estático)"]
    RGB["/camera_rgb_top/image_raw<br/>(RGB @ 1.41-1.50m)"]
    RGBD["/camera/.../aligned_depth_to_color/image_raw<br/>(Profundidade 2D @ 30cm, opcional)"]
    EXT_HRI["Nós ROS4HRI externos opcionais<br/>(hri_face_detect / hri_person_manager)"]
  end

  subgraph N1["1. lidar_leg_detector_node"]
    DESKEW["Sincronismo TF [t_start, t_end]<br/>+ Deskewing SLERP (laser_geometry)"]
    SEG["Segmentação Dietmayer + IEPF<br/>+ Rejeição de Paredes e Quinas 'L'"]
    MAPF["Filtro Pós-Segmentação<br/>(/map + keepout inflados)"]
    TAUBIN["Classificador Taubin SVD<br/>(suporte frontal denso) + Pareamento"]
    EGOCOV["Inflação Anisotrópica de<br/>Covariância Tangencial"]
    DESKEW --> SEG --> MAPF --> TAUBIN --> EGOCOV
  end

  subgraph N2["2. body_detector_2d_node"]
    YOLO["Inferência ONNX Runtime C++ 1.19.0<br/>(YOLOv8n opset=12, 320x320 + NMS)"]
    IOU["Associação Temporal 2D IoU<br/>(IDs persistentes REP-155: b0001)"]
    CONE["Bearing Horizontal (u_center, cy)<br/>imune a roll/pitch + Cone Angular RViz"]
    YOLO --> IOU --> CONE
  end

  subgraph N3["3. pedestrian_tracker_node"]
    LOCK["PointClusterLocker (Pistas Hard)<br/>Zona Pessoal + Voronoi + Voxel 3 cm"]
    BASSOC["Associação 1D Bearing-Only<br/>+ Extração LiDAR por Cone RGB (6-8 m)"]
    MHT["Gating Mahalanobis χ² + Húngaro<br/>+ K-Melhores de Murty (MHT)"]
    SREKF["SR-EKF [p_x, p_y, v_x, v_y]<br/>(Cartesiano + Polar p/ Faces)"]
    FSM["FSM Soft → Hard + Raycasting [OCC]<br/>+ Poda de Paredes"]
    GRP["Detector de F-Formations<br/>(O-Space &amp; p-Space de Kendon)"]
    LOCK --> SREKF
    BASSOC --> MHT --> SREKF --> FSM --> GRP
  end

  SCAN --> DESKEW
  SCAN -->|"Scan deskewed em odom"| LOCK
  SCAN -->|"Scan deskewed em odom"| BASSOC
  SCAN -->|"Raycasting Polar O(1)"| FSM
  ODOM --> EGOCOV
  ODOM -->|"v_robô, ω_robô"| LOCK
  ODOM -->|"ω_robô"| FSM
  MAP --> MAPF
  MAP -->|"Pré-filtro anti-parede/mapa"| LOCK
  MAP -->|"Poda de [OCC] em paredes"| FSM

  RGB --> YOLO
  CONE -->|"/humans/bodies/tracked + ROI + TF body_&lt;id&gt;"| BASSOC
  EXT_HRI -->|"libhri (/humans/faces/*, /humans/persons/*)"| MHT

  EGOCOV -->|"/social_perception/lidar_detections"| MHT
  RGBD -->|"Validação opcional mediana 9x9"| MHT

  GRP -->|"/people (people_msgs/People)"| PROX["nav2_proxemic_layer::ProxemicLayer<br/>&amp; Controladores Sociais"]
  GRP -->|"/humans/persons/tracked + /humans/groups/tracked"| HRI_OUT["Ecossistema ROS4HRI (REP-155)"]
```

---

## 2. Fundamentação Matemática e Algorítmica por Nó

### 2.1 `lidar_leg_detector_node` — Detecção 2D no LiDAR e Covariância de Ego-Motion

#### A. Sincronismo Temporal Completo $[t_{\text{start}}, t_{\text{end}}]$ e Deskewing Intra-Scan
Em sensores rotativos reais (como o RPLIDAR S2 com driver `sllidar_ros2`), uma varredura completa dura $\Delta T_{\text{scan}} = (N - 1)\,\Delta t_{\text{beam}} \approx 100\text{ ms}$. O driver estampa `header.stamp` com o instante inicial $t_{\text{start}}$ e publica o pacote ao término da varredura $t_{\text{end}} = t_{\text{start}} + \Delta T_{\text{scan}}$.

Se todos os feixes fossem projetados usando apenas a pose do robô em $t_{\text{start}}$ (ou `TimePointZero`), uma rotação $\omega_{\text{robô}} = 0.8\text{ rad/s}$ produziria uma torção angular de $\Delta\theta \approx 4.6^\circ$ entre o primeiro e o último raio — deslocando paredes estáticas a $5\text{ m}$ em até $0.40\text{ m}$ entre scans consecutivos.

Para eliminar essa distorção sem gerar falhas de extrapolação futura no TF (dado que o `ekf_filter_node` publica `odom -> base_footprint` a $60\text{ Hz}$, i.e., a cada $16.7\text{ ms}$):
1. O `tf2_ros::MessageFilter` é configurado automaticamente com tolerância temporal assíncrona $\tau_{\text{filter}} = \Delta T_{\text{scan}} + 15\text{ ms}$, retendo o scan de forma não-bloqueante pelos $3\text{ a }20\text{ ms}$ necessários até que $t_{\text{end}}$ ingresse no buffer TF.
2. Em seguida, `laser_geometry::LaserProjection::transformLaserScanToPointCloud` interpola por **SLERP** a transformação rígida $T_{\text{odom} \leftarrow \text{laser}}(t_i)$ no instante individual $t_i = t_{\text{start}} + i\,\Delta t_{\text{beam}}$ de cada feixe $i \in \{0, \dots, N-1\}$.

#### B. Segmentação Adaptativa de Dietmayer, Divisão Recursiva IEPF e Rejeição de Quinas em "L"
> **Decisão arquitetural crítica**: A segmentação geométrica e a extração de paredes ocorrem **sobre o scan completo antes da filtragem pelo mapa estático `/map`**. Filtrar pontos do mapa antes da segmentação fatiaria paredes ligeiramente desalinhadas com o SLAM em pequenos fragmentos de $8\text{–}15\text{ cm}$ nas bordas da máscara de inflação — fragmentos geometricamente indistinguíveis de canelas humanas.

1. **Critério Adaptativo de Salto (Dietmayer et al., 2001)**: Dois pontos válidos consecutivos $\mathbf{p}_{i-1}, \mathbf{p}_i$ (com separação de índice $\Delta\text{idx} \le 2$, impedindo a fusão acidental de duas canelas separadas por feixes `inf`) pertencem ao mesmo segmento inicial se:

$$\|\mathbf{p}_i - \mathbf{p}_{i-1}\|_2 \le c_0 + c_1 \min(r_i, r_{i-1})$$

   onde $c_0$ (`jump_dist_c0`) representa a tolerância espacial basal e $c_1$ (`jump_dist_c1`) compensa o espaçamento linear crescente entre feixes em alcances elevados.

2. **Divisão Poligonal Recursiva IEPF (*Iterative End-Point Fit*)**: Para cada segmento com pontos $\{\mathbf{p}_a, \dots, \mathbf{p}_b\}$, traça-se a corda entre $\mathbf{p}_a$ e $\mathbf{p}_b$ e calcula-se o ponto interno de maior distância perpendicular $d_\perp(\mathbf{p}_{k^*})$:

$$d_\perp(\mathbf{p}_k) = \frac{|(\mathbf{p}_b - \mathbf{p}_a) \times (\mathbf{p}_k - \mathbf{p}_a)|}{\|\mathbf{p}_b - \mathbf{p}_a\|_2}$$

   Se $d_\perp(\mathbf{p}_{k^*}) > \varepsilon_{\text{IEPF}}$ (`iepf_split_threshold`), o segmento é recursivamente bipartido em $k^*$, separando pernas próximas a paredes ou quinas estruturais.

3. **Rejeição de Paredes e Tocos de Quinas em "L" (*L-Corner Stub Rejection*)**:
   - Subsegmentos com comprimento de corda $L = \|\mathbf{p}_b - \mathbf{p}_a\|_2 \ge L_{\text{wall}}$ (`wall_line_min_length = 0.45 m`) e erro quadrático médio ortogonal $\text{RMSE}_{\text{line}} \le \varepsilon_{\text{wall}}$ (`wall_line_max_residual = 0.028 m`) são rotulados como **paredes planas** e descartados. O limiar $L_{\text{wall}} = 0.45\text{ m}$ foi calibrado para rejeitar paredes e mobiliários contínuos sem descartar segmentos frontais de pernas/calçados de $25\text{–}32\text{ cm}$ observados a curta distância ($< 1\text{ m}$).
   - Quando `reject_wall_corner_stubs = true`, qualquer subsegmento curto cuja extremidade seja adjacente em índice angular ($|\Delta\text{idx}| \le M_{\text{idx}}$) e distância espacial ($\le d_{\text{corner}}$) à ponta de uma parede recém-rejeitada é também descartado como **aba/quina estrutural** (ex.: laterais curtas de estantes e pilares).
4. **Filtro Pós-Segmentação por Mapa Estático**: Após a análise estrutural, descarta-se qualquer cluster remanescente onde mais de $35\%$ dos pontos (ou o centroide) caiam dentro de um raio `map_inflation_radius` de células ocupadas em `/map` ($\ge 50$) ou `/keepout_filter_mask` ($\ge 1$).

#### C. Ajuste Algébrico de Círculo de Taubin (SVD), Suporte Frontal Denso e Classificação

Para cada cluster sobrevivente $\{\mathbf{p}_k\}_{k=1}^m$ ($m \in [m_{\min}, m_{\max}] = [3, 350]$, acomodando a alta densidade angular do modo `DenseBoost` do RPLIDAR S2 a curta distância), translada-se para coordenadas centradas na média $\mathbf{u}_k = \mathbf{p}_k - \bar{\mathbf{p}}$, $z_k = u_{x,k}^2 + u_{y,k}^2$, $\bar{z} = \frac{1}{m}\sum_{k=1}^m z_k$. O método algébrico de **Taubin (1991)** minimiza a distância algébrica normalizada pelo gradiente construindo a matriz $M \in \mathbb{R}^{m \times 3}$ com linhas $[z_k - \bar{z},\; u_{x,k},\; u_{y,k}]$ via decomposição em valores singulares (**SVD**), evitando inversões mal-condicionadas quando os pontos são quase colineares:

- Se $|A| \le 10^{-7}$ no vetor singular mínimo $[A, B, C]^T$, o contorno degenera para reta sem causar divisão por zero.
- Caso contrário, o centro e o raio estimados no referencial original são:

$$\mathbf{c} = \bar{\mathbf{p}} - \frac{1}{2A}\begin{bmatrix} B \\ C \end{bmatrix}, \qquad R = \sqrt{\frac{B^2 + C^2}{4A^2} + \bar{z}}$$

com erro radial $\text{RMSE}_{\text{circ}} = \sqrt{\frac{1}{m}\sum_{k=1}^m (\|\mathbf{p}_k - \mathbf{c}\|_2 - R)^2}$.

O classificador `geometric_taubin` avalia largura de corda $W \in [W_{\min}, W_{\max}] = [0.075, 0.32]\text{ m}$, raio $R \in [R_{\min}, R_{\max}]$, $\text{RMSE}_{\text{circ}} \le \varepsilon_{\text{circ}}$, razão de aspecto na base PCA e **descontinuidade de profundidade nas duas bordas** (`boundary_jump_score`). Em particular, para **pernas frontais densas a curta distância** (onde a barra da calça ou o calçado gera um contorno de curvatura rasa com $R > 2.2\,R_{\max}$ e largura de $20\text{–}32\text{ cm}$), o classificador preserva a pontuação caso o segmento seja fisicamente isolado com saltos limpos de profundidade em ambas as extremidades (`boundary_jump_score >= 0.99`), permitindo pareamento bipedal imediato (`PAIR`) sem aumentar falsos positivos em paredes contínuas.

Opcionalmente, `classifier_method: "cnn_1d_onnx"` reamostra uma janela polar centrada de tamanho fixo (`cnn_window_size: 48`) normalizada pelo alcance central (estilo *DROW*, Beyer et al., 2017) com *fallback* automático para Taubin.

#### D. Pareamento Antropométrico de Pernas e Covariância Anisotrópica de Ego-Motion

1. **Pareamento Guloso Ótimo**: Todos os pares de candidatos $(i, j)$ com distância centro-a-centro $d_{ij} \in [d_{\text{pair,min}}, d_{\text{pair,max}}]$ são ordenados por escore de compatibilidade (favorecendo a separação bipedal típica $\approx 0.26\text{ m}$ e altas confianças individuais). Pares formados emitem uma única medição no ponto médio $\mathbf{p}_{\text{pair}} = \frac{1}{2}(\mathbf{p}_i + \mathbf{p}_j)$ com desvio-padrão reduzido $\sigma_{\text{pair}}$ (`paired_pos_std`); pernas sem par podem ser emitidas com $\sigma_{\text{single}} > \sigma_{\text{pair}}$ quando `emit_unpaired_legs = true` (desabilitado por padrão em favor da combinação `PAIR` + `PointClusterLocker` + descoberta guiada por visão).
2. **Inflação Anisotrópica Induzida por Ego-Motion**: Pequenos resíduos de sincronismo $\tau_{\text{sync}}$ (`ego_motion_sync_tolerance_s`) entre o relógio serial do LiDAR e a odometria produzem incerteza predominantemente **tangencial** proporcional a $r \cdot |\omega_{\text{robô}}|$. Sendo $\theta_{\text{beam}} = \text{atan2}(p_y - o_y, p_x - o_x)$ o azimute da detecção a partir da origem instantânea $\mathbf{o}$ do sensor e $R(\theta_{\text{beam}})$ a matriz de rotação 2D:

$$\sigma_r^2 = \sigma_0^2 + (0.012\,r)^2 + (v_{\text{robô}}\,\tau_{\text{sync}})^2, \qquad \sigma_t^2 = \sigma_0^2 + (0.015\,r)^2 + (r\,|\omega_{\text{robô}}|\,\tau_{\text{sync}})^2$$

$$\Sigma_{\text{LiDAR}} = R(\theta_{\text{beam}}) \begin{bmatrix} \sigma_r^2 & 0 \\ 0 & \sigma_t^2 \end{bmatrix} R(\theta_{\text{beam}})^T$$

garantida estritamente simétrica positiva-definida (SPD) com autovalores limitados em $[10^{-4}, 4.0]\text{ m}^2$.

---

### 2.2 `body_detector_2d_node` — Inferência ONNX Runtime CPU e Estimação Angular Horizontal

#### A. Inferência ONNX Runtime C++ 1.19.0 Autocontida, Letterbox e Persistência REP-155

Para compatibilidade nativa com a cabeça DFL (*Distribution Focal Loss*) do **YOLOv8** em Ubuntu 22.04 (onde o OpenCV 4.5.4 DNN falha em tensores 4D `Reshape`/`Softmax`) e desempenho determinístico em CPU ($\approx 20\text{–}38\text{ ms}$ em $320\times 320$), o detector utiliza **ONNX Runtime C++ 1.19.0** encapsulado via idioma *Pimpl* (`YoloBodyDetector::OrtImpl`):

- O pacote é **100% autocontido**: o binário pré-compilado `third_party/onnxruntime-linux-x64-1.19.0.tgz` é extraído automaticamente em `build/` na primeira compilação via `file(ARCHIVE_EXTRACT ...)` do CMake e instalado em `install/social_perception/lib`, enquanto o modelo `models/yolov8n.onnx` (`opset=12`, $320\times 320$) é instalado em `share/social_perception/models/` e resolvido via `ament_index_cpp`.
- Ao carregar o modelo, o nó inspeciona o tensor de entrada estático (`[1, 3, H, W]`), alinha automaticamente as dimensões de *letterbox*, executa com `ort_num_threads` threads intra-op e reporta explicitamente qualquer exceção de inferência via `RCLCPP_ERROR_THROTTLE` e `DiagnosticStatus::ERROR` em `/diagnostics`.
- **Pré-processamento e Pós-processamento**:
  1. Redimensionamento isotrópico (*letterbox*) por escala $s = \min(W_{\text{net}}/W_{\text{img}}, H_{\text{net}}/H_{\text{img}})$ com borda cinza $(114, 114, 114)$, preservando a razão de aspecto humana.
  2. Tensor *zero-copy* sobre o blob NCHW normalizado em $[0, 1]$ (`BGR → RGB`).
  3. Decodificação unificada para tensores **YOLOv8** ($[1, 84, N]$) e **YOLOv5** ($[1, N, 85]$) filtrando a classe `person` (`id = 0`) por `conf_threshold` e aplicando *Non-Maximum Suppression* (`nms_threshold`).
  4. Rastreamento temporal 2D por *Intersection-over-Union* (`iou_match_threshold`) mantendo IDs persistentes REP-155 de 5 caracteres (`b0001`, `b0002`, ...) em `/humans/bodies/tracked` e `/humans/bodies/<id>/roi`.

#### B. Estimação Angular Horizontal Imune a *Roll/Pitch* e Cone de Debug no RViz

Em câmeras monoculares montadas a $h_{\text{cam}} \approx 1.41\text{–}1.50\text{ m}$, a projeção direta do ponto dos pés $(u_{\text{center}}, v_{\text{bottom}})$ no plano do solo (`[GROUND]`) é altamente sensível a pequenos desvios de *pitch*, *roll* e calibração intrínseca: a grandes distâncias, $d_{\text{odom}, z} \to 0$ e o alcance $\lambda = (z_{\text{ground}} - t_{\text{opt}, z})/d_{\text{odom}, z}$ diverge não-linearmente, enquanto erros de *roll* acoplam o termo grande $(v_{\text{bottom}} - c_y)$ em erro lateral de azimute.

Por isso, o azimute horizontal $\beta$ e a meia-abertura angular $\Delta\beta_{\text{bbox}}$ são calculados **exclusivamente sobre raios ópticos horizontais no plano central ($v = c_y \implies y_{\text{opt}} = 0$)**, tornando a direção angular imune a *roll* da câmera e ruído vertical da base da *bounding box*:

$$\mathbf{d}_{\text{center}} = R_{\text{opt}}\begin{bmatrix} \frac{u_{\text{center}} - c_x}{f_x} \\ 0 \\ 1 \end{bmatrix}, \qquad \beta = \text{atan2}(d_{\text{center}, y},\; d_{\text{center}, x})$$

$$\Delta\beta_{\text{bbox}} = \text{clamp}\!\left(\frac{1}{2}\big|\Delta_{\angle}(\beta_{\text{left}}, \beta_{\text{right}})\big|,\; 0.03,\; 0.45\right)\text{ rad}$$

onde $\beta_{\text{left}}$ e $\beta_{\text{right}}$ são obtidos de forma análoga a partir das bordas $(u_{\text{left}}, c_y)$ e $(u_{\text{right}}, c_y)$.

- **Distância nominal para TF REP-155 e visualização (`use_ground_plane_projection: false` por padrão)**: utiliza-se o prior antropométrico pinhole (`[PINHOLE-H]`) $z_{\text{depth}} = f_y H_{\text{nom}} / h_{\text{px}}$ projetado ao longo do azimute limpo $\beta$ sobre $z = z_{\text{ground}}$. O modo `[GROUND]` permanece disponível opcionalmente via parâmetro.
- **Cone Angular no RViz**: o tópico `/social_perception/body_markers` publica o setor circular (`body_bearing_cones`) definido por $[\beta - \Delta\beta_{\text{bbox}},\; \beta + \Delta\beta_{\text{bbox}}]$ a partir da câmera, permitindo verificar visualmente o alinhamento extrínseco/intrínseco com os retornos do LiDAR.

---

### 2.3 `pedestrian_tracker_node` — SR-EKF, Fusão Bearing-Only, Confirmação Soft → Hard, Point-Cluster Lock, MHT e F-Formations

#### A. Modelo Dinâmico e Filtro de Kalman Estendido em Raiz Quadrada (SR-EKF)

Cada pedestre possui vetor de estado planar $\mathbf{x}_k = [p_x, p_y, v_x, v_y]^T$ em `odom`. Para um intervalo $\Delta t > 0$ e fator de amortecimento $\gamma \in (0, 1]$ ($\gamma = 1$ quando visível; $\gamma = \text{occluded\_velocity\_damping}$ quando ocluído):

$$\mathbf{x}_{k|k-1} = F(\Delta t)\,\mathbf{x}_{k-1|k-1}, \qquad F(\Delta t) = \begin{bmatrix} 1 & 0 & \Delta t & 0 \\ 0 & 1 & 0 & \Delta t \\ 0 & 0 & \gamma & 0 \\ 0 & 0 & 0 & \gamma \end{bmatrix}$$

Sob ruído branco de aceleração contínua de variância $\sigma_a^2$ (`accel_noise_std`), cada eixo espacial $(p, v)$ recebe o bloco de covariância de processo:

$$Q_{\text{eixo}}(\Delta t) = \sigma_a^2 \begin{bmatrix} \frac{1}{4}\Delta t^4 & \frac{1}{2}\Delta t^3 \\ \frac{1}{2}\Delta t^3 & \Delta t^2 \end{bmatrix} + \text{diag}(10^{-6}, 10^{-5})$$

Em vez de propagar $P_k = F P_{k-1} F^T + Q$ (sujeita à perda de simetria e autovalores negativos por cancelamento catastrófico em ponto flutuante), utiliza-se o **SR-EKF** baseado na biblioteca `mherb/kalman`, propagando diretamente o fator triangular inferior de Cholesky $S_k$ tal que $P_k = S_k S_k^T$, complementado por *clamping* espectral (`ensureBoundedSPD4x4`).

#### B. Modelos de Observação Multi-Modais e Fusão *Bearing-Only* com Descoberta LiDAR (6–8 m)

1. **Atualização Cartesiana Linear (LiDAR 2D / `PointClusterLocker` / Pessoas 3D `libhri`)**:

$$\mathbf{z}_{\text{cart}} = \begin{bmatrix} p_x \\ p_y \end{bmatrix} = H_{\text{cart}}\,\mathbf{x} + \mathbf{v}, \qquad H_{\text{cart}} = \begin{bmatrix} 1 & 0 & 0 & 0 \\ 0 & 1 & 0 & 0 \end{bmatrix}$$

   Opcionalmente (`enable_rgbd_validation = true`), para candidatos próximos no frustum da RealSense ($z \le 2.5\text{ m}$), projeta-se $(p_x, p_y, 0.30\text{ m})$ na profundidade alinhada 2D e calcula-se a mediana de uma janela $9\times 9$ pixels ($O(1)$, sem `PointCloud2`) para reforçar ou atenuar a confiança do candidato.

2. **Fusão Puramente Angular (*Bearing-Only*) para Câmera Monocular RGB (`kVisionBody`)**:
   - **Prevenção de pistas fantasmas (`allow_monocular_track_birth = false`)**: como a distância radial monocular apresenta erro típico de $1.5\text{–}3.0\text{ m}$ em alcances de $5\text{–}8\text{ m}$, detecções `kVisionBody` **nunca** criam pistas isoladas em sua coordenada 2D estimada.
   - **Associação 1D por Azimute (`applyBearingOnlyVisionCues`)**: cada cone angular $C = (\mathbf{o}_{\text{cam}}, \beta, \Delta\beta_{\text{bbox}})$ é associado às pistas existentes exclusivamente pelo erro angular absoluto:

$$|\Delta_{\angle}(\beta,\; \text{atan2}(p_{y,i} - o_{\text{cam}, y},\; p_{x,i} - o_{\text{cam}, x}))| \le \Delta\beta_{\text{bbox}} + \delta_{\text{gate}}$$

   onde $\delta_{\text{gate}}$ é `vision_bearing_gate_margin_rad`. Pistas casadas recebem suporte visual (`seen_vision = true`, atualização de `last_vision_time_sec` e vínculo `hri_body_id` para `/humans/candidate_matches`) **sem alterar a estimativa posicional $(p_x, p_y)$ do LiDAR**.
   - *(Para sensores de face `kVisionFace` com profundidade ou `libhri` externo, o tracker mantém ainda suporte ao modelo de observação polar não-linear $h_{\text{polar}}(\mathbf{x}) = [\text{atan2}(\Delta y, \Delta x),\; \sqrt{\Delta x^2 + \Delta y^2}]^T$.)*

3. **Descoberta de Pedestres a Longa Distância (6–8 m) Guiada por Cone Angular (`extractClustersInBearingCones`)**:
   A distâncias de $6\text{ a }8\text{ m}$, o espaçamento angular do LiDAR produz apenas $3\text{ a }15$ pontos sobre as pernas de um pedestre, frequentemente sem curvatura circular suficiente para aprovação no detector geométrico `PAIR`. Para cada cone RGB que **não** casou com uma pista já confirmada *Hard*:
   - Aplica-se o pré-filtro anti-parede (IEPF $\ge 0.45\text{ m}$) e de mapa estático (`/map` + keepout) sobre o scan *deskewed* em `odom`.
   - Selecionam-se os pontos de primeiro plano dentro do setor angular $|\Delta_{\angle}(\beta, \beta_{\text{pt}})| \le \Delta\beta_{\text{bbox}} + \delta_{\text{gate}}$ e alcance $r \in [0.30,\; r_{\max}]$, excluindo pontos já pertencentes às zonas pessoais de pistas *Hard* ativas.
   - Agrupam-se os pontos do setor por componentes conexos euclidianos ($d_{\text{euclid}} = 0.35\text{ m}$), filtrando por cardinalidade $N \in [3, 500]$ e diâmetro $D \le 0.85\text{ m}$.
   - O cluster mais alinhado ao eixo do cone fornece uma medição LiDAR exata em $(p_x, p_y)$ marcada como `is_vision_guided_cluster = true`, que alimenta o MHT com a lógica de confirmação em dois níveis descrita na Seção D.

#### C. Gating $\chi^2$, Algoritmo Húngaro e MHT pelas $K$-Melhores Hipóteses de Murty

Dada a inovação $\boldsymbol{\nu}_{ij} = \mathbf{z}_j - \hat{\mathbf{z}}_i$ e covariância de inovação $S_{ij} = H P_{i|i-1} H^T + R_j$, calcula-se a distância quadrática de Mahalanobis via decomposição LLT segura:

$$d_M^2(i, j) = \boldsymbol{\nu}_{ij}^T \, S_{ij}^{-1} \, \boldsymbol{\nu}_{ij} \le \gamma_{\chi^2}$$

onde $\gamma_{\chi^2} = 9.2103$ corresponde ao quantil de $99\%$ da distribuição $\chi^2$ com $2$ graus de liberdade. O custo negativo de log-verossimilhança é $C_{ij} = \frac{1}{2}\big(d_M^2(i, j) + \ln\det(2\pi S_{ij})\big)$, competindo com um custo explícito de não-atribuição (*dummy/clutter*).

- No modo `gnn`, resolve-se a atribuição global ótima única pelo algoritmo **Húngaro (Kuhn–Munkres)** em $O(N^3)$.
- No modo `mht` (padrão), para cada mundo de hipótese ativo na árvore, o particionador de **Murty (1968)** gera as $K$ melhores atribuições conjuntas sem repetição expandindo restrições de inclusão/exclusão sobre o resolvedor Húngaro. Os mundos filhos têm seus pesos log-posteriori acumulados, normalizados em *log-sum-exp* e podados aos `max_global_hypotheses` melhores (*N-scan pruning*), evitando troca de IDs (*ID-switch*) quando dois pedestres se cruzam em "X".

#### D. Máquina de Estados de Confirmação em Dois Níveis (*Soft → Hard*) e Consciência de Oclusão (`[OCC]`)

```mermaid
stateDiagram-v2
  [*] --> Tentative: Nova medição LiDAR (PAIR ou guiada por cone RGB)

  Tentative --> ConfirmedSoft: Cluster guiado por cone RGB (6-8 m)<br/>hits >= vision_soft_confirm_hits (3), ainda parado
  Tentative --> ConfirmedHard: PAIR + Visão (hits >= 2)<br/>OU LiDAR exclusivo com movimento coerente<br/>OU Cluster guiado por cone RGB já em movimento
  Tentative --> Deleted: Imóvel sem visão > max_tentative_stationary_age_sec<br/>OU falha visível

  ConfirmedSoft --> ConfirmedHard: Movimento real em odom<br/>(Δd >= d_hard + k_ω|ω_robô| E v >= v_hard)<br/>OU detecção geométrica PAIR
  ConfirmedSoft --> Deleted: Sem cone RGB > vision_soft_timeout_sec (1.0 s)<br/>OU falha visível (não retém [OCC] nem ativa Lock)

  ConfirmedHard --> ConfirmedHard: Atualizado por PointClusterLocker ou MHT<br/>(permanece Hard mesmo se parar de andar!)
  ConfirmedHard --> Occluded: Sem medição, hits >= min_confirmed_hits_for_occlusion<br/>E raycasting detecta obstáculo frontal (r_scan < r_track - margem)
  Occluded --> ConfirmedHard: Re-associado após oclusão (mesmo ID!)
  ConfirmedHard --> Deleted: Visada limpa sem pontos / N > max_points por K scans<br/>OU fora do FOV > max_out_of_fov_time_sec
  Occluded --> Deleted: Tempo > max_occluded_hold_time_sec<br/>OU entrou em célula ocupada do /map
```

1. **Confirmação em Dois Níveis (*Soft → Hard*) para Descoberta Guiada por Visão**:
   - **Nível *Soft* (`[SOFT]`, cilindro amarelo no RViz)**: um cluster LiDAR descoberto dentro de um cone RGB a 6–8 m confirma-se rapidamente (`vision_soft_confirm_hits = 3`) mesmo que a pessoa esteja completamente parada, sendo publicado em `/people` com confiabilidade limitada ($\le 0.65$) para que o planejador social já respeite sua zona proxêmica. Contudo, pistas *Soft* **não ativam o `PointClusterLocker`** nem recebem retenção longa de `[OCC]`, e expiram em `vision_soft_timeout_sec = 1.0 s` caso o cone RGB deixe de vê-las — impedindo que cadeiras ou mesas eventualmente alinhadas atrás do cone virem obstáculos permanentes.
   - **Promoção *Soft → Hard***: assim que o pedestre apresenta movimento real no referencial fixo `odom` (que já desconta integralmente a translação e rotação do robô via *deskewing* SLERP):

$$\|\mathbf{p}_k - \mathbf{p}_{\text{birth}}\|_2 \ge d_{\text{hard}} + k_\omega |\omega_{\text{robô}}| \qquad \text{e} \qquad \|\mathbf{v}_k\|_2 \ge v_{\text{hard}}$$

   (ou recebe uma detecção geométrica `PAIR`), a pista é promovida para **`ConfirmedHard`** (`reliability` até $0.99$), **ativando imediatamente o `PointClusterLocker`** e passando a ser rastreada mesmo se posteriormente parar de andar ou sair do campo visual da câmera RGB.

2. **Confirmação Exclusiva por LiDAR (fora do FOV da câmera)**:
   - Exige `lidar_only_hits_to_confirm = 5`, velocidade filtrada $\ge v_{\min}$, coerência direcional $|\Delta_{\angle}(\angle\mathbf{v}, \angle\Delta\mathbf{p})| \le \theta_{\max}$ e deslocamento líquido mínimo $\|\mathbf{p}_k - \mathbf{p}_{\text{birth}}\|_2 \ge d_{\min} + k_\omega |\omega_{\text{robô}}|$, bloqueando pés de mobiliário não mapeados durante giros do robô.

3. **Modelo Polar de Oclusão $O(1)$ e Poda contra Paredes**:
   - A cada scan, `LaserOcclusionModel` projeta a posição predita de cada pista *Hard* para coordenadas polares do LiDAR $(r_{\text{track}}, \alpha_{\text{track}})$ e verifica o feixe correspondente: se $r_{\text{scan}} < r_{\text{track}} - m_{\text{occ}}$ (`occlusion_margin_m`), há um oclusor físico à frente $\implies$ estado **`Occluded` (`[OCC]`)**, retendo o ID por até `max_occluded_hold_time_sec = 3.0 s` com amortecimento suave de velocidade.
   - Se uma pista `[OCC]` ou `Tentative` adentrar uma célula ocupada do `/map` (`static_wall_clearance_m`), é podada imediatamente.

#### E. *Track-Guided Point-Cluster Lock* (`PointClusterLocker`)

Empiricamente, o retorno LiDAR 2D de pernas humanas varia drasticamente com a distância: abaixo de $1\text{ m}$ formam-se dois segmentos quase planos de $25\text{–}30\text{ cm}$ com $>100$ feixes cada; entre $4\text{ e }8\text{ m}$ o contorno degenera para um formato em "U" alongado ou um agrupamento amorfo de poucos pontos. O módulo modular `PointClusterLocker` (habilitado por `enable_point_cluster_lock = true`) desacopla o rastreamento contínuo da detecção geométrica rígida para todas as pistas em estado **`ConfirmedHard`** ou **`Occluded`**:

1. **Pré-filtragem Anti-Parede e Mapa Estático**: executa `extractForegroundPoints` removendo segmentos colineares longos ($\ge 0.45\text{ m}$, $\text{RMSE} \le 0.028\text{ m}$) e pontos sobre células ocupadas infladas de `/map` e `/keepout_filter_mask`, impedindo que o *lock* "grude" em paredes quando o pedestre caminha rente a elas.
2. **Gate Circular da Zona Pessoal (Hall, 1966) e Partição de Voronoi**: define-se um gate circular adaptativo centrado na predição $\hat{\mathbf{p}}_{k|k-1}$ de cada pista *Hard*:

$$r_{\text{eff}} = \text{clamp}\!\left(r_{\text{zona}} + k_\sigma\,\sigma_{\text{pos}},\; r_{\text{zona}},\; r_{\max}\right)$$

   onde $r_{\text{zona}} = 0.50\text{ m}$ (`lock_personal_zone_radius`), $\sigma_{\text{pos}} = \sqrt{\frac{1}{2}(P_{xx} + P_{yy})}$ e $r_{\max} = 0.85\text{ m}$. Quando dois pedestres passam próximos, cada ponto de primeiro plano dentro da união dos gates é atribuído exclusivamente à pista predita mais próxima (**partição de Voronoi**), evitando mistura de clusters.
3. **Clusterização Euclidiana Semente-Centro e Centroide Voxelizado ($3\text{ cm}$)**: a partir do ponto mais próximo a $\hat{\mathbf{p}}_{k|k-1}$, agrega-se o componente conexo euclidiano com limiar $d_{\text{euclid}} = 0.35\text{ m}$ (`lock_euclidean_cluster_dist`), conectando naturalmente as duas pernas, contornos em "U" ou blobs distantes num único cluster $\mathcal{C}$. Para evitar deslocamento espúrio do centroide quando uma perna recebe $140$ feixes e a outra $70$ (viés de densidade angular), os pontos são discretizados em uma grade de voxels $\mathcal{V}$ de lado $\Delta v = 0.03\text{ m}$:

$$\mathbf{c}_{\text{voxel}} = \frac{1}{|\mathcal{V}|} \sum_{v \in \mathcal{V}} \left(\frac{1}{|v|}\sum_{\mathbf{p} \in v} \mathbf{p}\right)$$

4. **Validação por Cardinalidade, Diâmetro e Modos de Operação**:
   - O cluster é válido se $N \in [N_{\min}, N_{\max}]$ (`[3, 500]`), diâmetro $D \le 0.85\text{ m}$ e alcance $r \le r_{\text{lock,max}}$.
   - **Modo Primário (`lock_as_primary_measurement = true`, padrão)**: atualiza diretamente o SR-EKF da pista *Hard* com covariância anisotrópica consciente de ego-motion e suprime `lidar_detections` internas aos gates ativos (mantendo `lidar_detections` externas livres para o nascimento de novos pedestres).
   - **Modo *Fallback* (`lock_as_primary_measurement = false`)**: prioriza `lidar_detections` no MHT e recorre ao `PointClusterLocker` apenas nos scans em que o detector geométrico falhar.
   - **Oclusão vs Descarte**: se $N < N_{\min}$ mas `LaserOcclusionModel` indicar obstáculo frontal, preserva-se a transição normal para `[OCC]`; se $N > N_{\max}$ (ex.: objeto grande/parede não mapeada) ou $N < N_{\min}$ em **visada limpa** por `lock_invalid_scans_to_discard` scans consecutivos, a pista é descartada (`kDeleted`).

#### F. Detecção de Grupos Sociais (F-Formations de Kendon)

Pistas confirmadas com baixa diferença vetorial de velocidade ($\|\mathbf{v}_i - \mathbf{v}_j\|_2 \le 0.45\text{ m/s}$), proximidade interpessoal ($\le 1.8\text{ m}$) e orientações convergentes (face-a-face / em L / lado-a-lado coerente) são agrupadas por componentes conexos. Para cada grupo $G$, estima-se o centro do **O-Space** conversacional projetando um passo à frente da orientação social de cada membro $k \in G$:

$$\mathbf{c}_{\text{O-Space}} = \frac{1}{|G|} \sum_{k \in G} \left(\mathbf{p}_k + d_{\text{stride}}\begin{bmatrix}\cos\psi_k \\ \sin\psi_k\end{bmatrix}\right)$$

bem como os raios do *O-Space* (espaço íntimo da conversa que o robô não deve cortar) e do *p-Space* (envelope dos corpos dos participantes), publicados em `/humans/groups/tracked`, `/social_perception/groups` e codificados nas `tags` de `/people` para renderização direta na `ProxemicLayer`.

---

## 3. Tópicos ROS 2 e Árvore TF

### Tópicos Subscritos
| Tópico | Tipo | Consumidor(es) | Descrição |
| :--- | :--- | :--- | :--- |
| `/base_scan_front_filtered` | `sensor_msgs/msg/LaserScan` | `lidar_leg_detector`, `pedestrian_tracker` | Varredura LiDAR 2D horizontal ($\approx 20\text{ cm}$ do piso). |
| `/odometry/filtered` | `nav_msgs/msg/Odometry` | `lidar_leg_detector`, `pedestrian_tracker` | Odometria filtrada EKF ($60\text{ Hz}$) com $v_{\text{robô}}$ e $\omega_{\text{robô}}$. |
| `/map` | `nav_msgs/msg/OccupancyGrid` | `lidar_leg_detector`, `pedestrian_tracker` | Mapa estático global (`Transient Local`). |
| `/keepout_filter_mask` | `nav_msgs/msg/OccupancyGrid` | `lidar_leg_detector`, `pedestrian_tracker` | Máscara opcional de zonas de exclusão. |
| `/camera_rgb_top/image_raw` | `sensor_msgs/msg/Image` | `body_detector_2d` | Imagem RGB da câmera superior ($\approx 1.41\text{–}1.50\text{ m}$). |
| `/camera_rgb_top/camera_info` | `sensor_msgs/msg/CameraInfo` | `body_detector_2d` | Calibração intrínseca pinhole da câmera superior. |
| `/camera/camera/aligned_depth_to_color/image_raw` | `sensor_msgs/msg/Image` | `pedestrian_tracker` | Imagem 2D de profundidade alinhada da RealSense ($\approx 30\text{ cm}$, opcional). |
| `/humans/bodies/*`, `/humans/faces/*` | `hri_msgs/*` + TF | `pedestrian_tracker` (via `libhri`) | Entradas compatíveis com ROS4HRI REP-155. |

### Tópicos Publicados
| Tópico | Tipo | Publicador | Descrição |
| :--- | :--- | :--- | :--- |
| `/social_perception/lidar_detections` | `people_msgs/msg/PositionMeasurementArray` | `lidar_leg_detector` | Candidatos 2D (`lidar_leg_pair` / `lidar_single_leg`) com covariância $2\times 2$. |
| `/social_perception/lidar_markers` | `visualization_msgs/msg/MarkerArray` | `lidar_leg_detector` | Cilindros, rótulos `PAIR`/`LEG` e elipses de covariância $2\sigma$. |
| `/humans/bodies/tracked` | `hri_msgs/msg/IdsList` | `body_detector_2d` | Lista de IDs persistentes REP-155 (`b0001`, ...). |
| `/humans/bodies/<id>/roi` | `hri_msgs/msg/NormalizedRegionOfInterest2D` | `body_detector_2d` | *Bounding box* normalizada $[0, 1]$ de cada corpo detectado. |
| `/social_perception/body_detections_image` | `sensor_msgs/msg/Image` | `body_detector_2d` | Imagem de depuração com caixas, confiança, alcance nominal $r$ e modo `[PINHOLE-H]`/`[GROUND]`. |
| `/social_perception/body_markers` | `visualization_msgs/msg/MarkerArray` | `body_detector_2d` | **Cones angulares** (`body_bearing_cones`), raios ópticos e cilindros nominais em `odom`. |
| `/people` | `people_msgs/msg/People` | `pedestrian_tracker` | Saída principal com posição, velocidade, confiabilidade, tag `detected` (`"true"` enquanto ativa/`[OCC]`; `"false"` por `3.0 s` após descarte) e metadados sociais/grupos. |
| `/social_perception/trajectories` | `people_msgs/msg/PositionMeasurementArray` | `pedestrian_tracker` | Histórico cronológico de poses dos últimos `trajectory_history_sec` (padrão `60 s`) por pedestre (identificados por `name = "p0001"`, ...), com covariância e confiabilidade. |
| `/social_perception/trajectory_markers` | `visualization_msgs/msg/MarkerArray` | `pedestrian_tracker` | Marcadores `LINE_STRIP` coloridos por ID exibindo o histórico de trajetória de cada pedestre no RViz. |
| `/humans/persons/tracked` | `hri_msgs/msg/IdsList` | `pedestrian_tracker` | IDs REP-155 de pessoas rastreadas (`p0001`, ...) + sub-tópicos `anonymous`, `location_confidence`, `body_id`. |
| `/humans/candidate_matches` | `hri_msgs/msg/IdsMatch` | `pedestrian_tracker` | Associações probabilísticas `person <-> body/face` para `hri_person_manager`. |
| `/humans/groups/tracked` & `/social_perception/groups` | `hri_msgs/msg/IdsList` & `Group` | `pedestrian_tracker` | Grupos conversacionais ativos e seus membros. |
| `/social_perception/markers` | `visualization_msgs/msg/MarkerArray` | `pedestrian_tracker` | Pedestres *Hard* (ciano), *Soft* `[SOFT]` (amarelo), ocluídos `[OCC]` (âmbar), vetores velocidade e círculos *O-Space*. |
| `/social_perception/lock_markers` | `visualization_msgs/msg/MarkerArray` | `pedestrian_tracker` | Pontos do cluster *locked* coloridos por ID, anel da zona pessoal $r_{\text{eff}}$ e contagem `LOCK p0001 [N pts]`. |
| `/diagnostics` | `diagnostic_msgs/msg/DiagnosticArray` | Todos os 3 nós | Latência em milissegundos por ciclo, contagens de detecções/hipóteses e erros de inferência ONNX. |

### Frames TF Publicados
- `odom -> body_<id>` (por `body_detector_2d_node` quando `publish_body_tf: true`)
- `odom -> person_<id>` (por `pedestrian_tracker_node` quando `publish_hri_persons: true`)

---

## 4. Referência Completa de Parâmetros

> Todos os parâmetros possuem `rcl_interfaces/msg/ParameterDescriptor` embarcado no C++ (consultáveis via `ros2 param describe <node> <param>`) e suportam **reconfiguração dinâmica em tempo real** (`ros2 param set` ou `rqt_reconfigure`) exceto onde marcado como *read-only* (tópicos/frames estruturais). Os valores padrão abaixo refletem diretamente [`config/social_perception.yaml`](config/social_perception.yaml).

### 4.1 `lidar_leg_detector_node`
| Parâmetro | Tipo | Default (YAML) | Faixa | Descrição e Efeito no Ajuste |
| :--- | :--- | :--- | :--- | :--- |
| `scan_topic` | `string` | `"/base_scan_front_filtered"` | *read-only* | Tópico `LaserScan` de entrada. |
| `odom_topic` | `string` | `"/odometry/filtered"` | *read-only* | Odometria para compensação da covariância de ego-motion. |
| `target_frame` | `string` | `"odom"` | *read-only* | Referencial contínuo usado no deskewing SLERP. |
| `map_topic` | `string` | `"/map"` | *read-only* | Mapa estático global. |
| `keepout_topic` | `string` | `"/keepout_filter_mask"` | *read-only* | Máscara keepout opcional. |
| `detections_topic` | `string` | `"/social_perception/lidar_detections"` | *read-only* | Tópico de saída das medições candidatas. |
| `publish_debug_markers` | `bool` | `true` | — | Ativa publicação de cilindros, rótulos e elipses $2\sigma$ em `/social_perception/lidar_markers`. |
| `min_range` | `double` | `0.10` | `[0.01, 2.0]` m | Ignora retornos espúrios muito próximos à carenagem. |
| `max_range` | `double` | `10.0` | `[1.0, 25.0]` m | Alcance máximo considerado. |
| `use_static_map_filter` | `bool` | `true` | — | Remove clusters que coincidam com paredes/obstáculos do `/map` após a análise IEPF. |
| `map_inflation_radius` | `double` | `0.05` | `[0.0, 1.50]` m | Margem ao redor de células ocupadas do `/map`. Aumentar se paredes mal alinhadas gerarem candidatos; manter baixo permite detectar pedestres próximos a paredes. |
| `segmentation_method` | `string` | `"jump_iepf"` | `jump_iepf \| euclidean` | Algoritmo de segmentação do scan. |
| `jump_dist_c0` | `double` | `0.12` | `[0.02, 1.0]` m | Constante $c_0$ de Dietmayer. Se duas canelas muito juntas fundirem num único bloco largo, reduza para `0.08–0.10`. |
| `jump_dist_c1` | `double` | `0.035` | `[0.0, 0.30]` | Fator angular $c_1$ de Dietmayer para alcances maiores. |
| `euclidean_cluster_dist` | `double` | `0.16` | `[0.03, 1.0]` m | Distância máxima ponto-a-ponto no modo `euclidean`. |
| `iepf_split_threshold` | `double` | `0.06` | `[0.01, 0.50]` m | Limiar $\varepsilon_{\text{IEPF}}$ de quebra em quinas. |
| `wall_line_min_length` | `double` | `0.45` | `[0.10, 3.0]` m | Comprimento mínimo para classificar um segmento retilíneo como parede (preserva pernas frontais de $25\text{–}32\text{ cm}$ de perto). |
| `wall_line_max_residual` | `double` | `0.028` | `[0.005, 0.20]` m | RMSE máximo de reta para rejeição de paredes. |
| `reject_wall_corner_stubs` | `bool` | `true` | — | Descarta abas curtas em quinas de $90^\circ$ de estantes e pilares. |
| `wall_corner_index_margin` | `int` | `4` | `[1, 20]` | Margem em índices de feixe para detectar contiguidade com parede. |
| `wall_corner_dist_margin` | `double` | `0.15` | `[0.02, 0.60]` m | Distância espacial máxima até a ponta da parede para rejeitar quina em "L". |
| `min_cluster_points` | `int` | `3` | `[3, 30]` | Mínimo de feixes por canela. |
| `max_cluster_points` | `int` | `350` | `[10, 800]` | Máximo de feixes num cluster candidato (suporta RPLIDAR S2 `DenseBoost` a $< 1\text{ m}$). |
| `classifier_method` | `string` | `"geometric_taubin"` | `geometric_taubin \| cnn_1d_onnx \| naive_cluster` | Classificador de candidatos a perna. |
| `min_leg_width` | `double` | `0.075` | `[0.01, 0.40]` m | Largura mínima da canela/calça (rejeita pés finos de cadeiras metálicas). |
| `max_leg_width` | `double` | `0.32` | `[0.08, 0.80]` m | Largura máxima de uma perna individual (ou frente de calça/calçado de perto). |
| `min_circle_radius` | `double` | `0.025` | `[0.01, 0.30]` m | Raio mínimo no ajuste SVD de Taubin. |
| `max_circle_radius` | `double` | `0.18` | `[0.05, 0.60]` m | Raio máximo nominal no ajuste de Taubin. |
| `max_circle_rmse` | `double` | `0.035` | `[0.005, 0.20]` m | Erro radial máximo admitido no ajuste circular. |
| `min_leg_confidence` | `double` | `0.65` | `[0.05, 0.99]` | Confiança mínima para publicar o candidato. |
| `allow_sim_cylinder_clusters` | `bool` | `false` | — | Habilite (`true`) apenas no Gazebo ao usar atores cilíndricos largos do `pedestrian_sim`. |
| `sim_cylinder_max_width` / `radius` | `double` | `0.50` / `0.28` | — | Limites geométricos extras quando `allow_sim_cylinder_clusters=true`. |
| `cnn_onnx_model_path` | `string` | `""` | — | Caminho do modelo ONNX 1D-CNN opcional. |
| `cnn_window_size` | `int` | `48` | `[16, 256]` | Tamanho da janela polar da 1D-CNN. |
| `cnn_fallback_to_geometric` | `bool` | `true` | — | Cai para `geometric_taubin` caso ONNX 1D-CNN não esteja presente. |
| `enable_leg_pairing` | `bool` | `true` | — | Ativa pareamento bipedal de canelas. |
| `min_leg_pair_dist` | `double` | `0.10` | `[0.03, 0.50]` m | Distância mínima entre duas canelas de uma mesma pessoa. |
| `max_leg_pair_dist` | `double` | `0.50` | `[0.15, 1.00]` m | Abertura máxima de passada entre duas canelas da mesma pessoa. |
| `emit_unpaired_legs` | `bool` | `false` | — | Se `false`, exige par bipedal (`PAIR`) para nascimento por LiDAR (reduz falsos positivos; pernas isoladas distantes são cobertas pelo cone RGB e pelo `PointClusterLocker`). |
| `paired_pos_std` / `unpaired_pos_std` | `double` | `0.06` / `0.12` | m | Desvio-padrão posicional basal para pares (`PAIR`) e pernas únicas (`LEG`). |
| `ego_motion_sync_tolerance_s` | `double` | `0.035` | `[0.0, 0.25]` s | Fator $\tau_{\text{sync}}$ que governa a abertura tangencial da elipse de covariância durante rotações do robô. |

### 4.2 `body_detector_2d_node`
| Parâmetro | Tipo | Default (YAML) | Faixa | Descrição e Efeito no Ajuste |
| :--- | :--- | :--- | :--- | :--- |
| `image_topic` | `string` | `"/camera_rgb_top/image_raw"` | *read-only* | Imagem de entrada da câmera RGB superior. |
| `camera_info_topic` | `string` | `"/camera_rgb_top/camera_info"` | *read-only* | Intrínsecos pinhole `K` calibrados da câmera superior. |
| `target_frame` / `ground_frame` | `string` | `"odom"` / `"base_footprint"` | *read-only* | Frame de publicação e referência do plano do piso $z_{\text{ground}}$. |
| `target_fps` | `double` | `10.0` | `[1.0, 30.0]` Hz | Limite de taxa de quadros processados em CPU. |
| `publish_body_tf` | `bool` | `true` | — | Publica TF `body_<id>` em `odom` para fusão via `libhri`. |
| `publish_debug_image` | `bool` | `true` | — | Publica `/social_perception/body_detections_image` com caixas, confiança e alcance nominal. |
| `publish_debug_markers` | `bool` | `true` | — | Publica cones angulares (`body_bearing_cones`), raios e cilindros em `/social_perception/body_markers`. |
| `onnx_model_path` | `string` | `"yolov8n.onnx"` | — | Caminho absoluto ou relativo (resolvido em `share/social_perception/models/`) do modelo YOLOv8n/v5n (`opset=12`). |
| `input_width` / `input_height` | `int` | `320` / `320` | `[160, 640]` px | Resolução da rede (alinhada automaticamente ao shape estático do ONNX quando fixo). |
| `ort_num_threads` | `int` | `4` | `[1, 16]` | Número de threads intra-op de CPU usadas pelo ONNX Runtime C++. |
| `conf_threshold` | `double` | `0.40` | `[0.10, 0.95]` | Confiança mínima YOLO para classe `person`. |
| `nms_threshold` | `double` | `0.45` | `[0.10, 0.90]` | Limiar IoU do NMS. |
| `use_ground_plane_projection` | `bool` | `false` | — | Se `false` (padrão), usa *bearing* horizontal `(u_center, cy)` imune a *roll/pitch* + `PINHOLE-H` para debug/TF e publica o cone angular no RViz. |
| `nominal_person_height_m` | `double` | `1.68` | `[1.20, 2.10]` m | Altura humana média usada no cálculo `PINHOLE-H` para visualização/TF. |
| `max_detection_range_m` | `double` | `10.0` | `[2.0, 25.0]` m | Alcance máximo do cone angular e da projeção nominal. |
| `bottom_border_margin_px` | `int` | `12` | `[0, 80]` px | Margem inferior em pixels para detectar pés truncados quando `use_ground_plane_projection=true`. |
| `iou_match_threshold` | `double` | `0.25` | `[0.05, 0.85]` | IoU mínimo quadro-a-quadro para preservar o mesmo `body_id`. |
| `max_missed_frames` | `int` | `5` | `[1, 30]` | Quadros tolerados antes de expirar um `body_id` 2D. |

### 4.3 `pedestrian_tracker_node`
| Parâmetro | Tipo | Default (YAML) | Faixa | Descrição e Efeito no Ajuste |
| :--- | :--- | :--- | :--- | :--- |
| `publish_rate_hz` | `double` | `15.0` | `[1.0, 50.0]` Hz | Taxa de predição e publicação de `/people` e marcadores. |
| `enable_libhri` | `bool` | `true` | *read-only* | Habilita recepção de corpos, faces e pessoas via `libhri`. |
| `publish_hri_persons` | `bool` | `true` | — | Publica `/humans/persons/tracked` (`false` se usar `hri_person_manager` externo). |
| `default_dominant_side` | `string` | `"right"` | `right \| left` | Convenção social padrão de ultrapassagem. |
| `enable_rgbd_validation` | `bool` | `false` | *read-only* | Valida candidatos frontais próximos via mediana $9\times 9$ na profundidade alinhada RGB-D. |
| `rgbd_max_validation_range` | `double` | `2.50` | `[0.50, 6.0]` m | Distância máxima de atuação da validação RGB-D. |
| `association_method` | `string` | `"mht"` | `mht \| gnn` | `mht` (Murty $K$-best + *N-scan pruning*) ou `gnn` (Húngaro simples). |
| `accel_noise_std` | `double` | `0.45` | `[0.05, 5.0]` $\text{m/s}^2$ | Ruído de processo $\sigma_a$. Aumentar deixa o vetor velocidade mais ágil a curvas bruscas; reduzir suaviza oscilações. |
| `occluded_velocity_damping` | `double` | `0.88` | `[0.50, 1.0]` | Amortecimento da velocidade por ciclo enquanto o pedestre está ocluído `[OCC]`. |
| `max_pedestrian_speed` | `double` | `2.60` | `[0.50, 6.0]` m/s | Limite superior físico de velocidade humana no filtro. |
| `stationary_speed_threshold` | `double` | `0.12` | `[0.02, 0.60]` m/s | Abaixo deste valor a pessoa é tratada como parada (preserva última orientação conhecida). |
| `gating_chi2_2dof` | `double` | `9.2103` | `[2.0, 25.0]` | Janela estatística de Mahalanobis (`9.2103` = $99\%$). |
| `max_global_hypotheses` | `int` | `10` | `[1, 20]` | Número máximo $K$ de hipóteses globais no MHT. |
| `n_scan_pruning` | `int` | `6` | `[1, 10]` | Profundidade *N-scan* da árvore de hipóteses. |
| `hits_to_confirm` | `int` | `3` | `[1, 15]` | Hits necessários para confirmar pista `PAIR` com suporte visual. |
| `lidar_only_hits_to_confirm` | `int` | `5` | `[2, 25]` | Hits necessários para confirmar pista exclusiva de LiDAR. |
| `min_lidar_displacement_to_confirm` | `double` | `0.20` | `[0.0, 2.0]` m | Deslocamento líquido mínimo desde o nascimento para confirmar pista só de LiDAR. |
| `turn_displacement_penalty_gain` | `double` | `0.25` | `[0.0, 1.5]` m/(rad/s) | Deslocamento adicional exigido durante giros do robô. |
| `min_lidar_speed_to_confirm` | `double` | `0.15` | `[0.0, 1.5]` m/s | Velocidade mínima exigida para confirmar pista exclusiva de LiDAR. |
| `max_confirm_heading_mismatch_rad` | `double` | `1.15` | `[0.20, 3.14]` rad | Tolerância angular entre vetor velocidade e vetor deslocamento na confirmação por LiDAR. |
| `max_tentative_stationary_age_sec` | `double` | `3.0` | `[0.30, 10.0]` s | Recicla candidatos imóveis exclusivos de LiDAR (ex.: pés de mesa). |
| `min_confirmed_hits_for_occlusion` | `int` | `8` | `[1, 40]` | Maturidade mínima antes de ativar persistência multi-segundo `[OCC]`. |
| `max_visible_miss_time_sec` | `double` | `0.80` | `[0.10, 5.0]` s | Tempo tolerado sem detecção quando a linha de visada está livre. |
| `max_out_of_fov_time_sec` | `double` | `0.60` | `[0.10, 5.0]` s | Tempo tolerado fora do alcance/FOV do sensor. |
| `max_occluded_hold_time_sec` | `double` | `3.00` | `[0.20, 10.0]` s | Tempo máximo mantendo pista `[OCC]` atrás de um obstáculo oclusor. |
| `static_wall_clearance_m` | `double` | `0.12` | `[0.0, 0.80]` m | Elimina imediatamente pistas `[OCC]` cuja predição penetre paredes do `/map`. |
| `min_birth_separation_m` | `double` | `0.60` | `[0.15, 1.50]` m | Distância mínima a pistas ativas para evitar duplicatas de nascimento. |
| `occlusion_margin_m` | `double` | `0.25` | `[0.05, 1.0]` m | Margem radial do *raycasting* para declarar oclusão física. |
| `max_sensor_range` | `double` | `7.50` | `[1.0, 25.0]` m | Alcance máximo do modelo polar de oclusão. |
| `enable_group_detection` | `bool` | `true` | — | Ativa detecção de grupos conversacionais F-formation. |
| `enable_point_cluster_lock` | `bool` | `true` | — | Ativa o módulo *Track-Guided Point-Cluster Lock* na zona pessoal após confirmação *Hard*. |
| `lock_as_primary_measurement` | `bool` | `true` | — | `true`: cluster euclidiano da zona pessoal é a medição LiDAR primária (suprime `lidar_detections` internas). `false`: atua apenas como *fallback*. |
| `lock_personal_zone_radius` | `double` | `0.50` | `[0.20, 1.20]` m | Raio base da zona pessoal circular de captura em torno da predição do SR-EKF. |
| `lock_uncertainty_expansion_gain` | `double` | `1.0` | `[0.0, 3.0]` | Expansão adaptativa do gate proporcional a $\sigma_{\text{pos}}$ (limitada a $0.85\text{ m}$). |
| `lock_euclidean_cluster_dist` | `double` | `0.35` | `[0.10, 0.80]` m | Distância euclidiana máxima ponto-a-ponto para conectar as duas pernas/contorno em "U". |
| `lock_min_points` | `int` | `3` | `[1, 50]` | Mínimo de pontos para manter o *lock* válido. |
| `lock_max_points` | `int` | `500` | `[30, 2000]` | Máximo de pontos (acima disso descarta por provável objeto não-humano/parede). |
| `lock_max_cluster_diameter` | `double` | `0.85` | `[0.30, 3.50]` m | Diâmetro máximo permitido para o cluster conectado na zona pessoal. |
| `lock_max_range` | `double` | `10.0` | `[2.0, 20.0]` m | Alcance máximo até o sensor para manter o *lock* e a busca em cones RGB. |
| `lock_invalid_scans_to_discard` | `int` | `20` | `[1, 30]` | Scans consecutivos inválidos (em visada limpa) antes de encerrar a pista. |
| `lock_pos_std` | `double` | `0.07` | `[0.01, 0.40]` m | Desvio-padrão posicional base do centroide voxelizado ($3\text{ cm}$). |
| `publish_lock_debug_markers` | `bool` | `true` | — | Publica pontos capturados, anel da zona pessoal e contagem `[pts]` em `/social_perception/lock_markers`. |
| `allow_monocular_track_birth` | `bool` | `false` | — | Se `false` (padrão), a câmera RGB monocular nunca cria pistas isoladas pela distância 2D estimada (elimina fantasmas). |
| `vision_bearing_gate_margin_rad` | `double` | `0.12` | `[0.02, 0.50]` rad | Margem angular 1D extra em torno da bbox RGB para associação *bearing-only* e busca de clusters LiDAR. |
| `vision_soft_confirm_hits` | `int` | `3` | `[1, 15]` | Hits para confirmação **Soft** (`[SOFT]`) de cluster LiDAR descoberto no cone RGB (mesmo parado a 6–8 m). |
| `vision_soft_timeout_sec` | `double` | `1.00` | `[0.20, 5.0]` s | Tempo máximo que uma pista **Soft** sobrevive sem o cone RGB ativo (descarta objetos estáticos). |
| `vision_hard_min_displacement_m` | `double` | `0.15` | `[0.02, 1.50]` m | Deslocamento líquido mínimo em `odom` (descontando ego-motion) para promover **Soft → Hard** e ativar o `PointClusterLocker`. |
| `vision_hard_min_speed_m_s` | `double` | `0.12` | `[0.02, 1.00]` m/s | Velocidade mínima em `odom` para promover **Soft → Hard**. |
| `trajectories_topic` | `string` | `"/social_perception/trajectories"` | *read-only* | Tópico `PositionMeasurementArray` com o histórico cronológico de trajetórias. |
| `trajectory_history_sec` | `double` | `60.0` | `[1.0, 600.0]` s | Janela deslizante do histórico de poses mantido por pedestre. |
| `trajectory_sample_period_sec` | `double` | `0.20` | `[0.02, 5.0]` s | Intervalo mínimo entre amostras consecutivas salvas no histórico. |
| `lost_grace_period_sec` | `double` | `3.0` | `[0.0, 30.0]` s | Tempo publicando `detected="false"` em `/people` (e mantendo a trajetória) após o descarte definitivo de um pedestre. |
| `publish_trajectory_markers` | `bool` | `true` | — | Publica linhas de trajetória `LINE_STRIP` em `/social_perception/trajectory_markers` no RViz. |
| `enable_people_scan_mask` | `bool` | `true` | — | Mascara com `NaN` os raios de pedestres `Confirmed` (*Hard*) em `no_people_scan_topic`, preservando paredes/mapa estático (quando `false`, republica o scan original intacto). |
| `no_people_scan_topic` | `string` | `"/base_scan_front_no_people"` | *read-only* | Tópico `sensor_msgs/LaserScan` filtrado destinado à `obstacle_layer_front` do costmap (segurança P0, `collision_monitor` e AMCL permanecem em `/base_scan_front_filtered`). |
| `people_mask_radius_m` | `double` | `0.40` | `[0.15, 1.0]` m | Raio circular de *fallback* sobre pontos de *foreground* ao redor de tracks `Confirmed` (*Hard*) sem *cluster lock* válido no ciclo. |

---

## 5. Protocolo Passo a Passo de Validação Individual e Tuning com Rosbags

Para calibrar o sistema de forma científica e determinística antes de fechar a malha de controle no robô real, valide **uma etapa por vez** usando os alvos dedicados do `Makefile`:

> **Atalhos interativos durante qualquer comando `make tune_*`**:
> - **`Espaço`** no terminal: pausa / retoma a bag exatamente no instante desejado.
> - **`Seta Direita`**: avança passo a passo quando pausado.
> - **`Ctrl+C` (apenas 1 vez)** ou **fechar a janela do RViz**: encerra de forma limpa `ros2 bag play`, `rviz2` e todos os nós filhos via supervisor em primeiro plano (`scripts/tune_bag_runner.py`), sem processos órfãos.
> - Em outro terminal, use `rqt_reconfigure` ou `ros2 param set` para ajustar parâmetros **em tempo real** sem reiniciar a bag.

### Etapa 1 — Validar isoladamente o `lidar_leg_detector_node`
```bash
make tune_lidar <caminho_da_bag>
```
- Observe `/social_perception/lidar_markers`: paredes e quinas de estantes **não** devem gerar cilindros verdes (`PAIR`) persistentes; pedestres de perto ($< 1\text{ m}$) e distância média devem gerar `PAIR` cercados pela elipse de covariância $2\sigma$.

### Etapa 2 — Validar isoladamente o `body_detector_2d_node` e Calibração Angular
```bash
make tune_body <caminho_da_bag>
```
- Observe `/social_perception/body_detections_image` (caixas estáveis `b0001` e tempo de inferência em `/diagnostics`) e `/social_perception/body_markers`: o **cone angular ciano** (`body_bearing_cones`) deve envolver exatamente os pontos LiDAR do pedestre tanto no centro quanto nas bordas da imagem.
- Caso o cone fique sistematicamente deslocado para um lado, calibre os intrínsecos (`camera_calibration`) e o ângulo `yaw` extrínseco da câmera em relação ao LiDAR na URDF.

### Etapa 3 — Validar Fusão *Bearing-Only*, *Soft → Hard* e `PointClusterLocker`
```bash
make tune_tracker <caminho_da_bag>
# Para testar somente rastreamento com LiDAR (sem câmera):
# make tune_tracker <caminho_da_bag> ENABLE_BODY=false
```
- Observe `/social_perception/markers` e `/social_perception/lock_markers`:
  1. **Sem fantasmas monoculares**: nenhuma pista duplicada deve surgir na distância estimada pela câmera quando o pedestre já está rastreado pelo LiDAR.
  2. **Longa distância (6–8 m)**: pedestres parados sob o cone RGB surgem como cilindros amarelos **`[SOFT]`** e promovem-se para ciano (**Hard** + anel/pontos `LOCK p0001 [N pts]`) assim que caminham.
  3. **Oclusão e parada**: pistas *Hard* permanecem rastreadas se o pedestre parar ou passar atrás de obstáculos (`[OCC]` âmbar), preservando o mesmo ID.

### Etapa 4 — Validar Pipeline Completo + Zonas Proxêmicas no Costmap
```bash
make tune_bag <caminho_da_bag>
```
- Executa todos os 3 nós de percepção + `nav2_costmap_2d` isolado carregando `nav2_proxemic_layer::ProxemicLayer` (consulte [`nav2_proxemic_layer/README.md`](../nav2_proxemic_layer/README.md)).

---

## 6. Empacotamento Autocontido, Modelos ONNX e Testes Unitários

- **ONNX Runtime C++ 1.19.0**: versionado em `third_party/onnxruntime-linux-x64-1.19.0.tgz` (extraído automaticamente em `build/social_perception/third_party` na primeira compilação via CMake e instalado em `install/social_perception/lib`).
- **Modelos YOLO**: versionados em `models/yolov8n.onnx` (`opset=12`, $320\times 320$) e instalados em `share/social_perception/models/`. Para exportar novos modelos:
```bash
python3 src/phd/social_perception/scripts/export_models.py --weights yolov8n.pt --imgsz 320 --opset 12
```
- **Compilação e Suíte de Testes Unitários (4 suítes GTest, 27 casos automatizados)**:
  - `test_lidar_pipeline`: robustez numérica (`NaN`/`Inf`), detecção de pernas pareadas, pernas frontais densas ($28\text{ cm}$, $140$ pts), rejeição de paredes e quinas em "L", inflação anisotrópica de covariância.
  - `test_yolo_postprocess_and_projection`: decodificação YOLOv8 + NMS + persistência de IDs REP-155, projeção pinhole e imunidade do *bearing* horizontal a *roll/pitch*, carregamento do `models/yolov8n.onnx` via ONNX Runtime validando shape $320\times 320$.
  - `test_sr_ekf_and_mht`: estabilidade SPD do SR-EKF, confirmação cinemática diferenciada por modalidade, cruzamento de pedestres sem *ID-switch* no MHT de Murty, sobrevivência a oclusão `[OCC]`, poda em paredes e detecção de F-formations (*O-Space*).
  - `test_point_cluster_lock`: manutenção de *lock* em clusters amorfos distantes, imunidade a paredes adjacentes, descarte acima de $500$ pontos, preservação de `[OCC]` vs descarte em visada limpa, modos Primário/*Fallback*, extração em cone angular a $7\text{ m}$ com promoção *Soft → Hard*, expiração rápida de pistas *Soft* sem cone e bloqueio de pistas fantasmas monoculares.

```bash
colcon build --packages-select social_perception
colcon test --packages-select social_perception
colcon test-result --test-result-base build/social_perception --verbose
```

---

## 7. Mapa Semântico Estático (Editor Web & Parser de Contexto Social)

A extensão de **Mapa Semântico Estático** permite anotar semanticamente os mapas 2D do robô (`robot_data/maps/<map_name>/map.yaml` + `map.pgm`) sem exigir detecção visual de objetos em tempo de execução, alimentando diretamente a Behavior Tree social (`social_interfaces`) com contexto espacial e interacional.

### 7.1 Módulo 1 — Editor Web (`make annotate_map`)

- **Backend**: [`scripts/semantic_map_annotator.py`](scripts/semantic_map_annotator.py) (Flask + Pillow + PyYAML), servindo a interface HTML5 Canvas em [`web_annotator/`](web_annotator/) e o catálogo inicial de 11 ícones `.png` RGBA ($128 \times 128$) em `assets/icons/` (com upload de ícones customizados em `assets/icons/custom/`).
- **Uso**:
  ```bash
  make annotate_map MAP_NAME=residentes_1_andar_completo_26_11_26
  # Abra http://127.0.0.1:8765 no navegador
  ```
- **Persistência**: salva atomicamente em `src/phd/social_perception/config/semantics/<map_name>/semantics.yaml`, com todas as geometrias expressas no frame métrico `map` (metros/radianos) e referência explícita a `map.yaml` e `map.pgm`:
  - `zones`: polígonos fechados (`corridor_wide`, `corridor_narrow`, `hall`, `elevator_hall`, `room`, `open`), largura nominal e seta de fluxo opcional.
  - `portals`: segmentos `[p1, p2]` livres (`free`, `R/U`, verde) ou restritos (`restricted`, `U/R-permissão`, vermelho) + `trigger_radius_m`.
  - `blind_corners`: vértice $\mathbf{v}$ e dois braços sobre as paredes (`arm1_end`, `arm2_end`) formando `"L"` tracejado laranja + `alert_radius_m`.
  - `interactive_elements`: pontos `(x, y)` com modo `R/U` (verde) ou `U` (amarelo), flag booleana `critical` (`*`) e `interaction_radius_m`.
  - `affordances`: polígonos de *activity space* (`chairs`, `tables`, `vending_machine`, `elevator`, `reception`, `coffee`, `custom`) com vínculo opcional `linked_element_id`.
  - `icons`: arquivos `.png` posicionados com `(x, y, width_m, height_m, yaw_rad, opacity)`.

### 7.2 Módulo 2 — Parser em Runtime (`semantic_map_node`)

Implementado em [`semantic_map.hpp`](include/social_perception/semantic_map.hpp), [`semantic_map.cpp`](src/semantic_map.cpp) (C++17 puro + `yaml-cpp`, triangulação *ear-clipping* para polígonos côncavos) e [`semantic_map_node.cpp`](src/semantic_map_node.cpp), com *hot-reload* automático ao salvar o `semantics.yaml` pelo editor web:

1. **Aproximação de *Blind Corner***: dadas as direções unitárias das paredes $\hat{\mathbf{w}}_1, \hat{\mathbf{w}}_2$, a bissetriz interna $\hat{\mathbf{b}} = (\hat{\mathbf{w}}_1 + \hat{\mathbf{w}}_2) / \|\hat{\mathbf{w}}_1 + \hat{\mathbf{w}}_2\|$ e as normais externas $\hat{\mathbf{n}}_i$ ($\hat{\mathbf{n}}_i \cdot \hat{\mathbf{b}} \le 0$), ativa `blind_corner_approaching = true` quando:
   - $\|\mathbf{p}_r - \mathbf{v}\| \le r_{\text{alert}}$ (com histerese $1.15\,r_{\text{alert}}$),
   - direção de movimento/heading $\hat{\mathbf{d}}_r$ aponta para $\mathbf{v}$ dentro do meio-ângulo `blind_corner_approach_half_angle_rad`, e
   - ao menos um dos braços segue ocluído: $\min\!\big((\mathbf{p}_r - \mathbf{v})\cdot\hat{\mathbf{n}}_1,\; (\mathbf{p}_r - \mathbf{v})\cdot\hat{\mathbf{n}}_2\big) \le \epsilon_{\text{clear}}$.
2. **Áreas de Affordance (*Activity Space*)**: controlável via `affordance_require_dwell_or_low_speed`:
   - `true` (padrão): exige pedestre ativo (`detected != "false"`) no polígono com $\|\mathbf{v}_p\| \le v_{\max}$ (`0.35 m/s`), `is_stationary == 1` ou permanência `dwell_time >= 0.50 s`.
   - `false`: ativação puramente espacial imediata ao entrar no polígono.
3. **Mudança de Corredor / Zona**: dispara `pedestrian_changed_zone = true` (mantido por `zone_transition_hold_sec = 3.0 s`) em cruzamento direto entre zonas ou quando um pedestre entra em `[OCC]` / `detected="false"` próximo a fronteira, portal ou *blind corner* com velocidade prévia $\|\mathbf{v}_{\text{last}}\| \ge 0.15\text{ m/s}$ cuja extrapolação $\mathbf{p}_{\text{last}} + \mathbf{v}_{\text{last}}\tau$ atinge outra zona.
4. **Saídas e Debug RViz**:
   - `/social_interfaces/sim/predicates` (`social_signs_msgs/msg/SocialPredicateArray`)
   - `/social_perception/semantic_context` (`social_signs_msgs/msg/SemanticContext`)
   - `/social_perception/semantic_markers_static` (`transient_local`): quando `render_icons: false` (padrão, menor custo de CPU), exibe retângulos orientados + labels; quando `render_icons: true`, gera wrappers COLLADA `.dae` texturizados em cache (`~/.cache/social_perception/dae_icons/`) para exibir os próprios `.png` no chão do RViz.
   - `/social_perception/semantic_markers`: destaques dinâmicos (anel laranja de *blind corner*, contorno ciano `[ACTIVE SPACE]` e setas magenta de mudança de corredor).

---

## 8. Referências Bibliográficas

1. **Dietmayer, K., Sparbert, J., & Streller, D.** (2001). *Model based object classification and object tracking in traffic scenes from range images*. IEEE Intelligent Vehicles Symposium (IV).
2. **Taubin, G.** (1991). *Estimation of planar curves, surfaces, and nonplanar space curves defined by implicit equations with applications to edge and range image segmentation*. IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI), 13(11), 1115–1138.
3. **Beyer, L., Hermans, A., & Leibe, B.** (2017). *DROW: Real-time deep learning-based wheelchair detection in 2-D range data*. IEEE Robotics and Automation Letters (RA-L), 2(2), 585–592.
4. **Bierman, G. J.** (1977). *Factorization Methods for Discrete Sequential Estimation*. Academic Press.
5. **Kuhn, H. W.** (1955). *The Hungarian method for the assignment problem*. Naval Research Logistics Quarterly, 2(1–2), 83–97.
6. **Murty, K. G.** (1968). *An algorithm for ranking all assignments in order of increasing cost*. Operations Research, 16(3), 682–687.
7. **Reid, D.** (1979). *An algorithm for tracking multiple targets*. IEEE Transactions on Automatic Control, 24(6), 843–854.
8. **Hall, E. T.** (1966). *The Hidden Dimension*. Anchor Books / Doubleday.
9. **Kendon, A.** (1990). *Conducting Interaction: Patterns of Behavior in Focused Encounters*. Cambridge University Press.
10. **Mohamed, Y., & Lemaignan, S.** (2021). *ROS for Human-Robot Interaction (ROS4HRI / REP-155)*. IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS).
