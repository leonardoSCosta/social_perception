# Figuras Científicas em TikZ/PGFPlots — Guia Detalhado de Símbolos e Equações

Este diretório contém **9 figuras vetoriais standalone** em TikZ/PGFPlots (padrão IEEE/IROS/ICRA em inglês, paleta *colorblind-safe* Okabe–Ito e tipografia matemática Computer Modern), construídas diretamente a partir das equações implementadas nos pacotes `social_perception` e `nav2_proxemic_layer`.

## Compilação e Inclusão em LaTeX (Tese / Artigos)

```bash
# Recompilar todas as figuras (.tex -> img/*.pdf e img/*.png em 300 DPI):
make -C src/phd/social_perception/docs
```

Exemplo de inclusão em LaTeX:
```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=\linewidth]{img/02_lidar_deskew_egomotion_cov.pdf}
  \caption{Intra-scan SLERP deskewing and ego-motion-induced anisotropic covariance inflation.}
  \label{fig:deskew_egomotion}
\end{figure}
```

---

## Figura 1 — Arquitetura Geral Multi-Modal (`01_architecture_overview`)
- **Arquivos**: [`tikz/01_architecture_overview.tex`](tikz/01_architecture_overview.tex) | [`img/01_architecture_overview.pdf`](img/01_architecture_overview.pdf)

### Explicação Detalhada
A figura apresenta o fluxo de dados de ponta a ponta da camada de percepção social, dividida em quatro colunas:
1. **Onboard Sensors (`slinky_pro`)**: reúne as fontes de dados embarcadas — LiDAR 2D horizontal a $z \approx 0.20\text{ m}$ ($10\text{ Hz}$), odometria filtrada por EKF a $60\text{ Hz}$, mapa estático `/map` + `/keepout_filter_mask`, câmera RGB superior a $z \approx 1.41\text{ m}$ e sensores opcionais (profundidade 2D RGB-D a $30\text{ cm}$ e nós ROS4HRI externos).
2. **Detectores de Entrada (Nós 1 e 2)**:
   - `lidar_leg_detector_node`: retifica o scan por SLERP em `odom`, segmenta via Dietmayer + IEPF com rejeição de paredes e quinas em "L", filtra contra o `/map`, ajusta círculos via Taubin SVD (com suporte a pernas frontais densas), pareia pernas e calcula a covariância anisotrópica $\Sigma_{\text{LiDAR}}$.
   - `body_detector_2d_node`: executa YOLOv8n ($320\times 320$, `opset=12`) em CPU via ONNX Runtime C++ 1.19.0, mantém IDs temporais 2D via IoU e projeta **cones angulares horizontais** ($\beta \pm \Delta\beta_{\text{bbox}}$) imunes a *roll/pitch*.
3. **Rastreador Multi-Modal (Nó 3 — `pedestrian_tracker_node`)**: opera no referencial contínuo `odom` combinando `PointClusterLocker` (para pistas *Hard*), fusão *bearing-only* 1D + descoberta LiDAR em cones RGB a $6\text{–}8\text{ m}$, associação MHT de Murty com SR-EKF, máquina de estados *Soft $\to$ Hard* + oclusão `[OCC]` e detecção de grupos conversacionais (*F-Formations*).
4. **Consumidores (Navegação Social e HRI)**: publica `/people` para a camada proxêmica (`nav2_proxemic_layer`) e para o controlador social (`Nav2 MPPI Controller` com `social_mppi_critics`), além dos tópicos e TFs padrão **ROS4HRI (REP-155)**.

### Glossário de Símbolos da Figura 1
| Símbolo | Significado |
| :--- | :--- |
| $z$ | Altura de montagem do sensor em relação ao piso (`base_footprint`), em metros. |
| $v_{\text{rob}}, \omega_{\text{rob}}$ | Velocidades linear ($\text{m/s}$) e angular ($\text{rad/s}$) do robô vindas da odometria EKF. |
| $[t_{\text{start}}, t_{\text{end}}]$ | Intervalo temporal entre o primeiro e o último feixe de uma varredura do LiDAR ($\approx 100\text{ ms}$). |
| $\Sigma_{\text{LiDAR}}$ | Matriz de covariância posicional $2\times 2$ anisotrópica compensada por ego-motion. |
| $(u_{\text{center}}, c_y)$ | Centro horizontal da *bounding box* sobre a linha óptica central vertical da imagem. |
| $\beta \pm \Delta\beta_{\text{bbox}}$ | Azimute horizontal do pedestre e meia-abertura angular da sua *bounding box* em `odom`. |
| $r_{\text{eff}}$ | Raio efetivo adaptativo da zona pessoal circular no `PointClusterLocker`. |
| $\chi^2_{2,0.99}$ | Limiar estatístico qui-quadrado com 2 graus de liberdade a $99\%$ de confiança ($9.2103$). |
| $K$, $N$ | Número máximo de hipóteses globais de Murty ($K=10$) e janela de poda *N-scan* ($N=6$). |
| $S_k$, $P_k = S_k S_k^T$ | Fator triangular inferior de Cholesky da covariância de estado no SR-EKF. |
| $\Phi_i(q)$ | Campo escalar proxêmico (mistura de Gaussianas assimétricas) avaliado no ponto $q$. |

---

## Figura 2 — *Deskewing* SLERP e Incerteza Anisotrópica de Ego-Motion (`02_lidar_deskew_egomotion_cov`)
- **Arquivos**: [`tikz/02_lidar_deskew_egomotion_cov.tex`](tikz/02_lidar_deskew_egomotion_cov.tex) | [`img/02_lidar_deskew_egomotion_cov.pdf`](img/02_lidar_deskew_egomotion_cov.pdf)

### Explicação Detalhada
- **Painel (a) — *Intra-Scan SLERP Deskewing***:
  Um LiDAR 2D rotativo a $10\text{ Hz}$ leva $\Delta T_{\text{scan}} \approx 100\text{ ms}$ para completar uma volta. Se o robô estiver girando com velocidade angular $\omega_{\text{rob}}$, a pose do sensor muda continuamente entre $t_{\text{start}}$ e $t_{\text{end}}$. Sem compensação (*Raw scan*, curva laranja tracejada), uma parede perfeitamente reta aparece encurvada/rotacionada em $\Delta\theta = \omega_{\text{rob}}\Delta T_{\text{scan}}$. Com o *deskewing* via interpolação **SLERP** da transformação $T_{\text{odom}\leftarrow\text{laser}}(t_i)$ para cada feixe $i$ (com tolerância de buffer $\tau_{\text{filter}} = \Delta T_{\text{scan}} + 15\text{ ms}$), a parede é reconstruída reta em `odom` (linha verde).
- **Painel (b) — O que é Incerteza Anisotrópica e qual seu impacto prático na detecção e rastreamento**:
  Uma incerteza é dita **isotrópica** quando o erro é igual em todas as direções (um círculo) e **anisotrópica** quando o erro é muito maior em uma direção do que na outra (uma **elipse alongada**).
  - **Origem física**: mesmo após o *deskewing*, existe um pequeno resíduo de sincronismo temporal $\tau_{\text{sync}} \approx 35\text{ ms}$ entre o relógio serial do LiDAR e a odometria. Durante um giro do robô ($\omega_{\text{rob}} \neq 0$), um erro de tempo $\tau_{\text{sync}}$ produz um erro angular $\delta\theta = |\omega_{\text{rob}}|\,\tau_{\text{sync}}$. A uma distância $r$, esse erro angular desloca o ponto **perpendicularmente ao feixe** (direção **tangencial**) em $\Delta s_t = r\,|\omega_{\text{rob}}|\,\tau_{\text{sync}}$ — crescendo linearmente com $r$! Já ao longo do feixe (direção **radial**), o giro do robô quase não altera a distância medida, restando apenas o termo pequeno $v_{\text{rob}}\,\tau_{\text{sync}}$.
  - **Leitura das curvas no gráfico (b)**: a $r = 8\text{ m}$ com $\omega = 1.0\text{ rad/s}$, o desvio radial $\sigma_r \approx 0.11\text{ m}$ permanece pequeno, enquanto o desvio tangencial $\sigma_t \approx 0.31\text{ m}$ quase **triplica** — esticando a elipse $2\sigma$ lateralmente como ilustrado no Painel (a).
  - **Impacto prático no pipeline**: ao passar $\Sigma_{\text{LiDAR}}$ para o SR-EKF e para o MHT:
    1. **Evita perda de pista (*track break*) em curvas**: o *gating* de Mahalanobis se abre automaticamente na direção tangencial (onde o erro de giro realmente ocorre) sem perder precisão na distância radial;
    2. **Evita falsas velocidades laterais**: o SR-EKF aplica ganho de Kalman menor na direção tangencial durante giros, impedindo que o vetor velocidade do pedestre "balancie" para os lados apenas porque o robô girou;
    3. **Reduz falsos positivos**: a elipse rotacionada por $R(\theta_{\text{beam}})$ reflete fielmente a geometria do sensor no referencial `odom`.

### Equações e Glossário de Símbolos da Figura 2
$$\sigma_r(r) = \sqrt{\sigma_0^2 + (0.012\,r)^2 + (v_{\text{rob}}\,\tau_{\text{sync}})^2}, \qquad \sigma_t(r, \omega) = \sqrt{\sigma_0^2 + (0.015\,r)^2 + (r\,|\omega_{\text{rob}}|\,\tau_{\text{sync}})^2}$$
$$\Sigma_{\text{LiDAR}} = R(\theta_{\text{beam}})\,\mathrm{diag}(\sigma_r^2, \sigma_t^2)\,R(\theta_{\text{beam}})^T$$

| Símbolo | Significado |
| :--- | :--- |
| $t_{\text{start}}, t_{\text{end}}$ | Instantes de tempo do primeiro e do último feixe da varredura LiDAR. |
| $\Delta T_{\text{scan}}$ | Duração total da varredura completa do LiDAR ($\approx 100\text{ ms}$). |
| $\tau_{\text{filter}}$ | Tolerância temporal do `tf2_ros::MessageFilter` ($\Delta T_{\text{scan}} + 15\text{ ms}$) para aguardar $t_{\text{end}}$ sem erro de extrapolação futura. |
| $T_{\text{odom}\leftarrow\text{laser}}(t_i)$ | Transformação rígida interpolada por SLERP do frame do laser para `odom` no instante do feixe $i$. |
| $\Delta\theta = \omega_{\text{rob}}\Delta T_{\text{scan}}$ | Distorção angular acumulada durante a varredura caso não haja *deskewing*. |
| $\theta_{\text{beam}}$ | Azimute do feixe que atingiu o pedestre em `odom`; define a matriz de rotação $R(\theta_{\text{beam}})$. |
| $\sigma_0$ | Desvio-padrão posicional basal do detector (`0.06 m` para pares `PAIR`). |
| $\tau_{\text{sync}}$ | Incerteza residual de sincronismo temporal LiDAR–odometria (`0.035 s`). |
| $\sigma_r, \sigma_t$ | Desvios-padrão radial (ao longo do feixe) e tangencial (perpendicular ao feixe), em metros. |
| $2\sigma_r, 2\sigma_t$ | Semi-eixos da elipse de confiança $2\sigma$ ($\approx 86\%$ em 2D) da matriz $\Sigma_{\text{LiDAR}}$. |

---

## Figura 3 — Segmentação Dietmayer, IEPF, Quinas em "L" e Ajuste Circular de Taubin (`03_lidar_segmentation_taubin`)
- **Arquivos**: [`tikz/03_lidar_segmentation_taubin.tex`](tikz/03_lidar_segmentation_taubin.tex) | [`img/03_lidar_segmentation_taubin.pdf`](img/03_lidar_segmentation_taubin.pdf)

### Explicação Detalhada
- **Painel (a) — Segmentação Adaptativa, IEPF e Rejeição de Quinas em "L"**:
  1. Primeiro, o critério de **Dietmayer** agrupa pontos consecutivos cuja distância seja menor que $c_0 + c_1\min(r_i, r_{i-1})$, separando o par de pernas (verde) da estrutura da parede/estante (laranja/âmbar) quando há um salto $\Delta d$ maior que esse limiar.
  2. Sobre cada segmento inicial de extremidades $\mathbf{p}_a$ e $\mathbf{p}_b$, o algoritmo **IEPF (*Iterative End-Point Fit*)** traça a corda tracejada $\overline{\mathbf{p}_a\mathbf{p}_b}$ e encontra o ponto interno mais distante $\mathbf{p}_{k^*}$ (a quina de $90^\circ$). Como a distância perpendicular $d_\perp(\mathbf{p}_{k^*}) > \varepsilon_{\text{IEPF}}$, o segmento é dividido em $\mathbf{p}_{k^*}$.
  3. O subsegmento longo ($\overline{\mathbf{p}_a\mathbf{p}_{k^*}}$, $L \ge 0.45\text{ m}$ e $\text{RMSE} \le 2.8\text{ cm}$) é rejeitado como **parede plana**. O subsegmento curto contíguo ($\overline{\mathbf{p}_{k^*}\mathbf{p}_b}$) tem comprimento semelhante ao de uma perna, mas é rejeitado como **toco de quina em "L" (*L-Corner Stub*)** por estar adjacente em índice ($|\Delta\text{idx}| \le 4$) e em espaço ($d \le 0.15\text{ m}$) à ponta da parede rejeitada.
  4. Todo esse processo ocorre **antes** da filtragem por `/map`, evitando que paredes mal alinhadas sejam fatiadas em falsas pernas.
- **Painel (b) — Ajuste Circular de Taubin (SVD), Pareamento e Pernas Frontais Densas**:
  - **Parte superior (distância média)**: para cada canela sobrevivente, o método algébrico de **Taubin** monta a matriz $M$ centrada na média $\bar{\mathbf{p}}$ e obtém o vetor singular mínimo $[A, B, C]^T$ via SVD, estimando o centro $\mathbf{c}_1, \mathbf{c}_2$ e o raio $R$ sem instabilidade numérica. Dois candidatos com distância $d_{ij} \in [0.10, 0.50]\text{ m}$ formam um par (`PAIR`) no ponto médio $\mathbf{p}_{\text{pair}}$.
  - **Parte inferior (curta distância $< 1\text{ m}$, `DenseBoost`)**: muito perto do robô, cada perna/calçado gera um segmento frontal quase reto de $25\text{–}32\text{ cm}$ com até $350$ pontos ($R > 2.2\,R_{\max}$). O classificador aceita esses segmentos quando há saltos limpos de profundidade nas duas bordas (`boundary_jump_score = 1.0`), formando o `PAIR` enquanto paredes longas ($L \ge 0.45\text{ m}$) continuam rejeitadas pelo IEPF.

### Glossário de Símbolos da Figura 3
| Símbolo | Significado |
| :--- | :--- |
| $\mathbf{p}_a, \mathbf{p}_b$ | Primeiro e último ponto de um segmento candidato analisado pelo algoritmo IEPF. |
| $\mathbf{p}_{k^*}$ | Ponto interno do segmento com máxima distância perpendicular à corda $\overline{\mathbf{p}_a\mathbf{p}_b}$ (ponto de quebra IEPF). |
| $d_\perp(\mathbf{p}_{k^*})$ | Distância ortogonal de $\mathbf{p}_{k^*}$ à reta suporte $\overline{\mathbf{p}_a\mathbf{p}_b}$. |
| $\varepsilon_{\text{IEPF}}$ | Limiar de divisão recursiva do IEPF (`iepf_split_threshold = 0.06 m`). |
| $L$, $\text{RMSE}$ | Comprimento de corda e erro quadrático médio ortogonal usados para identificar paredes ($L \ge 0.45\text{ m}$, $\text{RMSE} \le 2.8\text{ cm}$). |
| $|\Delta\text{idx}|, d$ | Diferença de índice angular do feixe ($\le 4$) e distância euclidiana ($\le 0.15\text{ m}$) até a extremidade de uma parede rejeitada (critério de *L-Corner Stub*). |
| $\Delta d, c_0, c_1, r_i$ | Distância entre pontos consecutivos, constantes do critério de Dietmayer (`0.12 m` e `0.035`) e alcance do feixe $i$. |
| $\bar{\mathbf{p}}, \mathbf{u}_k = (u_{x,k}, u_{y,k})$ | Centroide do cluster e coordenadas transladadas $\mathbf{u}_k = \mathbf{p}_k - \bar{\mathbf{p}}$. |
| $z_k, \bar{z}$ | Raio quadrático centrado $z_k = u_{x,k}^2 + u_{y,k}^2$ e sua média $\bar{z} = \frac{1}{m}\sum z_k$. |
| $M_k, A, B, C$ | $k$-ésima linha da matriz de Taubin $[z_k-\bar{z}, u_{x,k}, u_{y,k}]$ e componentes do vetor singular mínimo obtido via SVD. |
| $\mathbf{c}_1, \mathbf{c}_2, R$ | Centros e raio estimados das canelas pelo ajuste de Taubin. |
| $\mathbf{p}_{\text{pair}}, d_{ij}$ | Ponto médio do par bipedal (`PAIR`) e distância centro-a-centro entre as duas pernas ($[0.10, 0.50]\text{ m}$). |
| $W, R_{\max}$ | Largura de corda de uma perna ($[0.075, 0.32]\text{ m}$) e raio máximo nominal de canela (`0.18 m`). |

---

## Figura 4 — Cone Angular Horizontal Imune a *Roll/Pitch* e Divergência do Modo `GROUND` (`04_rgb_bearing_cone`)
- **Arquivos**: [`tikz/04_rgb_bearing_cone.tex`](tikz/04_rgb_bearing_cone.tex) | [`img/04_rgb_bearing_cone.pdf`](img/04_rgb_bearing_cone.pdf)

### Explicação Detalhada
- **Painel (a) — Estimação Angular Horizontal**:
  No plano da imagem ($W\times H$), em vez de usar a base dos pés ($v_{\text{bottom}}$), projeta-se o centro horizontal $u_c$ e as bordas $u_L, u_R$ da *bounding box* sobre a linha óptica horizontal $v = c_y$ (onde $y_{\text{opt}} = 0$). Isso desacopla completamente o azimute $\beta$ de pequenos erros de *roll* da câmera e de trepidações verticais na detecção dos pés, gerando em `odom` um cone angular preciso $[\beta - \Delta\beta_{\text{bbox}},\; \beta + \Delta\beta_{\text{bbox}}]$ centrado sobre o cluster real do LiDAR.
- **Painel (b) — Divergência Não-Linear do Modo `GROUND`**:
  O gráfico plota exatamente a distância estimada $\hat{r}_{\text{ground}}$ pela interseção raio–solo para uma câmera a $h_{\text{cam}} = 1.41\text{ m}$ sob pequenos erros de inclinação (*pitch*) $\Delta\phi \in \{0^\circ, -2^\circ, -4^\circ, -6^\circ\}$. Enquanto perto ($2\text{ m}$) o erro é moderado, a $6\text{–}7\text{ m}$ um desvio mecânico de apenas $-4^\circ$ a $-6^\circ$ faz o alcance estimado divergir para $9\text{–}14\text{ m}$ (e infinito quando o raio fica paralelo ao piso). Essa sensibilidade física justifica matematicamente o uso da câmera monocular em modo **bearing-only** na fusão com o LiDAR.

### Glossário de Símbolos da Figura 4
| Símbolo | Significado |
| :--- | :--- |
| $W \times H$ | Resolução da imagem RGB (ex.: $640\times 480$ px). |
| $(c_x, c_y), f_x$ | Ponto principal (centro óptico em pixels) e distância focal horizontal da matriz intrínseca $K$. |
| $u_L, u_c, u_R$ | Coordenadas horizontais (px) das bordas esquerda, centro e direita da *bounding box* 2D. |
| $v_{\text{bottom}}$ | Coordenada vertical (px) da base da *bounding box* (pés do pedestre). |
| $y_{\text{opt}}$ | Coordenada vertical normalizada no frame óptico $(v - c_y)/f_y$; zerada ($y_{\text{opt}} = 0$) ao amostrar sobre $v = c_y$. |
| $R_{\text{opt}}, \mathbf{d}_c$ | Matriz de rotação do frame óptico para `odom` e vetor diretor horizontal do centro da *bbox* em `odom`. |
| $\mathbf{o}_{\text{cam}}, +x_{\text{cam}}$ | Origem 2D da câmera em `odom` e seu eixo óptico frontal. |
| $\beta, \beta_L, \beta_R$ | Azimutes horizontais (rad) em `odom` do centro e das bordas esquerda/direita da *bbox*. |
| $\Delta\beta_{\text{bbox}}$ | Meia-abertura angular da *bbox* ($\frac{1}{2}|\Delta_\angle(\beta_L, \beta_R)|$), onde $\Delta_\angle$ é a menor diferença angular em $[-\pi, \pi]$. |
| $h_{\text{cam}}$ | Altura da câmera RGB em relação ao solo (`1.41 m`). |
| $r_{\text{true}}, \hat{r}_{\text{ground}}$ | Distância horizontal real do pedestre e distância estimada pela interseção raio–solo (`GROUND`). |
| $\Delta\phi, \Delta\phi_{\text{pitch}}$ | Erro residual de *pitch* (inclinação vertical) entre a montagem física da câmera e o URDF. |

---

## Figura 5 — Fusão *Bearing-Only*, Descoberta a 6–8 m e Máquina de Estados *Soft $\to$ Hard* (`05_bearing_fusion_soft_hard_fsm`)
- **Arquivos**: [`tikz/05_bearing_fusion_soft_hard_fsm.tex`](tikz/05_bearing_fusion_soft_hard_fsm.tex) | [`img/05_bearing_fusion_soft_hard_fsm.pdf`](img/05_bearing_fusion_soft_hard_fsm.pdf)

### Explicação Detalhada
- **Painel (a) — Dois Casos de Fusão Angular**:
  - **Case 1 (Cone azul, topo)**: o cone angular RGB casa em 1D com a pista *Hard* já existente (`p0001` a $7.0\text{ m}$). O tracker apenas vincula `hri_body_id` e renova o suporte visual — **sem puxar a distância do LiDAR** e **bloqueando** o nascimento de uma pista fantasma na distância monocular errada ($3.8\text{ m}$, marcado com X laranja).
  - **Case 2 (Cone âmbar, base)**: o cone RGB não possui nenhuma pista *Hard* em seu interior. O `PointClusterLocker::extractClustersInBearingCones` filtra paredes/mapa e extrai um cluster euclidiano de apenas 5 pontos esparsos a $7.0\text{ m}$ (que falharia no detector circular `PAIR`), criando uma pista com posição LiDAR exata (`p0002 [SOFT]`).
- **Painel (b) — Máquina de Estados em Dois Níveis (*Soft $\to$ Hard*)**:
  - Pistas descobertas pelo cone RGB a 6–8 m confirmam em $3$ hits como **`ConfirmedSoft`** (`[SOFT]`, confiabilidade $\le 0.65$) mesmo que a pessoa esteja completamente parada, permitindo que o planejador social já a respeite. Contudo, **não** ativam o `PointClusterLocker` e são descartadas em $1.0\text{ s}$ se o cone RGB sair de cima delas (impedindo que cadeiras/mesas alinhadas no fundo virem obstáculos permanentes).
  - Assim que o pedestre apresenta movimento real em `odom` ($\Delta d \ge 0.15 + k_\omega|\omega|$ e $v \ge 0.12\text{ m/s}$, já descontando o movimento do robô) ou recebe uma detecção `PAIR`, a pista promove-se para **`ConfirmedHard`**, ativando o `PointClusterLocker` e a retenção de oclusão **`Occluded [OCC]`**.

### Glossário de Símbolos da Figura 5
| Símbolo | Significado |
| :--- | :--- |
| `p0001`, `p0002 [SOFT]` | Identificadores persistentes de pedestres (confirmado *Hard* vs *Soft*). |
| `hri_body_id` | Identificador REP-155 do corpo 2D (`b0001`, ...) vinculado à pista 3D. |
| $\text{rel}$ | Confiabilidade da pista publicada em `/people` (limitada a $0.65$ enquanto *Soft*). |
| $\Delta d$ | Deslocamento líquido em `odom` desde a posição de nascimento $\mathbf{p}_{\text{birth}}$ ($\|\mathbf{p}_k - \mathbf{p}_{\text{birth}}\|_2$). |
| $d_{\min}, k_\omega$ | Deslocamento mínimo para confirmação por LiDAR (`0.20 m`) e penalidade proporcional ao giro do robô (`0.25 m/(rad/s)`). |
| $\omega, \omega_{\text{rob}}$ | Velocidade angular instantânea do robô ($\text{rad/s}$). |
| $v$ | Velocidade escalar filtrada do pedestre no SR-EKF ($\|\mathbf{v}_k\|_2$ em `odom`). |
| $\gamma$ | Fator de amortecimento de velocidade durante oclusão (`occluded_velocity_damping = 0.88`). |
| $N$ | Número de pontos LiDAR no cluster capturado pelo `PointClusterLocker` (descarta se $N > 500$ ou em falha contínua em visada limpa). |

---

## Figura 6 — `PointClusterLocker`: Gate Adaptativo, Partição de Voronoi e Centroide Voxelizado (`06_point_cluster_lock_voronoi_voxel`)
- **Arquivos**: [`tikz/06_point_cluster_lock_voronoi_voxel.tex`](tikz/06_point_cluster_lock_voronoi_voxel.tex) | [`img/06_point_cluster_lock_voronoi_voxel.pdf`](img/06_point_cluster_lock_voronoi_voxel.pdf)

### Explicação Detalhada
- **Painel (a) — Gate da Zona Pessoal e Para que Serve a Bissetriz de Voronoi**:
  Após a confirmação *Hard* de um pedestre, o `PointClusterLocker` define um gate circular de raio adaptativo $r_{\text{eff}}$ ao redor da posição predita $\hat{\mathbf{p}}_i$ (já sobre pontos de primeiro plano com paredes removidas pelo pré-filtro IEPF + `/map`).
  - **Por que a bissetriz de Voronoi é essencial?** Quando dois pedestres ($\hat{\mathbf{p}}_1$ e $\hat{\mathbf{p}}_2$) passam próximos (ex.: a $0.8\text{ m}$ um do outro em um corredor), seus círculos de zona pessoal ($r_{\text{eff}} \ge 0.50\text{ m}$) **se sobrepõem**. Sem uma regra de partição, pontos das pernas do Pedestre 2 que caem na lente de interseção poderiam ser engolidos pela busca euclidiana do Pedestre 1 — "roubando" pontos, puxando o centroide de ambos para o meio e causando **troca de ID (*ID-switch*) ou fusão das pistas**.
  - A **bissetriz de Voronoi** (reta roxa tracejada perpendicular ao segmento $\overline{\hat{\mathbf{p}}_1\hat{\mathbf{p}}_2}$ passando pelo ponto médio) particiona o plano atribuindo **cada ponto do laser exclusivamente à pista predita mais próxima**. Assim, mesmo com gates sobrepostos, cada pista clusteriza apenas seus próprios pontos via componentes conexos euclidianos ($d_{\text{euclid}} \le 0.35\text{ m}$).
- **Painel (b) — Centroide Voxelizado de $3\text{ cm}$ vs. Média Bruta Enviesada**:
  Quando uma perna está ligeiramente mais próxima ou mais exposta ao laser (ex.: $12$ pontos na perna esquerda vs. $3$ pontos na direita), a média aritmética simples (*Raw mean*, X laranja) é fortemente puxada para o lado da perna mais densa, gerando oscilações artificiais na posição e na velocidade durante a passada. Discretizando o cluster em uma grade de voxels de $\Delta v = 3\text{ cm}$ e calculando a média dos centroides dos **voxels ocupados** ($\mathbf{c}_{\text{voxel}}$, círculo roxo), ambas as pernas passam a ter peso geométrico equivalente ($3$ voxels cada), removendo o viés de densidade angular.

### Glossário de Símbolos da Figura 6
| Símbolo | Significado |
| :--- | :--- |
| $\hat{\mathbf{p}}_1, \hat{\mathbf{p}}_2$ | Posições preditas pelo SR-EKF ($\hat{\mathbf{p}}_{k|k-1}$) para duas pistas *Hard* adjacentes. |
| $r_{\text{zone}}$ | Raio basal da zona pessoal circular (`lock_personal_zone_radius = 0.50 m`). |
| $k_\sigma, \sigma_{\text{pos}}$ | Ganho de expansão por incerteza (`1.0`) e desvio-padrão posicional do SR-EKF ($\sqrt{\frac{1}{2}(P_{xx}+P_{yy})}$). |
| $r_{\text{eff}}, r_{\text{eff},1}$ | Raio efetivo do gate circular limitado em $[0.50, 0.85]\text{ m}$. |
| $d_{\text{euclid}}$ | Distância euclidiana máxima ponto-a-ponto para conectar as pernas num único cluster (`0.35 m`). |
| $N, D$ | Cardinalidade do cluster (válida em $[3, 500]$ pts) e diâmetro máximo admitido ($\le 0.85\text{ m}$). |
| $\mathcal{V}, v, \|v\|$ | Conjunto de células (voxels) ocupadas na grade de $\Delta v = 0.03\text{ m}$, um voxel individual e a quantidade de pontos dentro dele. |
| $\mathbf{c}_{\text{voxel}}$ | Centroide regularizado por voxels, imune a desequilíbrios de densidade entre as duas pernas. |

---

## Figura 7 — SR-EKF, *Gating* $\chi^2$ de Mahalanobis e Árvore MHT de Murty (`07_srekf_mht_murty`)
- **Arquivos**: [`tikz/07_srekf_mht_murty.tex`](tikz/07_srekf_mht_murty.tex) | [`img/07_srekf_mht_murty.pdf`](img/07_srekf_mht_murty.pdf)

### Explicação Detalhada
- **Painel (a) — SR-EKF e O que é o *Gating* $\chi^2$ de Mahalanobis**:
  No ciclo de filtragem, o **SR-EKF** propaga diretamente a raiz quadrada (fator de Cholesky $S_k$, onde $P_k = S_k S_k^T$), garantindo que a matriz de covariância nunca perca simetria nem se torne não positiva-definida por erro numérico.
  - **Como funciona o $\chi^2$ Gating?** Antes de associar uma medição $\mathbf{z}_j$ à posição predita $\hat{\mathbf{z}}_i$, calcula-se o resíduo (inovação) $\boldsymbol{\nu}_{ij} = \mathbf{z}_j - \hat{\mathbf{z}}_i$. Em vez de usar um raio euclidiano fixo, calcula-se a **distância quadrática de Mahalanobis** $d_M^2(i, j) = \boldsymbol{\nu}_{ij}^T S_{ij}^{-1}\boldsymbol{\nu}_{ij}$, que normaliza o erro pela incerteza combinada da pista e do sensor ($S_{ij} = H P_{i|i-1} H^T + R_j$).
  - Estatisticamente, para medições 2D gaussianas, $d_M^2$ segue uma distribuição qui-quadrado $\chi^2$ com $2$ graus de liberdade: o limiar $\gamma_{\chi^2} = 9.2103$ define a **elipse de $99\%$ de confiança** (curva azul contínua). Assim, $\mathbf{z}_1$ (dentro da elipse) é aceita como candidata com custo de log-verossimilhança $C_{ij}$, enquanto $\mathbf{z}_2$ (fora da elipse, $d_M^2 > 9.2103$) é rejeitada imediatamente como *clutter*/outra pessoa — sem sequer entrar na otimização de atribuição.
- **Painel (b) — Como Funciona a Árvore de Hipóteses MHT de Murty**:
  Quando dois pedestres (`p0001` e `p0002`) se cruzam em "X" no instante $t_k$, ambas as detecções $z_1$ e $z_2$ podem cair dentro dos gates das duas pistas. Um rastreador simples (GNN/Húngaro único) toma uma única decisão definitiva em $t_k$ — se errar, ocorre um *ID-switch* irreversível.
  - O **MHT (*Multiple Hypothesis Tracking*)** usa o algoritmo de **Murty (1968)** para ramificar o mundo raiz $W_0$ nas $K$ melhores atribuições globais simultâneas: o ramo $H_1$ mantém as identidades ($1\to z_1, 2\to z_2$, log-verossimilhança $\ell_1 = -1.2$) e o ramo $H_2$ testa a troca ($1\to z_2, 2\to z_1$, $\ell_2 = -2.9$).
  - No passo seguinte ($t_{k+1}$), quando os pedestres se separam seguindo suas velocidades coerentes, o ramo correto ($H_{11}$) acumula peso posterior dominante ($w = 0.89$, via normalização *log-sum-exp*), enquanto o ramo de troca ($H_{21}$) cai para $w = 0.03$. Após $N = 6$ scans (**poda *N-scan***), o sistema confirma a decisão raiz vencedora e poda definitivamente o ramo incompatível ($H_2 \to H_{21}$), preservando os IDs corretos sem explosão exponencial de memória.

### Glossário de Símbolos da Figura 7
| Símbolo | Significado |
| :--- | :--- |
| $F(\Delta t), Q(\Delta t)$ | Matriz de transição de estado (velocidade constante) e covariância de ruído de processo no intervalo $\Delta t$. |
| $\mathbf{x}_{k\|k-1}, S_{k\|k-1}$ | Estado predito e fator triangular de Cholesky predito no SR-EKF. |
| $P_k = S_k S_k^T$ | Matriz de covariância $4\times 4$ reconstruída a partir de $S_k$ (garantidamente SPD). |
| $\hat{\mathbf{z}}_i, \mathbf{z}_1, \mathbf{z}_2$ | Medição predita da pista $i$, medição aceita no gate e medição rejeitada fora do gate. |
| $\boldsymbol{\nu}_{ij}$ | Vetor de inovação $\mathbf{z}_j - \hat{\mathbf{z}}_i$. |
| $S_{ij}$ | Matriz $2\times 2$ de covariância da inovação ($H P_{i|i-1} H^T + R_j$), invertida com segurança via LLT. |
| $d_M^2(i,j), \gamma_{\chi^2}$ | Distância quadrática de Mahalanobis e limiar qui-quadrado $99\%$ em 2 DOF ($9.2103$). |
| $C_{ij}$ | Custo negativo de log-verossimilhança da associação $(i, j)$ na matriz do algoritmo Húngaro/Murty. |
| $W_0, H_1, H_2, H_{11}, H_{12}, H_{21}$ | Mundo raiz em $t_{k-1}$ e mundos de hipóteses globais gerados em $t_k$ e $t_{k+1}$. |
| $\ell_1, \ell_2$ | Log-verossimilhanças acumuladas das hipóteses $H_1$ e $H_2$. |
| $w$ | Peso probabilístico posterior normalizado de cada hipótese ($\sum w = 1$ via *log-sum-exp*). |
| $K, N$ | Máximo de hipóteses globais retidas ($K=10$) e profundidade de poda *N-scan* ($N=6$). |

---

## Figura 8 — Modelo Polar de Oclusão `[OCC]` e *F-Formations* de Kendon (`08_occlusion_raycasting_fformations`)
- **Arquivos**: [`tikz/08_occlusion_raycasting_fformations.tex`](tikz/08_occlusion_raycasting_fformations.tex) | [`img/08_occlusion_raycasting_fformations.pdf`](img/08_occlusion_raycasting_fformations.pdf)

### Explicação Detalhada
- **Painel (a) — *Raycasting* Polar $O(1)$ de Oclusão e Poda contra Paredes**:
  Quando uma pista *Hard* madura ($\ge 8$ hits) deixa de receber detecção, `LaserOcclusionModel` projeta sua posição predita para coordenadas polares do LiDAR $(r_{\text{track}}, \alpha_{\text{track}})$ e consulta o feixe correspondente em tempo constante $O(1)$ via índice $i = \lfloor(\alpha_{\text{track}} - \alpha_{\min})/\Delta\alpha\rfloor$:
  - **Oclusão física (`[OCC]`)**: se existe um obstáculo mais próximo bloqueando o feixe ($r_{\text{scan}} < r_{\text{track}} - m_{\text{occ}}$), a pista entra em estado `[OCC]` por até $3.0\text{ s}$ com amortecimento suave da velocidade ($\gamma\mathbf{v}$).
  - **Linha de visada livre (*Clear LOS*)**: se o feixe atravessa a posição esperada e atinge a parede ao fundo ($r_{\text{scan}} > r_{\text{track}}$), o pedestre realmente não está mais lá e a pista é encerrada rapidamente ($0.8\text{ s}$).
  - **Poda contra paredes (*Wall prune*)**: se uma pista `[OCC]` em inércia adentrar uma célula ocupada do `/map`, é eliminada imediatamente.
- **Painel (b) — *F-Formations* de Kendon (*O-Space* e *p-Space*)**:
  Pistas confirmadas com velocidades semelhantes ($\|\mathbf{v}_i - \mathbf{v}_j\| \le 0.45\text{ m/s}$), proximidade ($d_{ij} \le 1.8\text{ m}$) e orientações convergentes $\psi_k$ formam um grupo social $G$. Projeta-se um passo $d_{\text{stride}}$ à frente de cada participante para estimar o centro $\mathbf{c}_{\text{O-Space}}$ do **O-Space** (núcleo conversacional de raio $R_O$ que o robô não deve atravessar) e o **p-Space** (envelope dos corpos de raio $R_p$).

### Glossário de Símbolos da Figura 8
| Símbolo | Significado |
| :--- | :--- |
| $r_{\text{scan}}, r_{\text{track}}$ | Distância medida pelo feixe do LiDAR e distância esperada da pista predita até o sensor. |
| $m_{\text{occ}}$ | Margem radial de oclusão (`occlusion_margin_m = 0.25 m`). |
| $\alpha_{\text{track}}, \alpha_{\min}, \Delta\alpha$ | Ângulo polar da pista no frame do laser, ângulo inicial e incremento angular do `LaserScan`. |
| $\gamma\mathbf{v}$ | Vetor velocidade amortecido durante oclusão ($\gamma = 0.88$). |
| $G, \|G\|$ | Conjunto de pedestres pertencentes a um grupo conversacional e sua cardinalidade. |
| $\mathbf{p}_k, \psi_k$ | Posição 2D e orientação social (yaw) do participante $k \in G$. |
| $d_{\text{stride}}$ | Passo de projeção frontal usado para localizar o ponto focal de interação à frente de cada participante. |
| $\mathbf{c}_{\text{O-Space}}$ ($\mathbf{c}_O$), $R_O, R_p$ | Centro estimado do *O-Space*, raio do *O-Space* e raio do envelope *p-Space*. |
| $\mathbf{v}_i, \mathbf{v}_j, d_{ij}$ | Vetores velocidade e distância interpessoal entre membros candidatos ao agrupamento. |

---

## Figura 9 — Campo Proxêmico: Mistura de Duas Gaussianas Assimétricas (`09_proxemic_gaussian_mixture`)
- **Arquivos**: [`tikz/09_proxemic_gaussian_mixture.tex`](tikz/09_proxemic_gaussian_mixture.tex) | [`img/09_proxemic_gaussian_mixture.pdf`](img/09_proxemic_gaussian_mixture.pdf)

### Explicação Detalhada
- **Painel (a) — Curvas de Nível 2D Exatas ($\Phi_i(q)$)**:
  Exibe os contornos analíticos exatos ($\Phi = 0.05, 0.20, 0.50$) da mistura assimétrica implementada em `nav2_proxemic_layer` para um pedestre caminhando a $v = 1.0\text{ m/s}$:
  - A região frontal ($y_q \ge 0$) é alongada proporcionalmente à velocidade ($\Sigma_{yy}^F = 4\sigma_x^2(1 + 0.5v) = 1.38\text{ m}^2$), antecipando o espaço de caminhada;
  - A zona íntima ($R \le 0.45\text{ m}$, círculo laranja tracejado) impõe piso de custo máximo não-letal ($252$ no Nav2);
  - O deslocamento lateral do centro para a esquerda do pedestre ($x_0 = -0.08\text{ m}$) torna o custo ligeiramente menor à sua direita, induzindo culturalmente a **ultrapassagem pelo lado dominante direito** (*Preferred right pass*).
- **Painel (b) — Perfis 1D Longitudinais e Lateral**:
  Compara exatamente os três cortes do campo normalizado $\Phi_i(q) \in [0, 1]$:
  - **Azul contínua**: perfil longitudinal caminhando ($v = 1.0\text{ m/s}$), alongado para a frente ($y_q > 0$);
  - **Laranja tracejada**: perfil longitudinal parado (`invert_when_stationary = true`), onde $\delta(y_q)$ é invertido para alongar a zona traseira ($y_q < 0$), evitando que o robô surpreenda um pedestre parado pelas costas;
  - **Verde traço-ponto**: perfil lateral $\Phi(x_q, 0)$ evidenciando o deslocamento assimétrico $x_0 = -0.08\text{ m}$.

### Glossário de Símbolos da Figura 9
| Símbolo | Significado |
| :--- | :--- |
| $q = (x_q, y_q)^T$ | Ponto avaliado no referencial local do pedestre ($x_q$: lateral para a direita; $y_q$: longitudinal para a frente). |
| $\Phi_i(q)$ | Valor normalizado $[0, 1]$ do campo proxêmico da pessoa $i$ no ponto $q$. |
| $\Phi_i^F(q), \Phi_i^R(q)$ | Componentes Gaussianas frontal (*Front*) e traseira (*Rear*). |
| $\delta(y_q)$ | Função indicadora: $1$ se $y_q \ge 0$ (frente) e $0$ caso contrário (invertida quando o pedestre está parado). |
| $\sigma_x^2$ | Variância lateral da zona pessoal ($\sigma_x^2 = 0.46 / 2 = 0.23\text{ m}^2$). |
| $\Sigma_i^F, \Sigma_i^R$ | Matrizes de covariância $2\times 2$ frontal ($\mathrm{diag}(\sigma_x^2, 4\sigma_x^2(1+0.5v))$) e traseira ($\mathrm{diag}(\sigma_x^2, \sigma_x^2)$). |
| $\mathbf{v}, v$ | Vetor velocidade do pedestre e sua norma escalar ($\text{m/s}$). |
| $x_0$ | Deslocamento lateral do centro da Gaussiana ($-0.08\text{ m}$) para induzir ultrapassagem pelo lado dominante direito. |
