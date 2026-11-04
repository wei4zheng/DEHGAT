# Model specification

## Historical query graph

Each target transaction is scored against a graph that contains only earlier events. The current transaction and its proxy edges are added as a temporary query. Proxy statistics are updated only after the score is produced.

## Type-specific node encoding

For node type \(\phi(v)\), the input representation is

\[
h_v^{(0)} = \sigma\left(W_{\phi(v)}^{in}x_v + b_{\phi(v)}^{in}\right).
\]

Transaction, card, address, email, device, and product proxies have separate input projections.

## Relation, edge, and time attention

The attention score combines the source representation, target representation, edge attributes, and a learnable sinusoidal time encoding:

\[
e_{uv}^{r,k,l} = \operatorname{LeakyReLU}\left(a_{r}^{k,l\top}
[W_{\phi(u)}^{k,l}h_u^l \Vert W_{\phi(v)}^{k,l}h_v^l
\Vert P_r^{k,l}z_{uv} \Vert T^{k,l}\psi(\Delta t_{uv})]\right).
\]

Softmax is applied inside each relation-specific destination neighborhood. Relation messages are combined by semantic relation weights, followed by a residual connection and layer normalization.

## Semi-supervised objectives

The supervised term is a class-weighted binary cross-entropy loss. A teacher network produces high-confidence pseudo-labels on weak graph augmentations, and the student learns from strong augmentations. A local ego-subgraph objective keeps two historical neighborhood views of the same target close.

\[
\mathcal{L} = \mathcal{L}_{sup}
+ \lambda_{node}\mathcal{L}_{node}
+ \lambda_{sub}\mathcal{L}_{sub}.
\]

The teacher parameters follow an exponential moving average of the student parameters.

## Main configuration

| Setting | Value |
|---|---:|
| Hidden dimension | 128 |
| Attention layers | 2 |
| Attention heads | 4 |
| Time frequencies | 8 |
| Edge-attribute dimension | 4 |
| Dropout | 0.30 |
| Historical window | 2,592,000 seconds |
| Recent neighbors per proxy | 12 |
| Warm-up epochs | 10 |
| Pseudo-label threshold | 0.95 |
| Teacher momentum | 0.995 |
| Node loss weight | 0.50 |
| Subgraph loss weight | 0.20 |
| Learning rate | 0.001 |
| Batch size | 256 |

All searchable parameters are selected on the validation period. The test period is evaluated once after the threshold and model checkpoint are frozen.
