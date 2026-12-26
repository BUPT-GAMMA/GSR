"""Dual-track GEARS backbone used by the GSR graph-side and semantic-augmented paths."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch_geometric.nn import SGConv


class MLP(torch.nn.Module):
    def __init__(self, sizes, batch_norm: bool = True, last_layer_act: str = "linear"):
        super().__init__()
        layers = []
        for idx in range(len(sizes) - 1):
            layers.extend(
                [
                    torch.nn.Linear(sizes[idx], sizes[idx + 1]),
                    torch.nn.BatchNorm1d(sizes[idx + 1]) if batch_norm and idx < len(sizes) - 1 else None,
                    torch.nn.ReLU(),
                ]
            )
        self.network = torch.nn.Sequential(*[layer for layer in layers if layer is not None][:-1])
        self.activation = last_layer_act

    def forward(self, value):
        return self.network(value)


class GEARS_Model(torch.nn.Module):
    """Dual-track graph backbone with TopoPE on the gene track and a zero-initialized
    semantic translator injected exclusively into the perturbation track.
    """

    def __init__(self, args: dict):
        super().__init__()
        self.args = args
        self.num_genes = args["num_genes"]
        self.num_perts = args["num_perts"]
        hidden_size = args["hidden_size"]
        self.uncertainty = args["uncertainty"]
        self.num_layers = args["num_go_gnn_layers"]
        self.num_layers_gene_pos = args["num_gene_gnn_layers"]
        self.no_perturb = args["no_perturb"]
        self.use_topology = args.get("use_topology", True)

        # Core dual-track GEARS layers (initialized first so optional TopoPE /
        # GenePT modules preserve identical backbone initialization per seed)
        self.pert_w = nn.Linear(1, hidden_size)
        self.gene_emb = nn.Embedding(self.num_genes, hidden_size, max_norm=True)
        self.pert_emb = nn.Embedding(self.num_perts, hidden_size, max_norm=True)
        self.emb_trans = nn.ReLU()
        self.pert_base_trans = nn.ReLU()
        self.transform = nn.ReLU()
        self.emb_trans_v2 = MLP([hidden_size, hidden_size, hidden_size], last_layer_act="ReLU")
        self.pert_fuse = MLP([hidden_size, hidden_size, hidden_size], last_layer_act="ReLU")

        device = args["device"]
        self.register_buffer("G_coexpress", args["G_coexpress"].to(device))
        self.register_buffer("G_coexpress_weight", args["G_coexpress_weight"].to(device))
        self.register_buffer("G_sim", args["G_go"].to(device))
        self.register_buffer("G_sim_weight", args["G_go_weight"].to(device))

        self.emb_pos = nn.Embedding(self.num_genes, hidden_size, max_norm=True)
        self.layers_emb_pos = torch.nn.ModuleList(
            [SGConv(hidden_size, hidden_size, 1) for _ in range(self.num_layers_gene_pos)]
        )
        self.sim_layers = torch.nn.ModuleList(
            [SGConv(hidden_size, hidden_size, 1) for _ in range(self.num_layers)]
        )

        # Gene-specific + cross-gene decoder
        self.recovery_w = MLP([hidden_size, hidden_size * 2, hidden_size], last_layer_act="linear")
        self.indv_w1 = nn.Parameter(torch.rand(self.num_genes, hidden_size, 1))
        self.indv_b1 = nn.Parameter(torch.rand(self.num_genes, 1))
        self.act = nn.ReLU()
        nn.init.xavier_normal_(self.indv_w1)
        nn.init.xavier_normal_(self.indv_b1)
        self.cross_gene_state = MLP([self.num_genes, hidden_size, hidden_size])
        self.indv_w2 = nn.Parameter(torch.rand(1, self.num_genes, hidden_size + 1))
        self.indv_b2 = nn.Parameter(torch.rand(1, self.num_genes))
        nn.init.xavier_normal_(self.indv_w2)
        nn.init.xavier_normal_(self.indv_b2)
        self.bn_emb = nn.BatchNorm1d(hidden_size)
        self.bn_pert_base = nn.BatchNorm1d(hidden_size)
        self.bn_pert_base_trans = nn.BatchNorm1d(hidden_size)
        if self.uncertainty:
            self.uncertainty_w = MLP([hidden_size, hidden_size * 2, hidden_size, 1], last_layer_act="linear")

        # TopoPE projection (gene track)
        topo_pe = args.get("topo_pe")
        g_sim_rewired = args.get("G_sim_rewired")
        g_sim_rewired_weight = args.get("G_sim_rewired_weight")
        self.register_buffer("topo_pe", topo_pe.to(device) if topo_pe is not None else None)
        self.register_buffer("G_sim_rewired", g_sim_rewired.to(device) if g_sim_rewired is not None else None)
        self.register_buffer(
            "G_sim_rewired_weight",
            g_sim_rewired_weight.to(device) if g_sim_rewired_weight is not None else None,
        )
        self.topo_encoder = None
        self.topo_scale = None
        self._printed_topo_encoding = False
        if self.use_topology and self.topo_pe is not None:
            topo_dim = self.topo_pe.shape[1]
            self.topo_encoder = nn.Sequential(
                nn.Linear(topo_dim, hidden_size),
                nn.LayerNorm(hidden_size),
                nn.SiLU(),
                nn.Linear(hidden_size, hidden_size),
            )
            self.topo_scale = nn.Parameter(torch.tensor(float(args.get("topo_scale_init", 0.05))))

        # Frozen GenePT semantic prior + zero-initialized translator (perturbation track only)
        self.g2v_gene_static = None
        self.g2v_pert_static = None
        self.g2v_translator = None
        self.use_g2v_adapter = args.get("g2v_gene") is not None and args.get("g2v_pert") is not None
        if self.use_g2v_adapter:
            self.g2v_gene_static = nn.Embedding.from_pretrained(args["g2v_gene"], freeze=True)
            self.g2v_pert_static = nn.Embedding.from_pretrained(args["g2v_pert"], freeze=True)
            self.g2v_translator = nn.Sequential(
                nn.Linear(self.g2v_pert_static.embedding_dim, hidden_size),
                nn.LayerNorm(hidden_size),
                nn.ReLU(),
                nn.Linear(hidden_size, hidden_size),
            )
            nn.init.zeros_(self.g2v_translator[-1].weight)
            nn.init.zeros_(self.g2v_translator[-1].bias)

    def forward(self, data):
        x, pert_idx = data.x, data.pert_idx
        device = self.gene_emb.weight.device
        if self.no_perturb:
            return torch.stack(torch.split(torch.flatten(x.reshape(-1, 1)), self.num_genes))

        num_graphs = len(data.batch.unique())
        gene_index = torch.arange(self.num_genes, device=device).repeat(num_graphs)
        base_emb = self.emb_trans(self.bn_emb(self.gene_emb(gene_index)))

        # Upstream GEARS gene-position coexpression layer (snap-stanford/GEARS), followed by TopoPE injection
        pos_emb = self.emb_pos(torch.arange(self.num_genes, device=device).repeat(num_graphs))
        for idx, layer in enumerate(self.layers_emb_pos):
            pos_emb = layer(pos_emb, self.G_coexpress, self.G_coexpress_weight)
            if idx < len(self.layers_emb_pos) - 1:
                pos_emb = pos_emb.relu()
        base_emb = self.emb_trans_v2(base_emb + 0.2 * pos_emb)

        if self.topo_encoder is not None:
            topology = self.topo_encoder(self.topo_pe).repeat(num_graphs, 1)
            base_emb = base_emb + self.topo_scale * topology
            if not self._printed_topo_encoding:
                print("[GSR] Applied TopoPE to the gene-track representation.")
                self._printed_topo_encoding = True

        # Perturbation track: optional semantic correction -> multi-hop perturbation graph GNN
        pert_global_emb = self.pert_emb(torch.arange(self.num_perts, device=device))
        if self.g2v_translator is not None:
            pert_global_emb = pert_global_emb + self.g2v_translator(self.g2v_pert_static.weight)

        if self.use_topology and self.G_sim_rewired is not None:
            pert_graph = self.G_sim_rewired
            pert_graph_weight = self.G_sim_rewired_weight
        else:
            pert_graph = self.G_sim
            pert_graph_weight = self.G_sim_weight

        for idx, layer in enumerate(self.sim_layers):
            pert_global_emb = layer(pert_global_emb, pert_graph, pert_graph_weight)
            if idx < len(self.sim_layers) - 1:
                pert_global_emb = pert_global_emb.relu()

        # Permutation-invariant multi-gene composition (sum + MLP) fused into gene track
        pert_pairs = []
        for graph_index, perturbations in enumerate(pert_idx):
            for perturbation_index in perturbations:
                if perturbation_index != -1:
                    pert_pairs.append((graph_index, perturbation_index))

        base_emb = base_emb.reshape(num_graphs, self.num_genes, -1)
        if pert_pairs:
            pert_track: dict[int, torch.Tensor] = {}
            for graph_index, perturbation_index in pert_pairs:
                vec = pert_global_emb[perturbation_index]
                pert_track[graph_index] = pert_track[graph_index] + vec if graph_index in pert_track else vec
            vectors = list(pert_track.values())
            fused = self.pert_fuse(torch.stack(vectors if len(vectors) > 1 else vectors * 2))
            for idx, graph_index in enumerate(pert_track):
                base_emb[graph_index] = base_emb[graph_index] + fused[idx]

        # Decode condition-level expression delta + residual connection to control state x
        base_emb = self.bn_pert_base(base_emb.reshape(num_graphs * self.num_genes, -1))
        decoded = self.recovery_w(self.transform(base_emb)).reshape(num_graphs, self.num_genes, -1)
        decoded = torch.sum(decoded.unsqueeze(-1) * self.indv_w1, dim=2) + self.indv_b1
        cross_gene_embed = self.cross_gene_state(decoded.reshape(num_graphs, self.num_genes, -1).squeeze(2))
        cross_gene_embed = cross_gene_embed.repeat(1, self.num_genes).reshape(num_graphs, self.num_genes, -1)
        decoded = torch.sum(torch.cat([decoded, cross_gene_embed], dim=2) * self.indv_w2, dim=2) + self.indv_b2
        prediction = torch.stack(
            torch.split(torch.flatten(decoded.reshape(num_graphs * self.num_genes, -1) + x.reshape(-1, 1)), self.num_genes)
        )

        if self.uncertainty:
            log_variance = torch.stack(torch.split(torch.flatten(self.uncertainty_w(base_emb)), self.num_genes))
            return prediction, log_variance
        return prediction
