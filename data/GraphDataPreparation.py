# ## without Edges
# import sys 
# sys.path.append("../../utilities")
# import utilities as u
# import torch
# from torch_geometric.data import Data
# # from torch_geometric.utils import train_test_split_edges
# from torch_geometric.transforms import RandomLinkSplit
# import networkx as nx
# import torch
# from torch_geometric.data import Data
# from torch_geometric.utils import to_undirected


# class GraphDataPreparation:
#     def __init__(self, entities_embd_path, kg_path, is_directed=True):
#         self.entities_embd_path = entities_embd_path
#         self.kg_path = kg_path
#         self.built_graph = None
#         self.nxGraph = None
#         self.nodes_index = None
#         self.is_directed = is_directed

#     def decode_indexes(self):
#         inverted_dict = {value: key for key, value in self.nodes_index.items()}
#         return inverted_dict

#     def build_networkx_graph(self):
#         print("Building NetworkX graph")
#         graph_data = u.read_json_file(self.kg_path)
#         embeddings = u.read_pickle_file(self.entities_embd_path)

#         # Create a NetworkX graph
#         if self.is_directed:
#             self.nxGraph = nx.DiGraph()
#         else:
#             self.nxGraph = nx.Graph()

#         # Add nodes with their embeddings
#         for node, emb in embeddings.items():
#             self.nxGraph.add_node(node, emb=emb.clone().detach())

#         # Add edges
#         for i in range(len(graph_data)):
#             self.nxGraph.add_edge(graph_data[i]['subject'], graph_data[i]['object'])

#         # Create node to index mapping
#         self.nodes_index = {node: i for i, node in enumerate(self.nxGraph.nodes())}

#     def build_torch_geometric_data(self):
#         print("Building PyTorch Geometric Data object")
        
#         # Extract node features and edge index
#         node_features = [self.nxGraph.nodes[node]['emb'] for node in self.nxGraph.nodes()]
#         edge_index = [(self.nodes_index[u], self.nodes_index[v]) for u, v in self.nxGraph.edges()]

#         # Convert to PyTorch tensors
#         x = torch.stack(node_features).squeeze(1)
#         edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
#         if not self.is_directed:
#             edge_index = to_undirected(edge_index)
#         self.built_graph = Data(x=x, edge_index= edge_index)
#         return self.built_graph
        
#     def prepare_graph(self):
#         self.build_networkx_graph()
#         return self.build_torch_geometric_data()
        
#     def split_data(self):
#         transform = RandomLinkSplit(is_undirected= self.is_directed, add_negative_train_samples = False)
#         return transform(self.built_graph)

#     def get_connceted_components(self):
#         connected_components = list(nx.connected_components(self.nxGraph.to_undirected()))
#         return connected_components


#     def get_subgraph_for_component(self, component):
#             subgraph_nodes = list(component)
#             subgraph = self.nxGraph.subgraph(subgraph_nodes)
            
#             # Create node to index mapping for the subgraph
#             subgraph_index = {node: i for i, node in enumerate(subgraph.nodes())}
            
#             # Extract node features and edge index
#             node_features = [subgraph.nodes[node]['emb'] for node in subgraph.nodes()]
#             edge_index = [(subgraph_index[u], subgraph_index[v]) for u, v in subgraph.edges()]
            
#             # Convert to PyTorch tensors
#             x = torch.stack(node_features).squeeze(1)
#             edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
#             if not self.is_directed:
#                 edge_index = to_undirected(edge_index)
            
#             subgraph_data = Data(x=x, edge_index=edge_index)
#             return subgraph_data
#############################################################################################
## with Edges

## with edges
import os
import re
import sys

import pandas as pd
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm

sys.path.append("../../utilities")
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src', 'bert_embedding')))
# import utilities as u
import utilities.utilities as u
import torch
from torch_geometric.data import Data
# from torch_geometric.utils import train_test_split_edges
from torch_geometric.transforms import RandomLinkSplit
import networkx as nx
import torch
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected

class GraphDataPreparation:
    def __init__(self, entities_embd_path, kg_path, edges_embd_path=None, is_directed=True, with_self_loop= False,
                 model_name_init="sentence-transformers/all-MiniLM-L6-v2", emb_dim=256):
        self.entities_embd_path = entities_embd_path
        self.edges_embd_path = edges_embd_path
        self.kg_path = kg_path
        self.embedding_cache_name = str(model_name_init or "random")
        self.model_name_init = model_name_init
        self.emb_dim = emb_dim
        self.random_embd_seed = 42
        if isinstance(model_name_init, str) and model_name_init.startswith("random_"):
            random_parts = model_name_init.split("_")
            self.model_name_init = "random"
            self.random_embd_seed = int(random_parts[1])
            if len(random_parts) >= 3:
                self.emb_dim = int(random_parts[2])
        self.built_graph = None
        self.nxGraph = None
        self.nodes_index = None
        self.is_directed = is_directed
        self.predicate_to_id = {}  # Dictionary to store predicate type mappings
        self.with_self_loop = with_self_loop
    def decode_indexes(self):
        inverted_dict = {value: key for key, value in self.nodes_index.items()}
        return inverted_dict

    def _as_bool(self, value):
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return value != 0
        if isinstance(value, str):
            return value.strip().lower() in {"true", "1", "yes", "y"}
        return False

    def _path_exists(self, path):
        return bool(path) and os.path.exists(path)

    def _ensure_parent_dir(self, path):
        parent_dir = os.path.dirname(path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)

    def _default_embedding_paths(self):
        kg_name = os.path.splitext(os.path.basename(self.kg_path))[0]
        model_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", self.embedding_cache_name).strip("_")
        output_dir = os.path.join("outputs", kg_name)
        return (
            os.path.join(output_dir, f"{model_name}_entities.pickle"),
            os.path.join(output_dir, f"{model_name}_predicates.pickle"),
        )

    def _generate_random_embeddings(self, graph_data):
        print(f"[INFO] Generating random embeddings (seed={self.random_embd_seed})")
        nodes = sorted({entry["subject"] for entry in graph_data} | {entry["object"] for entry in graph_data})
        predicates = sorted({entry["predicate"] for entry in graph_data})
        generator = torch.Generator().manual_seed(self.random_embd_seed)
        return (
            {node: torch.rand(1, self.emb_dim, generator=generator) for node in nodes},
            {predicate: torch.rand(1, self.emb_dim, generator=generator) for predicate in predicates},
        )

    def _generate_plm_embeddings(self, graph_data):
        from BertEmbedder import BertEmbedder

        print(f"[INFO] Generating embeddings with PLM: {self.model_name_init}")
        embedder = BertEmbedder(self.model_name_init)
        entities_embeddings = {}
        edge_embeddings = {}

        for entry in tqdm(graph_data, desc="Initial PLM embeddings", unit="triple"):
            subject = entry["subject"]
            obj = entry["object"]
            predicate = entry["predicate"]

            if subject not in entities_embeddings:
                entities_embeddings[subject] = embedder.embed_entity(subject)
            if obj not in entities_embeddings:
                entities_embeddings[obj] = embedder.embed_entity(obj)
            if predicate not in edge_embeddings:
                edge_embeddings[predicate] = embedder.embed_entity(predicate)

        return entities_embeddings, edge_embeddings

    def _resolve_embeddings(self, graph_data):
        entities_path = self.entities_embd_path
        edges_path = self.edges_embd_path
        explicit_entities_exist = self._path_exists(entities_path)
        explicit_edges_exist = self._path_exists(edges_path) if edges_path else True

        if explicit_entities_exist and explicit_edges_exist:
            print(f"[INFO] Loading entity embeddings from {entities_path}")
            entities_embeddings = u.read_pickle_file(entities_path)
            edge_embeddings = u.read_pickle_file(edges_path) if edges_path else None
            return entities_embeddings, edge_embeddings

        # Runners pass absolute cache paths to isolate embeddings per graph.
        # Keep those paths when the files do not exist yet so a similarly
        # named legacy KG cannot silently supply stale embeddings.
        if not (entities_path and os.path.isabs(entities_path)):
            entities_path, edges_path = self._default_embedding_paths()
            self.entities_embd_path = entities_path
            self.edges_embd_path = edges_path

        entities_exist = self._path_exists(entities_path)
        edges_exist = self._path_exists(edges_path)

        if entities_exist and edges_exist:
            print(f"[INFO] Loading auto-generated embeddings from {os.path.dirname(entities_path)}")
            return u.read_pickle_file(entities_path), u.read_pickle_file(edges_path)

        if self.model_name_init == "random" or not self.model_name_init:
            generated_entities, generated_edges = self._generate_random_embeddings(graph_data)
        else:
            generated_entities, generated_edges = self._generate_plm_embeddings(graph_data)

        if entities_exist:
            entities_embeddings = u.read_pickle_file(entities_path)
        else:
            entities_embeddings = generated_entities
            self._ensure_parent_dir(entities_path)
            u.save_to_pickle(entities_path, entities_embeddings)

        if not edges_path:
            edge_embeddings = None
        elif edges_exist:
            edge_embeddings = u.read_pickle_file(edges_path)
        else:
            edge_embeddings = generated_edges
            self._ensure_parent_dir(edges_path)
            u.save_to_pickle(edges_path, edge_embeddings)

        return entities_embeddings, edge_embeddings

    def build_networkx_graph(self):
        print("Building NetworkX graph")
        graph_data = u.read_json_file(self.kg_path)
        embeddings, edge_embeddings = self._resolve_embeddings(graph_data)

        # Create a NetworkX graph
        if self.is_directed:
            self.nxGraph = nx.DiGraph()
        else:
            self.nxGraph = nx.Graph()

        # Add nodes with their embeddings
        for node, emb in embeddings.items():
            self.nxGraph.add_node(node, emb=emb.clone().detach())

        # Add edges with or without embeddings
        for i in range(len(graph_data)):
            subject = graph_data[i]['subject']
            obj = graph_data[i]['object']
            pred = graph_data[i]['predicate']
            edge_data = edge_embeddings[pred] if edge_embeddings is not None else None
            self.nxGraph.add_edge(subject, obj, emb=edge_data)

        # Create node to index mapping
        self.nodes_index = {node: i for i, node in enumerate(self.nxGraph.nodes())}

    def build_torch_geometric_data(self):
        print("Building PyTorch Geometric Data object")
        
        # Extract node features
        node_features = [self.nxGraph.nodes[node]['emb'] for node in self.nxGraph.nodes()]
        
        # Extract edge index and edge attributes (if available)
        edge_index = [(self.nodes_index[u], self.nodes_index[v]) for u, v in self.nxGraph.edges()]
        edge_attr = [self.nxGraph.edges[u, v]['emb'] for u, v in self.nxGraph.edges()] if self.edges_embd_path else None

        # Convert to PyTorch tensors
        x = torch.stack(node_features).squeeze(1)
        edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
        
        # Handle edge attributes if they exist
        edge_attr_tensor = torch.stack(edge_attr).squeeze(1) if edge_attr is not None else None
        
        if not self.is_directed:
            edge_index = to_undirected(edge_index)

        # Include edge attributes in the Data object if they exist
        self.built_graph = Data(x=x, edge_index=edge_index, edge_attr=edge_attr_tensor)
        return self.built_graph
        
    def prepare_graph(self):
        self.build_networkx_graph()
        return self.build_torch_geometric_data()
        
    def split_data(self):
        transform = RandomLinkSplit(is_undirected=not self.is_directed, add_negative_train_samples=False)
        return transform(self.built_graph)

    def get_connected_components(self):
        connected_components = list(nx.connected_components(self.nxGraph.to_undirected()))
        return connected_components

    def get_subgraph_for_component(self, component):
        subgraph_nodes = list(component)
        subgraph = self.nxGraph.subgraph(subgraph_nodes)
        
        # Create node to index mapping for the subgraph
        subgraph_index = {node: i for i, node in enumerate(subgraph.nodes())}
        
        # Extract node features and edge index
        node_features = [subgraph.nodes[node]['emb'] for node in subgraph.nodes()]
        edge_index = [(subgraph_index[u], subgraph_index[v]) for u, v in subgraph.edges()]
        edge_attr = [subgraph.edges[u, v]['emb'] for u, v in subgraph.edges()] if self.edges_embd_path else None

        # Convert to PyTorch tensors
        x = torch.stack(node_features).squeeze(1)
        edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
        
        edge_attr_tensor = torch.stack(edge_attr).squeeze(1) if edge_attr is not None else None
        
        if not self.is_directed:
            edge_index = to_undirected(edge_index)
        
        # Include edge attributes in the Data object if they exist
        subgraph_data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr_tensor)
        
        return subgraph_data

    #####with relation type #################################
    
    # def build_networkx_graph_type(self):
    #     print("Building NetworkX graph")
    #     graph_data = u.read_json_file(self.kg_path)
    #     embeddings = u.read_pickle_file(self.entities_embd_path)
    #     edge_embeddings = u.read_pickle_file(self.edges_embd_path) if self.edges_embd_path else None
    
    #     # Create a NetworkX graph
    #     if self.is_directed:
    #         self.nxGraph = nx.DiGraph()
    #     else:
    #         self.nxGraph = nx.Graph()
    
    #     # Add nodes with their embeddings
    #     for node, emb in embeddings.items():
    #         self.nxGraph.add_node(node, emb=emb.clone().detach())
    
    #     # Add edges with or without embeddings
    #     for i in range(len(graph_data)):
    #         subject = graph_data[i]['subject']
    #         obj = graph_data[i]['object']
    #         pred = graph_data[i]['predicate']
            
    #         # Determine the type based on the predicate
    #         edge_type = 1 if pred == "is" else 0
    #         # Add edge data
    #         edge_data = edge_embeddings[pred] if edge_embeddings is not None else None
    #         self.nxGraph.add_edge(subject, obj, emb=edge_data, type=edge_type)

    #     # Create node to index mapping
    #     self.nodes_index = {node: i for i, node in enumerate(self.nxGraph.nodes())}
    
    
    # def build_torch_geometric_data_with_types(self):
    #     print("Building PyTorch Geometric Data object with relation types")
        
    #     # Extract node features
    #     node_features = [self.nxGraph.nodes[node]['emb'] for node in self.nxGraph.nodes()]
        
    #     # Extract edge index, edge attributes (if available), and edge types
    #     edge_index = [(self.nodes_index[u], self.nodes_index[v]) for u, v in self.nxGraph.edges()]
    #     edge_attr = [self.nxGraph.edges[u, v]['emb'] for u, v in self.nxGraph.edges()] if self.edges_embd_path else None
    #     edge_type = [self.nxGraph.edges[u, v]['type'] for u, v in self.nxGraph.edges()]

    #     # Convert to PyTorch tensors
    #     x = torch.stack(node_features).squeeze(1)
    #     edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
        
    #     # Handle edge attributes if they exist
    #     edge_attr_tensor = torch.stack(edge_attr).squeeze(1) if edge_attr is not None else None
        
    #     # Convert edge types to a tensor
    #     edge_type_tensor = torch.tensor(edge_type, dtype=torch.long)
        
    #     if not self.is_directed:
    #         edge_index = to_undirected(edge_index)

    #     # Include edge attributes and types in the Data object
    #     self.built_graph = Data(x=x, edge_index=edge_index, edge_attr=edge_attr_tensor, edge_type=edge_type_tensor)
    #     return self.built_graph
    

    # def prepare_graph_with_type(self):
    #     self.build_networkx_graph_type()
    #     return self.build_torch_geometric_data_with_types()

    def remove_self_loops_from_json(self,graph_data):
        """
        Supprime les relations réflexives (self-loops) d'un graphe représenté en JSON.

        Args:
            graph_data (list[dict]): Liste de dictionnaires représentant les relations du graphe.

        Returns:
            list[dict]: Graphe nettoyé sans relations réflexives.
        """
        cleaned_graph = []

        for triplet in graph_data:
            # Vérifie si le sujet est différent de l'objet
            if triplet["subject"] != triplet["object"]:
                cleaned_graph.append(triplet)
        return cleaned_graph

    def build_networkx_graph_type(self):
        print("Building NetworkX graph with unique relation type IDs")
        graph_data = u.read_json_file(self.kg_path)
        if not self.with_self_loop:
            graph_data = self.remove_self_loops_from_json(graph_data)
        embeddings, edge_embeddings = self._resolve_embeddings(graph_data)

        # Initialize NetworkX graph based on directed flag
        #self.nxGraph = nx.DiGraph() if self.is_directed else nx.Graph()
        self.nxGraph = nx.MultiDiGraph() if self.is_directed else nx.MultiGraph()

        unique_subjects = set(s["subject"] for s in graph_data)
        unique_objects = set(s["object"] for s in graph_data)

        # Add nodes with embeddings
        for node, emb in embeddings.items():
            if (node in unique_subjects or node in unique_objects):
                self.nxGraph.add_node(node, emb=emb.clone().detach())

        # Generate a unique ID for each predicate

        unique_predicates = sorted({entry['predicate'] for entry in graph_data})  # Sorted for determinism
        self.predicate_to_id = {predicate: idx for idx, predicate in enumerate(unique_predicates)}
        unique_old_predicates = sorted({
            entry.get("old_predicate", entry["predicate"]) for entry in graph_data
        })
        self.old_predicate_to_id = {
            predicate: idx for idx, predicate in enumerate(unique_old_predicates)
        }



        # unique_predicates = {entry['predicate'] for entry in graph_data}
        # self.predicate_to_id = {predicate: idx for idx, predicate in enumerate(unique_predicates)}

        print("----------- Unique relation ------->",len(self.predicate_to_id.keys()))
        # Add edges with embeddings and relation type ID
        for entry in graph_data:
            subject = entry['subject']
            obj = entry['object']
            pred = entry['predicate']
            edge_type = self.predicate_to_id[pred]  # Get unique ID for this predicate
            old_pred = entry.get("old_predicate", pred)
            edge_old_type = self.old_predicate_to_id[old_pred]
            edge_data = edge_embeddings[pred] if edge_embeddings is not None else None
            is_mapped = self._as_bool(entry.get("is_mapped", False))
            self.nxGraph.add_edge(
                subject, obj, emb=edge_data, type=edge_type,
                old_type=edge_old_type, is_mapped=is_mapped
            )

        # Create node to index mapping
        self.nodes_index = {node: i for i, node in enumerate(self.nxGraph.nodes())}
########################### incorrecte version (s1,r1,o1) + (s1,r2,o1) force the first one !! ######################################################
    # def build_torch_geometric_data_with_types(self):
    #     print("Building PyTorch Geometric Data object with unique relation type IDs")
    #
    #     # Extract node features
    #     node_features = [self.nxGraph.nodes[node]['emb'] for node in self.nxGraph.nodes()]
    #
    #     # Extract edge index, edge attributes, and edge types
    #     edge_index = [(self.nodes_index[u], self.nodes_index[v]) for u, v in self.nxGraph.edges()]
    #     edge_attr = [self.nxGraph.edges[u, v]['emb'] for u, v in self.nxGraph.edges()] if self.edges_embd_path else None
    #     edge_type = [self.nxGraph.edges[u, v]['type'] for u, v in self.nxGraph.edges()]
    #
    #     # Convert to PyTorch tensors
    #     x = torch.stack(node_features).squeeze(1)
    #     edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
    #
    #     # Handle edge attributes if they exist
    #     edge_attr_tensor = torch.stack(edge_attr).squeeze(1) if edge_attr is not None else None
    #
    #     # Convert edge types to a tensor
    #     edge_type_tensor = torch.tensor(edge_type, dtype=torch.long)
    #
    #     if not self.is_directed:
    #         edge_index = to_undirected(edge_index)
    #
    #     # Include edge attributes and types in the Data object
    #     self.built_graph = Data(x=x, edge_index=edge_index, edge_attr=edge_attr_tensor, edge_type=edge_type_tensor)
    #     return self.built_graph

################################################################################################################################################

    def build_torch_geometric_data_with_types(self):
        print("Building PyTorch Geometric Data object with unique relation type IDs")

        # Récupérer les embeddings des nœuds
        node_features = [self.nxGraph.nodes[node]['emb'] for node in self.nxGraph.nodes()]

        edge_index = []
        edge_type = []
        edge_old_type = []
        edge_attr = []
        edge_is_mapped = []

        # Parcourir toutes les arêtes dans MultiDiGraph
        for u, v, key, data in self.nxGraph.edges(keys=True, data=True):
            edge_index.append((self.nodes_index[u], self.nodes_index[v]))
            edge_type.append(data["type"])  # ID unique pour chaque relation
            edge_old_type.append(data.get("old_type", data["type"]))
            edge_attr.append(data["emb"] if "emb" in data else None)
            edge_is_mapped.append(data.get("is_mapped", False))

        # Conversion en tenseurs PyTorch
        x = torch.stack(node_features).squeeze(1)
        edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
        edge_type = torch.tensor(edge_type, dtype=torch.long)
        edge_old_type = torch.tensor(edge_old_type, dtype=torch.long)
        edge_attr = torch.stack(edge_attr).squeeze(1) if edge_attr[0] is not None else None
        edge_is_mapped = torch.tensor(edge_is_mapped, dtype=torch.bool)

        # Convertir en graphe non dirigé si nécessaire
        if not self.is_directed:
            edge_index = to_undirected(edge_index)

        # Stocker le graphe sous PyTorch Geometric Data
        self.built_graph = Data(
            x=x,
            edge_index=edge_index,
            edge_type=edge_type,
            edge_old_type=edge_old_type,
            edge_attr=edge_attr,
            edge_is_mapped=edge_is_mapped,
            num_edge_types=len(getattr(self, "predicate_to_id", {})),
            num_old_edge_types=len(getattr(self, "old_predicate_to_id", {})),
        )
        return self.built_graph


    def prepare_graph_with_type(self):
        cache_path = self._graph_cache_path()
        if cache_path is not None and os.path.exists(cache_path):
            try:
                graph = self._load_graph_cache(cache_path)
                print(f"[GraphCache] loaded prepared graph from {cache_path}", flush=True)
                return graph
            except Exception as exc:  # corrupt/incompatible cache: rebuild it
                print(f"[GraphCache] ignoring unreadable cache {cache_path}: {exc!r}", flush=True)
        self.build_networkx_graph_type()
        graph = self.build_torch_geometric_data_with_types()
        if cache_path is not None:
            try:
                self._save_graph_cache(cache_path, graph)
                print(f"[GraphCache] saved prepared graph to {cache_path}", flush=True)
            except Exception as exc:
                print(f"[GraphCache] could not save cache {cache_path}: {exc!r}", flush=True)
        return graph

    # ------------------------------------------------------------------
    # Prepared-graph cache.
    #
    # Building the typed graph (JSON -> NetworkX -> PyG) is deterministic, so
    # its result is stored once per (KG file, embedding files, options, build
    # code) and reloaded by later runs.  Set MC2GAE_GRAPH_CACHE=0 to disable.
    # ------------------------------------------------------------------
    _GRAPH_CACHE_FORMAT = 1

    @staticmethod
    def _file_fingerprint(path):
        stat = os.stat(path)
        return [os.path.abspath(path), stat.st_size, stat.st_mtime_ns]

    def _effective_embedding_paths(self):
        """Embedding files ``_resolve_embeddings`` would load, or None if it
        would have to generate them (no cache in that case)."""
        edges_ok = self._path_exists(self.edges_embd_path) if self.edges_embd_path else True
        if self._path_exists(self.entities_embd_path) and edges_ok:
            return self.entities_embd_path, self.edges_embd_path
        entities_path = self.entities_embd_path
        edges_path = self.edges_embd_path
        if not (entities_path and os.path.isabs(entities_path)):
            entities_path, edges_path = self._default_embedding_paths()
        if self._path_exists(entities_path) and self._path_exists(edges_path):
            return entities_path, edges_path
        return None

    def _graph_cache_path(self):
        if os.environ.get("MC2GAE_GRAPH_CACHE", "1").strip().lower() in ("0", "false", "no", "off"):
            return None
        if not self._path_exists(self.kg_path):
            return None
        embedding_paths = self._effective_embedding_paths()
        if embedding_paths is None:
            return None
        import hashlib
        import inspect
        import json

        entities_path, edges_path = embedding_paths
        build_source = "".join(
            inspect.getsource(function)
            for function in (
                GraphDataPreparation.remove_self_loops_from_json,
                GraphDataPreparation._as_bool,
                GraphDataPreparation._resolve_embeddings,
                GraphDataPreparation.build_networkx_graph_type,
                GraphDataPreparation.build_torch_geometric_data_with_types,
            )
        )
        key = {
            "format": self._GRAPH_CACHE_FORMAT,
            "kg": self._file_fingerprint(self.kg_path),
            "entities": self._file_fingerprint(entities_path),
            "edges": self._file_fingerprint(edges_path) if edges_path else None,
            "is_directed": bool(self.is_directed),
            "with_self_loop": bool(self.with_self_loop),
            "build_code": hashlib.sha256(build_source.encode("utf-8")).hexdigest(),
            "torch": torch.__version__,
        }
        digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode("utf-8")).hexdigest()[:24]
        cache_dir = os.environ.get("MC2GAE_GRAPH_CACHE_DIR") or os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs", "graph_cache"
        )
        kg_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", os.path.splitext(os.path.basename(self.kg_path))[0])
        return os.path.join(cache_dir, f"{kg_name}__{digest}.pt")

    def _save_graph_cache(self, cache_path, graph):
        store = {key: value for key, value in graph.items()}
        edge_attr = store.get("edge_attr")
        relation_attr = None
        if edge_attr is not None and graph.edge_type.numel() > 0:
            # edge_attr[i] is the embedding of the predicate of edge i, so it can
            # be stored once per relation.  Only used if it reproduces the
            # original tensor exactly.
            edge_type = graph.edge_type.detach().cpu()
            num_types = int(edge_type.max()) + 1
            first_edge = torch.full((num_types,), -1, dtype=torch.long)
            positions = torch.arange(edge_type.numel(), dtype=torch.long)
            first_edge.scatter_reduce_(0, edge_type, positions, reduce="amin", include_self=False)
            if bool((first_edge >= 0).all()):
                table = edge_attr[first_edge.to(edge_attr.device)]
                if torch.equal(table[graph.edge_type.to(edge_attr.device)], edge_attr):
                    relation_attr = table
                    store["edge_attr"] = None
        payload = {
            "format": self._GRAPH_CACHE_FORMAT,
            "store": store,
            "relation_attr": relation_attr,
            "nodes_index": self.nodes_index,
            "predicate_to_id": self.predicate_to_id,
            "old_predicate_to_id": getattr(self, "old_predicate_to_id", {}),
            "entities_embd_path": self.entities_embd_path,
            "edges_embd_path": self.edges_embd_path,
        }
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        temporary = f"{cache_path}.{os.getpid()}.tmp"
        torch.save(payload, temporary)
        os.replace(temporary, cache_path)  # atomic: parallel workers never see a partial file

    def _load_graph_cache(self, cache_path):
        # Tensors come back on the device they were saved from (the embedding
        # pickles may hold CUDA tensors), exactly as a fresh build would give.
        payload = torch.load(cache_path, weights_only=False)
        if payload.get("format") != self._GRAPH_CACHE_FORMAT:
            raise ValueError("cache format mismatch")
        store = dict(payload["store"])
        relation_attr = payload["relation_attr"]
        if relation_attr is not None:
            store["edge_attr"] = relation_attr[store["edge_type"].to(relation_attr.device)]
        self.nodes_index = payload["nodes_index"]
        self.predicate_to_id = payload["predicate_to_id"]
        self.old_predicate_to_id = payload["old_predicate_to_id"]
        self.entities_embd_path = payload["entities_embd_path"]
        self.edges_embd_path = payload["edges_embd_path"]
        self.nxGraph = None  # not rebuilt: the training pipeline only uses the PyG graph
        self.built_graph = Data(**store)
        return self.built_graph

    def get_list_indexes(self, list):
        """
        gdp:
        CC_list:
        """
        indexes = [self.nodes_index[cc] for cc in list]
        return indexes

    ## !! Validation ----> next version
    def annotate_with_labels(self, data: Data, train_excel_path: str, test_excel_path: str) -> Data:
        train_df = pd.read_excel(train_excel_path)
        test_df = pd.read_excel(test_excel_path)

        # Encode labels
        all_labels = pd.concat([train_df['label'], test_df['label']])
        self.label_encoder = LabelEncoder()
        self.label_encoder.fit(all_labels)

        train_df['encoded_label'] = self.label_encoder.transform(train_df['label'])
        test_df['encoded_label'] = self.label_encoder.transform(test_df['label'])

        term_to_index = self.nodes_index
        num_nodes = data.num_nodes

        train_mask = torch.zeros(num_nodes, dtype=torch.bool)
        test_mask = torch.zeros(num_nodes, dtype=torch.bool)
        y = torch.full((num_nodes,), -1, dtype=torch.long)

        for _, row in train_df.iterrows():
            term, label = row['term'], row['encoded_label']
            if term in term_to_index:
                idx = term_to_index[term]
                train_mask[idx] = True
                y[idx] = label
            else:
                print(f"[WARN] Train term not found: {term}")

        for _, row in test_df.iterrows():
            term, label = row['term'], row['encoded_label']
            if term in term_to_index:
                idx = term_to_index[term]
                test_mask[idx] = True
                y[idx] = label
            else:
                print(f"[WARN] Test term not found: {term}")

        data.train_mask = train_mask
        data.test_mask = test_mask
        data.y = y
        data.label_encoder = self.label_encoder
        data.num_classes = len(self.label_encoder.classes_)

        return data

