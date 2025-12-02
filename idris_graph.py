#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
idris_graph.py

Ramanujan–Idris–MSS Graph Construction & Idris Hash-256 (Experimental)
======================================================================

Bagian 1:  Konstruksi graf Ramanujan–Idris–MSS (RI–MSS)
  - Bangun graf bipartit d-regular (candidate MSS core).
  - Cek bound Ramanujan (improved, stable).
  - Bangun cocycle Idris (tanda ±1 di sisi).
  - Bangun adjacency bertanda A_c.
  - Switching A_idris = D A_c D dan verifikasi invariansi spektrum.

Bagian 2:  Idris Hash-256 (versi eksperimen)
  - Hash fungsi berbasis random walk di graf RI–MSS.
  - State 256-bit, update via rotasi + penjumlahan modul 2^256.
  - Cocycle sign ikut mempengaruhi state.

Catatan penting:
  - Implementasi ini bersifat *eksperimental* dan riset,
    belum diaudit untuk penggunaan produksi / standar kripto.
"""

import math
import random
from typing import Dict, Tuple, List

import numpy as np
import networkx as nx


# ============================================================
# 1. Utility: Bangun graf bipartit d-regular
# ============================================================

def random_bipartite_d_regular(n_left: int, n_right: int, d: int,
                               max_tries: int = 200) -> nx.Graph:
    """
    Mencoba membangun graf bipartit d-regular sederhana
    menggunakan configuration model + rejection.

    Parameters
    ----------
    n_left, n_right : int
        Jumlah simpul di sisi kiri / kanan.
    d : int
        Derajat reguler (harus <= min(n_left, n_right)).
    max_tries : int
        Batas percobaan.

    Returns
    -------
    G : nx.Graph
        Graf bipartit d-regular.

    Raises
    ------
    RuntimeError
        Jika gagal menemukan graf setelah max_tries percobaan.
    """
    if d > n_left or d > n_right:
        raise ValueError("Degree d too large for given partitions.")

    left = [f"L{i}" for i in range(n_left)]
    right = [f"R{i}" for i in range(n_right)]

    if n_left * d != n_right * d:
        raise ValueError("Require n_left * d == n_right * d for regular bipartite.")

    for attempt in range(1, max_tries + 1):
        # multi-graf via configuration model
        Gm = nx.bipartite.configuration_model(
            [d] * n_left,
            [d] * n_right,
            create_using=nx.MultiGraph()
        )

        # relabel node agar rapi
        mapping = {}
        for i in range(n_left):
            mapping[i] = left[i]
        for j in range(n_right):
            mapping[n_left + j] = right[j]
        Gm = nx.relabel_nodes(Gm, mapping)

        # konversi ke simple graph (hapus multi-edge)
        G = nx.Graph()
        for u, v in Gm.edges():
            if u == v:
                continue
            G.add_edge(u, v)

        # cek d-regular
        ok = True
        for u in left:
            if G.degree(u) != d:
                ok = False
                break
        for v in right:
            if G.degree(v) != d:
                ok = False
                break

        if ok:
            print(f"[INFO] d-regular bipartite graph found (attempt {attempt}).")
            return G

    raise RuntimeError("Failed to construct bipartite d-regular graph.")


# ============================================================
# 2. Matriks adjacency & eigenvalues
# ============================================================

def adjacency_matrix(G: nx.Graph) -> Tuple[np.ndarray, List[str], Dict[str, int]]:
    """Return adjacency matrix A, list simpul, dan mapping node -> index."""
    nodes = list(G.nodes())
    node_index = {v: i for i, v in enumerate(nodes)}
    n = len(nodes)
    A = np.zeros((n, n), dtype=float)
    for u, v in G.edges():
        i, j = node_index[u], node_index[v]
        A[i, j] = 1.0
        A[j, i] = 1.0
    return A, nodes, node_index


def eigenvalues_sorted(A: np.ndarray) -> np.ndarray:
    """Hitung eigenvalue matriks simetris A dan urutkan menurut |λ| menurun."""
    vals = np.linalg.eigvalsh(A)
    return np.array(sorted(vals, key=lambda x: abs(x), reverse=True))


# ============================================================
# 3. Cek Ramanujan (improved, stable)
# ============================================================

def is_ramanujan_improved(A: np.ndarray, d: int,
                          tol_trivial: float = 1e-6,
                          tol_bound: float = 1e-8):
    """
    Cek Ramanujan untuk graf d-regular bipartit:

      - Eigenvalue ±d dianggap trivial jika | |λ| − d | <= tol_trivial.
      - Semua eigenvalue non-trivial dicek terhadap bound 2 sqrt(d-1).

    Returns
    -------
    vals : np.ndarray
        Semua eigenvalue (urut by |λ|).
    bound : float
        Batas Ramanujan 2 sqrt(d-1).
    nontrivial : List[float]
        Daftar eigenvalue non-trivial.
    ok : bool
        True jika semua nontrivial memenuhi |λ| <= bound.
    """
    vals = eigenvalues_sorted(A)
    bound = 2 * math.sqrt(d - 1)
    nontrivial = []

    for lam in vals:
        if abs(abs(lam) - d) <= tol_trivial:
            # trivial ±d
            continue
        nontrivial.append(lam)

    ok = all(abs(lam) <= bound + tol_bound for lam in nontrivial)
    return vals, bound, nontrivial, ok


# ============================================================
# 4. Cocycle Idris & adjacency bertanda
# ============================================================

def sample_idris_cocycle(G: nx.Graph) -> Dict[Tuple[str, str], int]:
    """
    Sampel cocycle Idris: tanda ±1 untuk setiap sisi {u,v}.

    Returns
    -------
    cocycle : dict
        Mapping (u,v) -> ±1 dengan u < v (lexicographic).
    """
    cocycle: Dict[Tuple[str, str], int] = {}
    for u, v in G.edges():
        key = (u, v) if u < v else (v, u)
        cocycle[key] = random.choice([-1, +1])
    return cocycle


def signed_adjacency(G: nx.Graph,
                     cocycle: Dict[Tuple[str, str], int],
                     node_index: Dict[str, int]) -> np.ndarray:
    """
    Bangun adjacency bertanda A_c dari graf G dan cocycle Idris.
    """
    n = len(node_index)
    A_c = np.zeros((n, n), dtype=float)
    for u, v in G.edges():
        key = (u, v) if u < v else (v, u)
        s = cocycle[key]
        i, j = node_index[u], node_index[v]
        A_c[i, j] = s
        A_c[j, i] = s
    return A_c


# ============================================================
# 5. Switching: A = D A_c D
# ============================================================

def random_switching_matrix(nodes: List[str]) -> np.ndarray:
    """
    Sampel matriks switching diagonal D = diag(±1).
    """
    diag = [random.choice([-1, 1]) for _ in nodes]
    return np.diag(diag)


def apply_switching(A_c: np.ndarray, D: np.ndarray) -> np.ndarray:
    """
    Terapkan switching A = D A_c D.
    """
    return D @ A_c @ D


# ============================================================
# 6. Pipeline utama: konstruksi RI–MSS
# ============================================================

def construct_ri_mss(n: int = 12,
                     d: int = 3,
                     max_graph_tries: int = 200,
                     verbose: bool = True):
    """
    Konstruksi satu contoh graf Ramanujan–Idris–MSS secara komputasional.

    Langkah:
      1. Bangun graf bipartit d-regular.
      2. Cek numerik bound Ramanujan pakai is_ramanujan_improved.
      3. Bangun cocycle Idris dan adjacency bertanda A_c.
      4. Sampel switching D dan hitung A_idris = D A_c D.

    Returns
    -------
    result : dict
        Berisi graf, adjacency, cocycle, D, dll.
    """
    if n % 2 != 0:
        raise ValueError("n must be even for bipartite partition.")

    n_left = n // 2
    n_right = n // 2

    for attempt in range(1, max_graph_tries + 1):
        if verbose:
            print(f"\n[INFO] Attempt {attempt}: build bipartite d-regular...")
        G = random_bipartite_d_regular(n_left, n_right, d, max_tries=50)

        A0, nodes, node_index = adjacency_matrix(G)
        vals0, bound0, nontriv0, ok0 = is_ramanujan_improved(A0, d)

        if verbose:
            print("[INFO] Eigenvalues A0:", vals0)
            print("[INFO] Nontrivial eigenvalues:", nontriv0)
            print("[INFO] Ramanujan bound =", bound0)
            print("[INFO] Ramanujan?", ok0)

        if ok0:
            print("[SUCCESS] Found numerically Ramanujan core graph.")
            break
    else:
        raise RuntimeError("Failed to find numerically Ramanujan graph.")

    cocycle = sample_idris_cocycle(G)
    A_c = signed_adjacency(G, cocycle, node_index)
    vals_c = eigenvalues_sorted(A_c)

    if verbose:
        print("\n[INFO] Signed adjacency A_c eigenvalues:", vals_c)

    D = random_switching_matrix(nodes)
    A_idris = apply_switching(A_c, D)
    vals_id = eigenvalues_sorted(A_idris)

    if verbose:
        print("\n[INFO] Switched adjacency A_idris eigenvalues:", vals_id)
        print("[INFO] Spectral invariance A_c ?= A_idris:",
              np.allclose(vals_c, vals_id, atol=1e-10))

    return {
        "graph": G,
        "nodes": nodes,
        "node_index": node_index,
        "degree": d,
        "A0": A0,
        "A_c": A_c,
        "A_idris": A_idris,
        "cocycle": cocycle,
        "D": D,
        "eigs_A0": vals0,
        "eigs_A_c": vals_c,
        "eigs_A_idris": vals_id,
        "ramanujan_core_ok": ok0,
    }


# ============================================================
# 7. Idris Hash-256 (versi eksperimen di atas RI–MSS)
# ============================================================

def rotate_left(x: int, r: int, bits: int = 256) -> int:
    """
    Rotasi bit kiri untuk integer x (mod 2^bits).
    """
    r %= bits
    mask = (1 << bits) - 1
    return ((x << r) & mask) | (x >> (bits - r))


def idris_hash_256(message: bytes, ri_mss: dict, iv: int = 0) -> int:
    """
    Idris Hash-256 versi eksperimen di atas graf Ramanujan–Idris–MSS.

    Deskripsi singkat:
      - State hash: integer 256-bit.
      - State melompat di atas simpul-simpul graf RI–MSS via neighbors.
      - Untuk setiap kata 64-bit dalam blok 512-bit:
          * Hitung s_j = word mod d (degree).
          * Pilih neighbor ke-s_j dari simpul saat ini (Cayley-like step).
          * Ambil sign sisi dari cocycle.
          * Update state: rotasi + tambah mixing kecil berbasis indeks simpul,
            s_j, dan sign.

    Parameters
    ----------
    message : bytes
        Pesan input.
    ri_mss : dict
        Hasil dari construct_ri_mss(...).
    iv : int
        Initial value state (default 0).

    Returns
    -------
    h : int
        Nilai hash 256-bit sebagai integer.
    """
    G = ri_mss["graph"]
    nodes = ri_mss["nodes"]
    node_index = ri_mss["node_index"]
    cocycle = ri_mss["cocycle"]
    d = ri_mss["degree"]

    # state awal: node pertama + state 256 bit
    curr_node = nodes[0]
    state = iv & ((1 << 256) - 1)

    # padding ke kelipatan 512-bit (64 byte), gaya "zero padding"
    block_size = 64
    if len(message) % block_size != 0:
        pad_len = block_size - (len(message) % block_size)
        message = message + b"\x00" * pad_len

    for b_start in range(0, len(message), block_size):
        block = message[b_start:b_start + block_size]
        # 1 blok = 8 kata 64-bit
        for j in range(8):
            word = block[j * 8:(j + 1) * 8]
            s_j = int.from_bytes(word, "big") % d

            # langkah random walk di graf
            neighbors = sorted(G.neighbors(curr_node))
            if not neighbors:
                raise ValueError("Current node has no neighbors; graph not d-regular?")
            next_node = neighbors[s_j % len(neighbors)]

            # sign sisi dari cocycle
            key = (curr_node, next_node) if curr_node < next_node else (next_node, curr_node)
            edge_sign = cocycle.get(key, 1)

            # mixing kecil: index simpul + s_j + sign
            v_idx = node_index[next_node]
            mix = (v_idx & 0xFFFFFFFF) ^ (s_j & 0xFFFFFFFF)
            if edge_sign < 0:
                mix ^= 0xA5A5A5A5

            # update state 256-bit: rotasi + penjumlahan
            state = rotate_left(state, 13, 256)
            state = (state + mix) & ((1 << 256) - 1)

            curr_node = next_node

    return state


# ============================================================
# 8. Demo CLI sederhana
# ============================================================

if __name__ == "__main__":
    print("=== Ramanujan–Idris–MSS Construction + IdrisHash-256 Demo ===")
    ri = construct_ri_mss(n=12, d=3, verbose=True)

    msg = b"hello world"
    h = idris_hash_256(msg, ri)
    print("\n[DEMO] Message      :", msg)
    print("[DEMO] IdrisHash-256:", hex(h))
