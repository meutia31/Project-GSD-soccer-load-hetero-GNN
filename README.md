# Project-GSD-soccer-load-hetero-GNN
### Prediksi Rasio Beban Metabolik Latihan ke Pertandingan (*Training to Match Ratio*) Atlet Sepak Bola Menggunakan *Heterogeneous Temporal Graph* dan *Relational Graph Attention Network* (R-GAT)

Repositori ini berisi rancangan metodologi, analisis eksplorasi data (*Exploratory Data Analysis*), konstruksi *Heterogeneous Temporal Graph*, serta *blueprint* arsitektur Graph Neural Network (GNN) untuk tahap **Proposal Proyek Mata Kuliah Graph Neural Networks**.

> **Status Proyek:** Tahap Proposal (*Graph Construction & Model Architecture Blueprint*)

---

## 1. Latar Belakang & Rumusan Masalah
Dalam pemantauan beban fisik eksternal (*external load*) sepak bola modern berbasis perangkat pelacak GPS, staf kepelatihan perlu menyeimbangkan intensitas latihan harian terhadap tuntutan pertandingan resmi melalui indikator rasio beban metabolik (**`RATIOHMLD`** / *Training to Match Ratio*). Ketidakseimbangan beban latihan berisiko memicu cedera otot akibat akumulasi kelelahan berlebih (*overtraining*) atau ketidaksiapan fisik saat pertandingan.

Penelitian ini memodelkan dinamika beban latihan ke dalam struktur **Heterogeneous Temporal Graph** untuk menyelesaikan tugas ***Node Regression*** pada simpul sesi latihan (`session`) dalam memprediksi nilai kontinu `RATIOHMLD`.

---

## 2. Sumber Dataset & Konstruksi Graf
* **Sumber Data:** Dataset sekunder publik pemantauan beban eksternal GPS atlet sepak bola dari repositori ilmiah **Zenodo** ([DOI: `10.5281/zenodo.18986229`](https://doi.org/10.5281/zenodo.18986229)).
* **Transformasi Graf (`HeteroData`):** Data tabular dikonversi menjadi graf pengetahuan heterogen yang terdiri atas **4 tipe simpul (*nodes*)** dan **7 tipe busur (*edge types*)**:

### Tipe Simpul (*Node Types*)
| Tipe Simpul | Peran dalam Graf | Representasi Fitur Awal |
| :--- | :--- | :--- |
| **`session`** *(Target)* | Sesi latihan harian / pertandingan | Matriks fitur numerik GPS ternormalisasi (`RobustScaler`) + kode status partisipasi |
| **`player`** | Identitas atlet sepak bola | *Learnable Entity Embedding* (32D) |
| **`position`** | Posisi bermain taktis atlet | *Learnable Entity Embedding* (32D) |
| **`micro_day`** | Hari relatif dalam mikrosiklus mingguan | *Learnable Entity Embedding* (32D) |

### Tipe Busur (*Edge Types* — 7 Relasi)
1. `('session', 'performed_by', 'player')` & `('player', 'rev_performed_by', 'session')` — Relasi struktural sesi dengan atlet.
2. `('player', 'plays_at', 'position')` & `('position', 'rev_plays_at', 'player')` — Relasi struktural atlet dengan posisi bermain.
3. `('session', 'occurs_on', 'micro_day')` & `('micro_day', 'rev_occurs_on', 'session')` — Relasi struktural sesi dengan hari mikrosiklus.
4. `('session', 'next_session', 'session')` — Relasi **temporal searah** ($t \rightarrow t+1$) antar-sesi berurutan pada pemain dan mikrosiklus yang sama untuk menangkap akumulasi beban tanpa *temporal data leakage*.

---

## 3. Arsitektur Model (`SportsLoadHGT`)
Rancangan model mengusulkan arsitektur *Heterogeneous Graph Transformer* (`HGTConv`) yang terbagi menjadi tiga tahap utama:
1. **Desain Pra-Proses (*Feature Alignment*):** Menyamakan dimensi seluruh tipe simpul ke ruang laten 64 dimensi menggunakan proyeksi `Linear`, `LayerNorm`, dan aktivasi `SiLU`.
2. **Message Passing & Lapisan GNN:** Menggunakan 2 lapis `HGTConv` (*4 attention heads*) di atas 7 tipe relasi dengan *Residual Skip Connection* ($h^{(l)} = \text{SiLU}(\text{HGTConv}(h^{(l-1)})) + h^{(l-1)}$).
3. **Desain Post-Proses (*Node Regression Head*):** Mengekstrak representasi akhir simpul target `session` (64D) dan meneruskannya ke MLP (`Linear(64→32) -> ReLU -> Dropout(0.2) -> Linear(32→1)`) dengan fungsi objektif `HuberLoss` untuk ketahanan terhadap *outlier* sesi pertandingan ekstrem.
