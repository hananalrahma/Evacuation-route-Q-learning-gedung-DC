# Evacuation-route-Q-learning-gedung-DC

**Publikasi Jurnal:** https://doi.org/10.21609/jiki.v17i2.1236

Program simulasi pencarian jalur evakuasi pada Gedung Digital Center UNNES lantai 1 menggunakan algoritma **Q-learning** dan **SARSA** berbasis grid berukuran `50x20`. Lingkungan dan rute hasil pelatihan divisualisasikan secara interaktif dengan **Tkinter**, sedangkan grafik reward dan jumlah langkah per episode ditampilkan menggunakan **Matplotlib**.

![Denah gedung DC lantai 1](Result/lantai_1_new.jpg)

## Environment Grid

Terdapat dua jenis environment yang dibuat berdasarkan denah di atas, yaitu environment tanpa obstacle tambahan dan environment dengan obstacle tambahan.

### 1. Environment Tanpa Obstacle Tambahan
![Environment tanpa obstacle tambahan](Result/env_50x20.png)

### 2. Environment Dengan Obstacle Tambahan
![Environment dengan obstacle tambahan](Result/env_with_additional_obstacle_50x20.png)

## Struktur Program

- [Program/Q-learning/Q-learning.py](Program/Q-learning/Q-learning.py) — Implementasi Q-learning tanpa obstacle tambahan (`3000` episode).
- [Program/Q-learning/Q-learning-Obstacle.py](Program/Q-learning/Q-learning-Obstacle.py) — Implementasi Q-learning dengan obstacle tambahan (`3000` episode).
- [Program/SARSA/SARSA-without obstacle.py](Program/SARSA/SARSA-without%20obstacle.py) — Implementasi SARSA tanpa obstacle tambahan (`5000` episode).
- [Program/SARSA/SARSA-Obstacle.py](Program/SARSA/SARSA-Obstacle.py) — Implementasi SARSA dengan obstacle tambahan (`3000` episode).
- [Program/koordinat_agent.txt](Program/koordinat_agent.txt) — Daftar koordinat posisi awal agent untuk masing-masing ruangan.

## Parameter Algoritma

Seluruh skrip menggunakan konfigurasi algoritma reinforcement learning berikut:
- Learning rate (`alpha`): `0.1`
- Discount factor (`gamma`): `0.9`
- Exploration rate (`epsilon`-greedy): `0.1`
- Skema reward: `-10` (menabrak obstacle), `+10` (mencapai tujuan/goal), `-1` (langkah normal)
- Aksi agent: 4 arah (`Up`, `Down`, `Left`, `Right`)
- Fitur antarmuka & stabilitas: indikator progres pelatihan langsung pada tombol start (`Training... (episode/total)`), deteksi siklus pada `find_shortest_path()` agar tidak terjebak loop tak terbatas, serta pembaruan canvas Tkinter dan grafik Matplotlib yang dijalankan pada main thread.

## Contoh Hasil Training

Hasil lengkap pengujian dapat dilihat pada folder `Result/Q-learning/` dan `Result/SARSA/`.

### 1. Q-learning Tanpa Obstacle Tambahan (Ruang 1A)
![Q-learning ruang 1A tanpa obstacle tambahan](Result/Q-learning/Without%20additional%20obstacle/1.%20Ruang%201A/1A.png)

### 2. Q-learning Dengan Obstacle Tambahan (Ruang 1A)
![Q-learning ruang 1A dengan obstacle tambahan](Result/Q-learning/Obstacle/1A/Screenshot_3.png)

### 3. SARSA Tanpa Obstacle Tambahan (Ruang 1A)
![SARSA ruang 1A tanpa obstacle tambahan](Result/SARSA/Without%20obstacle/1.%20Ruang%201A/Screenshot_10.png)

### 4. SARSA Dengan Obstacle Tambahan (Ruang Rapat 1)
![SARSA ruang rapat 1 dengan obstacle tambahan](Result/SARSA/Obstacle/Ruang%20rapat%201/Screenshot_10.png)

## Cara Instalasi & Menjalankan Program

### Prasyarat
- Python 3 (termasuk modul standar `tkinter`).

### Langkah Menjalankan (Windows PowerShell)
1. Buat virtual environment:
   ```powershell
   python -m venv .venv
   ```
2. Aktifkan virtual environment:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
3. Install dependensi yang dibutuhkan:
   ```powershell
   pip install -r requirements.txt
   ```
4. Jalankan salah satu skrip program:
   ```powershell
   python Program/Q-learning/Q-learning.py
   python Program/Q-learning/Q-learning-Obstacle.py
   python "Program/SARSA/SARSA-without obstacle.py"
   python Program/SARSA/SARSA-Obstacle.py
   ```

Agent pada kedua environment dapat dipindahkan ke posisi manapun dengan mengubah koordinat pada `set_start_position(row, col)` dan `set_goal_position(row, col)`. Daftar koordinat awal setiap ruangan tersedia pada [koordinat_agent.txt](Program/koordinat_agent.txt).

> **Catatan untuk `SARSA-Obstacle.py`:** Karena sifat *on-policy* SARSA dengan `gamma = 0.9` dan `epsilon = 0.1`, posisi awal yang harus melewati lorong sempit seperti `(1, 22)` membutuhkan waktu training lebih lama dibandingkan posisi seperti Ruang Rapat 1 `(19, 27)`.
