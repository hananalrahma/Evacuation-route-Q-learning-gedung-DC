# Issues - `Program/SARSA/SARSA-Obstacle.py`

Daftar masalah yang ditemukan pada `Program/SARSA/SARSA-Obstacle.py` saat tombol **Start SARSA Training** diklik:

## 1. `find_shortest_path()` Terjebak Loop Panjang / Siklus dan Dipanggil Dua Kali
- **Lokasi:** `find_shortest_path()` (baris 70–92), `display_shortest_path_length()` (baris 94–98), dan `train_sarsa()` (baris 217–221).
- **Penyebab:**
  - `find_shortest_path()` memanggil `get_action(state)` (policy epsilon-greedy yang masih memiliki aksi acak `epsilon = 0.1`) alih-alih memilih aksi greedy terbaik dari `q_table`.
  - Tidak ada deteksi siklus (`visited`), sehingga saat Q-table menyisakan siklus antar-state atau aksi yang mengarah ke batas grid, loop `while state != goal_state` berjalan sangat lama (hingga puluhan ribu langkah) atau tak terbatas.
  - `display_shortest_path_length()` memanggil `find_shortest_path()` untuk kedua kalinya secara redundan.
- **Dampak:** Proses setelah training terasa macet/tidak merespons dan menghasilkan jalur yang berulang-ulang.

## 2. Pembaruan GUI Tkinter dan Plotting Matplotlib dari Background Thread (Tidak Thread-Safe)
- **Lokasi:** `draw_shortest_path()` (baris 226–237), blok `plt.figure()` / `plt.show()` (baris 247–261), dan `start_training()` (baris 263–266).
- **Penyebab:** `train_sarsa()` dijalankan di `threading.Thread`, namun langsung memanggil `canvas.delete`, `canvas.create_oval`, `root.update()`, serta `plt.figure()` dan `plt.show()` dari thread latar belakang.
- **Dampak:** Memicu `RuntimeError: main thread is not in main loop` atau membuat GUI Tkinter dan jendela grafik Matplotlib gagal tampil / hang.

## 3. Bias Tie-Breaking pada `get_action()`
- **Lokasi:** `get_action()` (baris 45–50).
- **Penyebab:** `q_table[state].index(max(q_table[state]))` selalu memilih indeks terkecil (`0` / Up) ketika beberapa aksi memiliki nilai Q maksimum yang sama (terutama saat inisialisasi `0`).
- **Dampak:** Agen cenderung terjebak mengulang aksi ke atas pada baris paling atas grid.

## 4. Tidak Ada Proteksi Klik Ganda, Reset `q_table`, Validasi Batas, dan Daemon Thread
- **Lokasi:** `set_obstacle()`, `set_start_position()`, `set_goal_position()` (baris 19–32), `train_sarsa()` (baris 163–206), `start_training()` (baris 263–266), dan inisialisasi obstacle (baris 323–326).
- **Penyebab:**
  - Tombol **Start SARSA Training** tidak dinonaktifkan selama training berjalan, sehingga klik berulang memicu beberapa thread memodifikasi `q_table` secara bersamaan.
  - `q_table` tidak di-reset di awal `train_sarsa()`.
  - Thread tidak diset `daemon=True`, tidak ada batas langkah pengaman per episode (`max_steps_per_episode`), dan validasi koordinat belum memeriksa batas bawah `>= 0`.
- **Dampak:** Race condition saat tombol diklik lebih dari sekali, hasil run berikutnya tercampur dengan Q-table lama, dan proses berisiko hang saat jendela ditutup atau goal tidak terjangkau.
