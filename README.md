# Agentic AI untuk Pendukung Keputusan Editorial JIP

Proyek skripsi sistem pendukung keputusan editorial Jurnal Informatika Polinema.
Tiga modul dirancang independen dengan bukti yang dapat diperiksa dan keputusan
akhir pada editor (HITL). Rekomendasi tidak menjalankan accept/reject, undangan
atau assignment OJS otomatis.

## Status ringkas

| Bagian | Status |
|---|---|
| Desk Check | Aturan deterministik, pedoman lokal, scope LLM metadata dan HITL tersedia |
| Reviewer Matching | Baseline TF-IDF/cosine, data publikasi dan HITL tersedia; agen bukti opt-in |
| Model agen nyata | Ditunda; export Studio reviewer masih baseline |
| COI | Belum dibuat; runtime `not_checked` |
| Revision Compliance | Belum dibuat; memerlukan paket data revisi |
| Ekstraksi DOCX/PDF dan konektor OJS | Belum dibuat |

Audit offline tercatat 19 Oktober: **418 passed, 4 skipped, 1 warning**.
Ini hasil mekanisme/simulasi, bukan evaluasi kualitas model nyata atau manfaat
ilmiah. Konsolidasi dokumentasi 20 Oktober tidak menjalankan tes atau server.

## Dokumentasi — satu fungsi per dokumen

| Dokumen | Fungsi |
|---|---|
| [AGENTS.md](AGENTS.md) | Aturan agent, status dan ringkasan bukti verifikasi |
| [PLAN.md](PLAN.md) | Roadmap, acceptance dan pertanyaan/riset yang belum selesai |
| [Acuan metode](document/ACUAN-METODE-MODUL.md) | Penelitian/produk acuan, metode per modul, adaptasi JIP dan batas klaim |
| [Arsitektur dan peta kode](document/arsitektur/README.md) | Workflow, source map dan kontrak teknis |
| [Pengujian](TESTING-REVIEWER.md) | Seluruh command, bootstrap offline, wheel, Studio dan resume |
| [README reviewer](src/agent/reviewer_matching/README.md) | Kontrak data, CLI ingest/report/adjudikasi/ranking dan pengaman |
| [Instrumen evaluasi reviewer](document/reviewer-matching/RENCANA-EVALUASI.md) | Manifest, label, rubrik dan protokol penilaian; bukan hasil penelitian |
| [Diagram](document/arsitektur/diagrams.md) | Preview dan sumber diagram snapshot |
| [Laporan awal paket A](document/arsitektur/STATUS-PAKET-A-20261019.md) | Bukti historis, bukan status aktif seluruh proyek |

Dokumentasi internal (`AGENTS.md`, `PLAN.md`, `document/`, panduan tes) tetap
lokal/ignored sesuai kebijakan Git yang ada. Tidak semua tautan dokumentasi
internal tersedia dari checkout publik. README modul, pedoman runtime dan
provenance tetap mempunyai fungsi terpisah dan tidak digabung.

## Penggunaan dan kerahasiaan

Gunakan environment `uv` terkunci dari root proyek; baca panduan pengujian
sebelum menjalankan command. Pengguna menjalankan tes/server baru kecuali memberi
izin khusus. Pengambilan OpenAlex dan adjudikasi terpisah dari ranking read-only.

Pemrosesan isi naskah ditargetkan lokal; kesiapan model belum diverifikasi.
Desk Check masih bisa memakai provider remote: tracing off tidak mematikan
panggilan model. Gunakan contoh sintetis sampai izin dan batas pemrosesan jelas.
Jangan membaca/mengubah `.env` sebagai bagian konsolidasi atau setup dokumentasi.
