import streamlit as st
import requests
import pandas as pd
import datetime
import hashlib
import html
import logging
import psycopg2
from psycopg2 import IntegrityError
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)

# set_page_config diletakkan paling awal, sebelum perintah Streamlit lainnya
st.set_page_config(page_title="Pencari Diskon Game", page_icon="🎮", layout="wide")

# ==========================================
# 0. KONFIGURASI
# ==========================================
KURS_RUPIAH = 18000

# Pemetaan kode toko CheapShark ke nama toko
STORE_MAPPING = {
    "1": "Steam", "2": "GamersGate", "3": "GreenManGaming", "7": "GOG",
    "11": "Humble Store", "25": "Epic Games", "30": "IndieGala"
}
STORE_NAME_TO_ID = {v: k for k, v in STORE_MAPPING.items()}

# Tambahkan User-Agent agar tidak diblokir oleh Cloudflare/CheapShark
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
}

# Nama menu
MENU_DISKON = "🎯 Semua Diskon Utama"
MENU_WISHLIST = "💖 Wishlist Saya"
MENU_SERUPA = "🤖 Cari Game Serupa"
MENU_AKUN = "👥 Akun User"

# Tampilan daftar game
KOLOM_GAME = [1, 3.5, 1.5, 2, 1.2, 1]
MAKS_REKOMENDASI = 20

# Pengaturan Lupa Password
DAFTAR_PERTANYAAN = [
    "Apa nama hewan peliharaan pertamamu?",
    "Di kota mana kamu dilahirkan?",
    "Apa nama sekolah dasarmu?",
    "Apa judul game pertama yang kamu mainkan?",
]
MAKS_PERCOBAAN = 5
MENIT_TERKUNCI = 15

# Nilai awal Session State untuk login, register, dan halaman admin
DEFAULT_SESSION = {
    "logged_in": False,
    "username": None,
    "auth_page": "login",
    "prefill_username": "",
    "pesan_auth": None,
    "role": None,
    "reset_username": None,
    "pesan_admin": None,
}
for key, value in DEFAULT_SESSION.items():
    if key not in st.session_state:
        st.session_state[key] = value

# Fungsi Enkripsi Password (SHA-256)
def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()

# Fungsi Bantuan untuk Membuat Koneksi ke PostgreSQL
def get_db_connection():
    try:
        # Pastikan Anda telah mengatur DB_URL di .streamlit/secrets.toml
        return psycopg2.connect(st.secrets["DB_URL"])
    except Exception:
        logger.exception("Terjadi kesalahan")
        st.error("⚠️ Koneksi ke database gagal. Silakan coba lagi.")
        return None

# Fungsi inisialisasi tabel Database (Users & User Wishlist)
def init_db():
    conn = get_db_connection()
    if conn is None:
        return False
    try:
        with conn.cursor() as c:
            # Tabel Pengguna
            c.execute('''
                CREATE TABLE IF NOT EXISTS users (
                    username VARCHAR(255) PRIMARY KEY,
                    password TEXT NOT NULL
                );
            ''')
            # Kolom tambahan (aman dijalankan pada tabel lama, data tidak hilang)
            c.execute('''
                ALTER TABLE users
                    ADD COLUMN IF NOT EXISTS role VARCHAR(20) NOT NULL DEFAULT 'user',
                    ADD COLUMN IF NOT EXISTS pertanyaan_keamanan TEXT,
                    ADD COLUMN IF NOT EXISTS jawaban_keamanan TEXT,
                    ADD COLUMN IF NOT EXISTS gagal_reset INTEGER NOT NULL DEFAULT 0,
                    ADD COLUMN IF NOT EXISTS terkunci_sampai TIMESTAMPTZ;
            ''')
            # Tabel Wishlist berbasis Username
            c.execute('''
                CREATE TABLE IF NOT EXISTS user_wishlist (
                    username VARCHAR(255),
                    game_id VARCHAR(100),
                    judul TEXT,
                    gambar TEXT,
                    PRIMARY KEY (username, game_id),
                    FOREIGN KEY (username) REFERENCES users(username) ON DELETE CASCADE
                );
            ''')
            conn.commit()
    except Exception:
        logger.exception("Terjadi kesalahan")
        conn.rollback()
        st.error("⚠️ Gagal membuat tabel di PostgreSQL. Silakan coba lagi.")
        return False
    finally:
        conn.close()
    return True

# Jalankan inisialisasi tabel sekali per sesi (bukan di setiap interaksi)
if not st.session_state.get("db_siap"):
    st.session_state["db_siap"] = init_db()

# ==========================================
# 1. FUNGSI CRUD DATABASE & OTENTIKASI
# ==========================================
def hash_jawaban(jawaban):
    # Jawaban tidak membedakan huruf besar/kecil
    return hash_password(jawaban.strip().lower())

def daftar_user(username, password, pertanyaan, jawaban):
    conn = get_db_connection()
    if conn is None:
        return False, "⚠️ Gagal terhubung ke database server."
    try:
        with conn.cursor() as c:
            # role tidak diisi di sini, otomatis 'user'
            c.execute(
                "INSERT INTO users (username, password, pertanyaan_keamanan, jawaban_keamanan) VALUES (%s, %s, %s, %s)",
                (username, hash_password(password), pertanyaan, hash_jawaban(jawaban))
            )
            conn.commit()
        return True, "✅ Registrasi berhasil! Silakan login."
    except IntegrityError:
        conn.rollback()
        return False, "⚠️ Username sudah digunakan. Silakan pilih username lain."
    except Exception:
        logger.exception("Terjadi kesalahan")
        conn.rollback()
        return False, "⚠️ Terjadi kesalahan sistem. Silakan coba lagi."
    finally:
        conn.close()

def cek_login(username, password):
    """Mengembalikan: 'berhasil', 'belum_terdaftar', 'password_salah', atau 'error'."""
    conn = get_db_connection()
    if conn is None:
        return "error"
    try:
        with conn.cursor() as c:
            c.execute("SELECT password FROM users WHERE username=%s", (username,))
            user = c.fetchone()
        if user is None:
            return "belum_terdaftar"
        if user[0] != hash_password(password):
            return "password_salah"
        return "berhasil"
    except Exception:
        logger.exception("Terjadi kesalahan")
        st.error("⚠️ Terjadi kesalahan sistem. Silakan coba lagi.")
        return "error"
    finally:
        conn.close()

def ambil_info_user(username):
    """Mengembalikan (role, pertanyaan_keamanan); None jika akun tidak ditemukan;
    False jika terjadi kesalahan database."""
    conn = get_db_connection()
    if conn is None:
        return False
    try:
        with conn.cursor() as c:
            c.execute("SELECT role, pertanyaan_keamanan FROM users WHERE username=%s", (username,))
            return c.fetchone()
    except Exception:
        logger.exception("Terjadi kesalahan")
        st.error("⚠️ Terjadi kesalahan sistem. Silakan coba lagi.")
        return False
    finally:
        conn.close()

def simpan_pertanyaan(username, pertanyaan, jawaban):
    conn = get_db_connection()
    if conn is None:
        return False
    try:
        with conn.cursor() as c:
            c.execute(
                "UPDATE users SET pertanyaan_keamanan=%s, jawaban_keamanan=%s WHERE username=%s",
                (pertanyaan, hash_jawaban(jawaban), username)
            )
            conn.commit()
        return True
    except Exception:
        logger.exception("Terjadi kesalahan")
        conn.rollback()
        st.error("⚠️ Gagal menyimpan pertanyaan keamanan. Silakan coba lagi.")
        return False
    finally:
        conn.close()

def reset_password(username, jawaban, password_baru):
    conn = get_db_connection()
    if conn is None:
        return False, "⚠️ Gagal terhubung ke database server."
    try:
        with conn.cursor() as c:
            c.execute(
                "SELECT jawaban_keamanan, gagal_reset, COALESCE(terkunci_sampai > NOW(), FALSE) "
                "FROM users WHERE username=%s FOR UPDATE",
                (username,)
            )
            data = c.fetchone()
            if data is None or data[0] is None:
                hasil = (False, "⚠️ Akun ini tidak bisa direset sendiri. Hubungi admin.")
            elif data[2]:
                hasil = (False, f"🔒 Terlalu banyak percobaan salah. Coba lagi dalam {MENIT_TERKUNCI} menit.")
            elif data[0] != hash_jawaban(jawaban):
                gagal = data[1] + 1
                if gagal >= MAKS_PERCOBAAN:
                    c.execute(
                        "UPDATE users SET gagal_reset=0, terkunci_sampai=NOW() + %s * INTERVAL '1 minute' WHERE username=%s",
                        (MENIT_TERKUNCI, username)
                    )
                    hasil = (False, f"🔒 Jawaban salah {MAKS_PERCOBAAN} kali. Reset dikunci {MENIT_TERKUNCI} menit.")
                else:
                    c.execute("UPDATE users SET gagal_reset=%s WHERE username=%s", (gagal, username))
                    hasil = (False, f"❌ Jawaban salah. Sisa percobaan: {MAKS_PERCOBAAN - gagal}.")
            else:
                c.execute(
                    "UPDATE users SET password=%s, gagal_reset=0, terkunci_sampai=NULL WHERE username=%s",
                    (hash_password(password_baru), username)
                )
                hasil = (True, "✅ Password berhasil diubah! Silakan login dengan password baru.")
            conn.commit()
        return hasil
    except Exception:
        logger.exception("Terjadi kesalahan")
        conn.rollback()
        return False, "⚠️ Terjadi kesalahan sistem. Silakan coba lagi."
    finally:
        conn.close()

def ambil_daftar_user():
    """Daftar akun ber-role 'user' untuk halaman admin (password tidak ikut diambil)."""
    conn = get_db_connection()
    if conn is None:
        return None
    try:
        with conn.cursor() as c:
            c.execute("""
                SELECT u.username,
                       u.role,
                       u.pertanyaan_keamanan IS NOT NULL,
                       COUNT(w.game_id)
                FROM users u
                LEFT JOIN user_wishlist w ON w.username = u.username
                WHERE u.role = 'user'
                GROUP BY u.username
                ORDER BY u.username
            """)
            rows = c.fetchall()
        return pd.DataFrame(rows, columns=["Username", "Role", "Pertanyaan Keamanan", "Jumlah Wishlist"])
    except Exception:
        logger.exception("Terjadi kesalahan")
        st.error("⚠️ Gagal mengambil daftar akun. Silakan coba lagi.")
        return None
    finally:
        conn.close()

def jadikan_admin(admin_username, target_username):
    """Menaikkan akun ber-role 'user' menjadi 'admin'. Hak admin dicek ulang langsung di database."""
    conn = get_db_connection()
    if conn is None:
        return False, "⚠️ Gagal terhubung ke database server."
    try:
        with conn.cursor() as c:
            c.execute(
                "UPDATE users SET role='admin' "
                "WHERE username=%s AND role='user' "
                "AND EXISTS (SELECT 1 FROM users WHERE username=%s AND role='admin')",
                (target_username, admin_username)
            )
            berhasil = c.rowcount == 1
            conn.commit()
        if berhasil:
            return True, f"✅ Akun '{target_username}' sekarang menjadi admin."
        return False, "⚠️ Gagal: akun tidak ditemukan, sudah admin, atau Anda bukan admin."
    except Exception:
        logger.exception("Terjadi kesalahan")
        conn.rollback()
        return False, "⚠️ Terjadi kesalahan sistem. Silakan coba lagi."
    finally:
        conn.close()

def hapus_akun_user(admin_username, target_username):
    """Menghapus akun ber-role 'user' beserta wishlist-nya. Hak admin dicek ulang di database."""
    conn = get_db_connection()
    if conn is None:
        return False, "⚠️ Gagal terhubung ke database server."
    syarat_admin = "EXISTS (SELECT 1 FROM users WHERE username=%s AND role='admin')"
    try:
        with conn.cursor() as c:
            c.execute(
                "DELETE FROM user_wishlist WHERE username IN "
                "(SELECT username FROM users WHERE username=%s AND role='user') AND " + syarat_admin,
                (target_username, admin_username)
            )
            c.execute(
                "DELETE FROM users WHERE username=%s AND role='user' AND " + syarat_admin,
                (target_username, admin_username)
            )
            berhasil = c.rowcount == 1
            if berhasil:
                conn.commit()
            else:
                conn.rollback()
        if berhasil:
            return True, f"🗑️ Akun '{target_username}' beserta wishlist-nya berhasil dihapus."
        return False, "⚠️ Gagal: akun tidak ditemukan, bukan akun user, atau Anda bukan admin."
    except Exception:
        logger.exception("Terjadi kesalahan")
        conn.rollback()
        return False, "⚠️ Terjadi kesalahan sistem. Silakan coba lagi."
    finally:
        conn.close()

def tambah_ke_wishlist(username, game_id, judul, gambar):
    conn = get_db_connection()
    if conn is None:
        return
    try:
        with conn.cursor() as c:
            c.execute(
                "INSERT INTO user_wishlist (username, game_id, judul, gambar) VALUES (%s, %s, %s, %s)",
                (username, str(game_id), judul, gambar)
            )
            conn.commit()
        st.toast(f"✅ '{judul}' berhasil disimpan ke Wishlist kamu!", icon="💾")
    except IntegrityError:
        conn.rollback()
        st.toast(f"⚠️ '{judul}' sudah ada di dalam Wishlist kamu!", icon="ℹ️")
    except Exception:
        logger.exception("Terjadi kesalahan")
        conn.rollback()
        st.error("Gagal menyimpan ke wishlist. Silakan coba lagi.")
    finally:
        conn.close()

def ambil_wishlist(username):
    """Mengembalikan DataFrame wishlist (kosong jika belum ada isi), atau None jika terjadi kesalahan."""
    conn = get_db_connection()
    if conn is None:
        return None
    try:
        with conn.cursor() as c:
            c.execute("SELECT game_id, judul, gambar FROM user_wishlist WHERE username=%s", (username,))
            rows = c.fetchall()
            if not rows:
                return pd.DataFrame()
            colnames = [desc[0] for desc in c.description]
            return pd.DataFrame(rows, columns=colnames)
    except Exception:
        logger.exception("Terjadi kesalahan")
        st.error("⚠️ Gagal memuat wishlist. Silakan coba lagi.")
        return None
    finally:
        conn.close()

def hapus_dari_wishlist(username, game_id):
    conn = get_db_connection()
    if conn is None:
        return
    try:
        with conn.cursor() as c:
            c.execute("DELETE FROM user_wishlist WHERE username=%s AND game_id=%s", (username, str(game_id)))
            conn.commit()
    except Exception:
        logger.exception("Terjadi kesalahan")
        conn.rollback()
        st.error("Gagal menghapus data. Silakan coba lagi.")
    finally:
        conn.close()

# ==========================================
# 2. TEMA & HALAMAN LOGIN / REGISTER
# ==========================================
st.markdown("""
    <style>
    .main { background-color: #121212; }
    h1, h2 { color: #00ffcc; font-family: 'Segoe UI', sans-serif; }
    h3, h4, h5 { color: #ffffff; }
    .stMetric { background-color: #1e1e1e; padding: 15px; border-radius: 8px; border-left: 4px solid #00ffcc; margin-bottom: 10px; }
    hr { border-color: #262730; }
    </style>
""", unsafe_allow_html=True)

def pindah_halaman_auth(halaman, username="", pesan=None):
    st.session_state["auth_page"] = halaman
    st.session_state["prefill_username"] = username
    st.session_state["pesan_auth"] = pesan
    st.session_state["reset_username"] = None
    st.rerun()

def tampilkan_pesan_auth():
    if st.session_state["pesan_auth"]:
        jenis, teks = st.session_state["pesan_auth"]
        if jenis == "success":
            st.success(teks)
        else:
            st.info(teks)
        st.session_state["pesan_auth"] = None

def halaman_login():
    st.subheader("🔑 Masuk ke Akun Kamu")
    tampilkan_pesan_auth()

    with st.form(key="form_login"):
        username = st.text_input("Username:", value=st.session_state["prefill_username"]).strip()
        password = st.text_input("Password:", type="password")
        submit = st.form_submit_button("Masuk 🚀", use_container_width=True)

    if submit:
        if not username or not password:
            st.warning("⚠️ Harap isi username dan password.")
        else:
            hasil = cek_login(username, password)
            if hasil == "berhasil":
                info = ambil_info_user(username)
                if not info:
                    st.stop()
                st.session_state["role"] = info[0]
                st.session_state["logged_in"] = True
                st.session_state["username"] = username
                st.session_state["prefill_username"] = ""
                st.rerun()
            elif hasil == "belum_terdaftar":
                # Akun tidak ada -> otomatis diarahkan ke form register
                pindah_halaman_auth(
                    "register", username,
                    ("info", f"Akun '{username}' belum terdaftar. Silakan daftar terlebih dahulu.")
                )
            elif hasil == "password_salah":
                st.error("❌ Password salah.")

    if st.button("❓ Lupa Password?", use_container_width=True):
        pindah_halaman_auth("lupa", username)

    st.caption("Belum punya akun?")
    if st.button("📝 Daftar Akun Baru", use_container_width=True):
        pindah_halaman_auth("register")

def halaman_register():
    st.subheader("📝 Buat Akun Baru")
    tampilkan_pesan_auth()

    with st.form(key="form_daftar"):
        username = st.text_input("Pilih Username:", value=st.session_state["prefill_username"]).strip()
        password = st.text_input("Pilih Password:", type="password")
        konfirmasi = st.text_input("Ulangi Password:", type="password")
        pertanyaan = st.selectbox("Pertanyaan Keamanan (untuk lupa password):", DAFTAR_PERTANYAAN)
        jawaban = st.text_input("Jawaban:").strip()
        submit = st.form_submit_button("Daftar Sekarang 📋", use_container_width=True)

    if submit:
        if not username or not password or not konfirmasi or not jawaban:
            st.warning("⚠️ Semua kolom wajib diisi.")
        elif len(username) < 3:
            st.warning("⚠️ Username minimal 3 karakter.")
        elif len(password) < 6:
            st.warning("⚠️ Password minimal 6 karakter.")
        elif password != konfirmasi:
            st.warning("⚠️ Konfirmasi password tidak cocok.")
        else:
            sukses, pesan = daftar_user(username, password, pertanyaan, jawaban)
            if sukses:
                pindah_halaman_auth("login", username, ("success", pesan))
            else:
                st.error(pesan)

    st.caption("Sudah punya akun?")
    if st.button("🔑 Kembali ke Login", use_container_width=True):
        pindah_halaman_auth("login")

def halaman_lupa_password():
    st.subheader("❓ Lupa Password")
    username = st.session_state["reset_username"]

    if username is None:
        # Langkah 1: cari akun
        with st.form(key="form_cari_akun"):
            cari = st.text_input("Username:", value=st.session_state["prefill_username"]).strip()
            submit = st.form_submit_button("Lanjut ➡️", use_container_width=True)
        if submit:
            info = ambil_info_user(cari) if cari else None
            if not cari:
                st.warning("⚠️ Harap isi username.")
            elif info is False:
                st.error("⚠️ Akun tidak dapat diperiksa saat ini. Coba lagi nanti.")
            elif info is None:
                st.error("❌ Username tidak ditemukan.")
            elif info[1] is None:
                st.info("Akun ini belum memiliki pertanyaan keamanan. Hubungi admin untuk reset password.")
            else:
                st.session_state["reset_username"] = cari
                st.rerun()
    else:
        # Langkah 2: jawab pertanyaan dan buat password baru
        info = ambil_info_user(username)
        if not info:
            pindah_halaman_auth("login")
        st.write(f"Akun: **{username}**")
        st.info(info[1])
        with st.form(key="form_reset"):
            jawaban = st.text_input("Jawaban:").strip()
            password_baru = st.text_input("Password Baru:", type="password")
            konfirmasi = st.text_input("Ulangi Password Baru:", type="password")
            submit = st.form_submit_button("Ubah Password 🔁", use_container_width=True)
        if submit:
            if not jawaban or not password_baru or not konfirmasi:
                st.warning("⚠️ Semua kolom wajib diisi.")
            elif len(password_baru) < 6:
                st.warning("⚠️ Password minimal 6 karakter.")
            elif password_baru != konfirmasi:
                st.warning("⚠️ Konfirmasi password tidak cocok.")
            else:
                sukses, pesan = reset_password(username, jawaban, password_baru)
                if sukses:
                    pindah_halaman_auth("login", username, ("success", pesan))
                else:
                    st.error(pesan)

    if st.button("🔑 Kembali ke Login", use_container_width=True):
        pindah_halaman_auth("login")

# GERBANG LOGIN: selama belum login, hanya form login/register/lupa password yang tampil
if not st.session_state["logged_in"]:
    _, kolom_tengah, _ = st.columns([1, 1.5, 1])
    with kolom_tengah:
        st.title("🎮 Pencari Diskon Game")
        if st.session_state["auth_page"] == "login":
            halaman_login()
        elif st.session_state["auth_page"] == "register":
            halaman_register()
        else:
            halaman_lupa_password()
    st.stop()

# ==========================================
# 3. FUNGSI AMBIL DATA DARI SERVER (API)
# ==========================================
@st.cache_data(ttl=300)
def _ambil_halaman_deals(store_id, title, page, page_size):
    params = {
        "sortBy": "Savings",
        "onSale": 1,
        "pageSize": page_size,
        "pageNumber": page,
    }
    if store_id:
        params["storeID"] = store_id
    if title:
        params["title"] = title
    r = requests.get(
        "https://www.cheapshark.com/api/1.0/deals",
        params=params, headers=HEADERS, timeout=15
    )
    r.raise_for_status()
    return r.json()


def fetch_deals(store_id=None, title=None, max_pages=3, page_size=60):
    """Mengambil daftar diskon per halaman. Halaman yang gagal diambil tidak disimpan di cache."""
    all_deals = []
    for page in range(max_pages):
        try:
            data = _ambil_halaman_deals(store_id, title, page, page_size)
        except Exception:
            break

        if not data:
            break
        all_deals.extend(data)
        if len(data) < page_size:
            break

    return list({d["dealID"]: d for d in all_deals}.values())


@st.cache_data(ttl=300)
def _ambil_harga_game(game_id):
    r = requests.get(
        "https://www.cheapshark.com/api/1.0/games",
        params={"id": game_id}, headers=HEADERS, timeout=15
    )
    r.raise_for_status()
    return r.json()


def fetch_game_prices(game_id):
    """Mengambil daftar harga satu game di berbagai toko (dipakai halaman Wishlist).
    Mengembalikan None jika gagal; kegagalan tidak disimpan di cache."""
    try:
        return _ambil_harga_game(game_id)
    except Exception:
        return None


def process_deals(raw_data):
    if not raw_data:
        return pd.DataFrame()

    processed_data = []
    waktu_sekarang = datetime.datetime.now()
    for item in raw_data:
        nama_toko = STORE_MAPPING.get(str(item['storeID']), f"Toko Lain ({item['storeID']})")
        link_toko = f"https://www.cheapshark.com/redirect?dealID={item['dealID']}"

        timestamp_diskon = int(item.get('lastChange', 0))
        waktu_mulai_diskon = datetime.datetime.fromtimestamp(timestamp_diskon)
        selisih_waktu = waktu_sekarang - waktu_mulai_diskon
        total_jam_aktif = selisih_waktu.total_seconds() / 3600

        if total_jam_aktif < 24:
            status_urgensi = "🔥 Baru (< 24 Jam)"
        elif total_jam_aktif < 72:
            status_urgensi = "⚡ Stabil (1-3 Hari)"
        else:
            status_urgensi = "⚠️ Lama (> 3 Hari)"

        harga_usd = float(item['salePrice'])

        processed_data.append({
            "Game_ID": item['gameID'],
            "Gambar": item['thumb'],
            "Judul Game": item['title'],
            "Toko": nama_toko,
            "Harga Diskon ($)": harga_usd,
            "Estimasi Rupiah (Rp)": harga_usd * KURS_RUPIAH,
            "Harga Normal": float(item['normalPrice']),
            "Hemat": f"{float(item['savings']):.0f}%",
            "Status Diskon": status_urgensi,
            "Link Toko": link_toko,
            "Fitur_Konten": f"{item['title']} {nama_toko}"
        })
    return pd.DataFrame(processed_data)


# ==========================================
# 4. TOMBOL MENU NAVIGASI (SIDEBAR)
# ==========================================
st.sidebar.title("🎮 Menu Aplikasi")

# Tampilan Profil Pengguna di Sidebar
info_akun = ambil_info_user(st.session_state["username"])
if info_akun:
    st.session_state["role"] = info_akun[0]
elif info_akun is None:
    for key, value in DEFAULT_SESSION.items():
        st.session_state[key] = value
    st.session_state["pesan_auth"] = ("info", "Akun Anda sudah tidak terdaftar. Silakan daftar kembali atau hubungi admin.")
    st.rerun()
is_admin = st.session_state["role"] == "admin"

label_akun = "Admin" if is_admin else "User"
st.sidebar.success(f"{label_akun} = **{st.session_state['username']}**")

# Untuk akun lama / akun admin buatan SQL yang belum punya pertanyaan keamanan
belum_diatur = bool(info_akun) and info_akun[1] is None
with st.sidebar.expander("Ganti Pertanyaan Keamanan", expanded=belum_diatur):
    if belum_diatur:
        st.warning("Atur sekarang agar bisa memakai fitur lupa password.")
    with st.form(key="form_pertanyaan", clear_on_submit=True):
        password_sekarang = st.text_input("Password saat ini:", type="password")
        pertanyaan_baru = st.selectbox("Pertanyaan:", DAFTAR_PERTANYAAN)
        jawaban_baru = st.text_input("Jawaban:").strip()
        simpan = st.form_submit_button("Simpan", use_container_width=True)
    if simpan:
        if not password_sekarang or not jawaban_baru:
            st.warning("⚠️ Semua kolom wajib diisi.")
        elif cek_login(st.session_state["username"], password_sekarang) != "berhasil":
            st.error("❌ Password salah.")
        elif simpan_pertanyaan(st.session_state["username"], pertanyaan_baru, jawaban_baru):
            st.success("✅ Pertanyaan keamanan disimpan.")

if st.sidebar.button("🚪 Logout", use_container_width=True):
    for key, value in DEFAULT_SESSION.items():
        st.session_state[key] = value
    st.rerun()

st.sidebar.markdown("---")

# Daftar menu berbeda sesuai role
if is_admin:
    daftar_menu = [MENU_AKUN]
else:
    daftar_menu = [MENU_DISKON, MENU_WISHLIST, MENU_SERUPA]

menu_pilihan = st.sidebar.radio("PILIH HALAMAN:", daftar_menu)

st.sidebar.markdown("---")
st.sidebar.caption("Data terintegrasi real-time & Database cloud PostgreSQL.")

def tampilkan_header_game():
    hdr_cols = st.columns(KOLOM_GAME)
    for kolom, judul in zip(hdr_cols, ["Tampilan", "Judul Game", "Toko", "Harga (Rupiah)", "Link Toko", "Simpan"]):
        with kolom:
            st.markdown(f"**{judul}**")
    st.markdown("<hr style='margin: 0 0 10px 0; border: 1px solid #00ffcc;'>", unsafe_allow_html=True)

def tampilkan_baris_game(row, i, awalan_key):
    row_cols = st.columns(KOLOM_GAME)

    with row_cols[0]:
        st.image(row["Gambar"], use_container_width=True)

    with row_cols[1]:
        st.markdown(f"**{row['Judul Game']}**")
        st.caption(f"{row['Status Diskon']}")

    with row_cols[2]:
        st.write(row["Toko"])

    with row_cols[3]:
        if row["Harga Diskon ($)"] == 0:
            st.markdown("<span style='color:#ff4b4b; font-weight:bold;'>GRATIS! 🎁</span>", unsafe_allow_html=True)
        else:
            st.markdown(f"~~Rp {int(row['Harga Normal'] * KURS_RUPIAH):,}~~")
            st.markdown(f"**Rp {int(row['Estimasi Rupiah (Rp)']):,}** <span style='color:#00ffcc; font-size:12px;'>({row['Hemat']})</span>", unsafe_allow_html=True)

    with row_cols[4]:
        st.link_button("🔗", row["Link Toko"], use_container_width=True, help="Buka halaman toko")

    with row_cols[5]:
        unik_key = f"{awalan_key}_{row['Game_ID']}_{row['Toko']}_{i}"
        if st.button("➕", key=unik_key, use_container_width=True, help="Masukkan game ini ke Wishlist"):
            tambah_ke_wishlist(st.session_state['username'], row["Game_ID"], row["Judul Game"], row["Gambar"])

    st.markdown("<hr style='margin: 8px 0; border: 0.5px solid #262730;'>", unsafe_allow_html=True)

# Data diskon hanya diambil untuk akun user
if not is_admin:
    with st.spinner("Sedang menyinkronkan data diskon terbaru..."):
        raw_data = fetch_deals(max_pages=2)
    df = process_deals(raw_data)

# ==========================================
# 5. LOGIKA PERPINDAHAN HALAMAN
# ==========================================
# ------------------------------------------
# MENU ADMIN: DAFTAR AKUN USER
# ------------------------------------------
# Diletakkan di luar pengecekan API agar tetap bisa dibuka saat CheapShark gangguan
if is_admin:
    st.title("👥 Daftar Akun User")
    if st.session_state["pesan_admin"]:
        jenis, teks = st.session_state["pesan_admin"]
        st.success(teks) if jenis == "success" else st.error(teks)
        st.session_state["pesan_admin"] = None
    df_user = ambil_daftar_user()

    if df_user is not None:
        if df_user.empty:
            st.info("Belum ada akun user yang terdaftar.")
        else:
            st.metric("Total Akun User", len(df_user))
            daftar_username = list(df_user["Username"])
            cari_user = st.text_input("🔍 Cari username:").strip()
            if cari_user:
                df_user = df_user[df_user["Username"].str.contains(cari_user, case=False, regex=False)]
            if df_user.empty:
                st.info("Username tidak ditemukan.")
            else:
                st.dataframe(
                    df_user,
                    hide_index=True,
                    use_container_width=True,
                    column_config={"Pertanyaan Keamanan": st.column_config.CheckboxColumn("Pertanyaan Keamanan")}
                )

            st.markdown("---")
            st.subheader("🛡️ Jadikan Admin")
            st.caption("Pilih akun user yang akan dijadikan admin. Admin baru dapat mengelola akun user, tetapi tidak dapat memakai fitur diskon dan wishlist.")
            with st.form(key="form_jadikan_admin", clear_on_submit=True):
                akun_dipilih = st.selectbox("Pilih akun:", daftar_username)
                password_admin = st.text_input("Password Anda (konfirmasi):", type="password")
                submit_admin = st.form_submit_button("Jadikan Admin", use_container_width=True)
            if submit_admin:
                if not password_admin:
                    st.warning("⚠️ Masukkan password Anda untuk konfirmasi.")
                elif cek_login(st.session_state["username"], password_admin) != "berhasil":
                    st.error("❌ Password salah.")
                else:
                    sukses, pesan = jadikan_admin(st.session_state["username"], akun_dipilih)
                    st.session_state["pesan_admin"] = ("success" if sukses else "error", pesan)
                    st.rerun()

            st.markdown("---")
            st.subheader("🗑️ Hapus Akun User")
            st.caption("Akun yang dihapus beserta seluruh wishlist-nya tidak dapat dikembalikan. Hanya akun user yang dapat dihapus.")
            with st.form(key="form_hapus_akun", clear_on_submit=True):
                akun_hapus = st.selectbox("Pilih akun yang akan dihapus:", daftar_username)
                yakin_hapus = st.checkbox("Saya yakin ingin menghapus akun ini")
                password_hapus = st.text_input("Password Anda (konfirmasi):", type="password")
                submit_hapus = st.form_submit_button("Hapus Akun", use_container_width=True)
            if submit_hapus:
                if not yakin_hapus:
                    st.warning("⚠️ Centang kotak konfirmasi terlebih dahulu.")
                elif not password_hapus:
                    st.warning("⚠️ Masukkan password Anda untuk konfirmasi.")
                elif cek_login(st.session_state["username"], password_hapus) != "berhasil":
                    st.error("❌ Password salah.")
                else:
                    sukses, pesan = hapus_akun_user(st.session_state["username"], akun_hapus)
                    st.session_state["pesan_admin"] = ("success" if sukses else "error", pesan)
                    st.rerun()
elif df.empty and menu_pilihan != MENU_WISHLIST:
    st.error("⚠️ Gagal memuat data dari API CheapShark. Periksa koneksi internet atau coba kembali beberapa saat lagi.")
else:
    # ------------------------------------------
    # MENU 1: SEMUA DISKON UTAMA
    # ------------------------------------------
    if menu_pilihan == MENU_DISKON:
        st.title("🎯 Daftar Diskon Utama")

        with st.expander("🛠️ Panel Filter Canggih", expanded=True):
            col1, col2 = st.columns(2)
            with col1:
                search_query = st.text_input("🔍 Cari judul game:", "")
            with col2:
                selected_store = st.selectbox("🏬 Filter Toko:", ["Semua Toko"] + list(STORE_MAPPING.values()))

        store_id = STORE_NAME_TO_ID.get(selected_store) if selected_store != "Semua Toko" else None

        if store_id or search_query:
            with st.spinner("Mengambil data dari CheapShark..."):
                raw_filtered = fetch_deals(
                    store_id=store_id,
                    title=search_query or None,
                    max_pages=3,
                )
            df_filtered = process_deals(raw_filtered)
        else:
            df_filtered = df.copy()

        # pastikan judul benar-benar memuat kata kunci (pencarian API bersifat longgar)
        if search_query and not df_filtered.empty:
            df_filtered = df_filtered[
                df_filtered["Judul Game"].str.contains(search_query, case=False, regex=False)
            ]

        st.markdown("---")

        if df_filtered.empty:
            st.info("Tidak ada game yang cocok dengan kriteria filter saat ini.")
        else:
            total_data = len(df_filtered)
            limit_tampil = st.number_input("Tampilkan jumlah game:", min_value=1, max_value=total_data, value=min(100, total_data), step=1)
            df_display = df_filtered.head(limit_tampil)

            tampilkan_header_game()

            for i, (_, row) in enumerate(df_display.iterrows()):
                tampilkan_baris_game(row, i, "btn_wish")

    # ------------------------------------------
    # MENU 2 (USER): WISHLIST
    # ------------------------------------------
    elif menu_pilihan == MENU_WISHLIST:
        st.title("💖 Wishlist Game Incaran")

        db_wishlist = ambil_wishlist(st.session_state['username'])

        if db_wishlist is None:
            st.warning("Wishlist tidak dapat dimuat saat ini. Coba muat ulang halaman.")
        elif db_wishlist.empty:
            st.info(f"Wishlist kamu masih kosong. Silakan tambahkan game incaran dari menu '{MENU_DISKON}'.")
        else:
            st.success(f"Terdapat **{len(db_wishlist)} game** di dalam wishlist pribadi kamu.")

            kolom_per_baris = 3
            for i in range(0, len(db_wishlist), kolom_per_baris):
                cols = st.columns(kolom_per_baris)
                for j, col in enumerate(cols):
                    if i + j < len(db_wishlist):
                        row = db_wishlist.iloc[i + j]
                        game_id_wishlist = row['game_id']

                        with col:
                            st.markdown(f"""
                            <div style="background-color:#1a1a2e; padding:15px; border-radius:10px; border:1px solid #00ffcc; margin-bottom:15px; text-align:center;">
                                <img src="{html.escape(str(row['gambar']))}" style="width:100%; height:120px; object-fit:cover; border-radius:8px; margin-bottom:10px;">
                                <h4 style="color:#ffffff; font-size:16px; margin:0 0 10px 0;">{html.escape(str(row['judul']))}</h4>
                            </div>
                            """, unsafe_allow_html=True)

                            with st.spinner("Mengecek harga live..."):
                                live_data = fetch_game_prices(game_id_wishlist)

                            if live_data is None:
                                st.warning("⚠️ Gagal memuat harga. Coba muat ulang halaman.")
                            elif not live_data.get('deals'):
                                st.info("ℹ️ Saat ini game ini tidak ditawarkan di toko yang didukung.")
                            else:
                                termurah = min(live_data['deals'], key=lambda d: float(d['price']))
                                toko_termurah = STORE_MAPPING.get(str(termurah['storeID']), "Toko Lain")
                                harga_usd = float(termurah['price'])
                                normal_usd = float(termurah.get('retailPrice') or harga_usd)
                                link_redirect = f"https://www.cheapshark.com/redirect?dealID={termurah['dealID']}"

                                if harga_usd == 0:
                                    st.markdown("🎁 **GRATIS!**")
                                elif normal_usd > harga_usd:
                                    persen = round((1 - harga_usd / normal_usd) * 100)
                                    st.markdown(f"🔥 **Sedang diskon {persen}%**")
                                else:
                                    st.markdown("⚪ **Tidak sedang diskon** (harga normal)")

                                st.markdown(f"🏆 Termurah di **{toko_termurah}**")
                                if normal_usd > harga_usd:
                                    st.markdown(f"~~Rp {int(normal_usd * KURS_RUPIAH):,}~~")
                                st.markdown(f"💰 **Rp {int(harga_usd * KURS_RUPIAH):,}**")
                                st.link_button("Link Toko 🔗", link_redirect, use_container_width=True)

                            if st.button("🗑️ Hapus", key=f"del_{game_id_wishlist}_{i+j}", use_container_width=True):
                                hapus_dari_wishlist(st.session_state['username'], game_id_wishlist)
                                st.rerun()

    # ------------------------------------------
    # MENU 3: CARI GAME SERUPA
    # ------------------------------------------
    elif menu_pilihan == MENU_SERUPA:
        st.title("🤖 Cari Alternatif Game Serupa")

        ai_c1, ai_c2 = st.columns(2)
        with ai_c1:
            game_target = st.selectbox("Pilih Game Target:", sorted(df["Judul Game"].unique()))
        with ai_c2:
            ambang = st.slider("Batas Kemiripan (%):", 1, 100, 15)

        if game_target:
            try:
                idx = df[df["Judul Game"] == game_target].index[0]
                tfidf = TfidfVectorizer(stop_words='english')
                tfidf_matrix = tfidf.fit_transform(df["Fitur_Konten"])
                cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

                skor = sorted(list(enumerate(cosine_sim[idx])), key=lambda x: x[1], reverse=True)
                rekomendasi_idx = [i[0] for i in skor if i[0] != idx and i[1] >= ambang/100.0]

                if rekomendasi_idx:
                    df_rek = df.iloc[rekomendasi_idx].head(MAKS_REKOMENDASI)
                    st.caption(f"Menampilkan {len(df_rek)} dari {len(rekomendasi_idx)} game serupa.")
                    tampilkan_header_game()
                    for i, (_, row) in enumerate(df_rek.iterrows()):
                        tampilkan_baris_game(row, i, "btn_wish_rek")
                else:
                    st.info("Tidak ada game yang cukup mirip dengan ambang batas tersebut. Coba turunkan persentase kemiripan.")
            except Exception:
                logger.exception("Terjadi kesalahan")
                st.error("Terjadi kesalahan dalam memproses rekomendasi AI. Silakan coba lagi.")
