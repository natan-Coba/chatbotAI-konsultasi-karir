import streamlit as st
from google import genai
from PIL import Image
import numpy as np
import pypdf
from sklearn.metrics.pairwise import cosine_similarity
import io
import time
import os

# --- 0. Konfigurasi Halaman dan Judul Utama ---
st.set_page_config(
    page_title="Konseling Karir Pribadi AI",
    layout="centered"
)

st.title("💼 Konseling Karir Pribadi AI")
st.markdown("Pilih mode di sidebar untuk memulai konseling karir Anda!")

# --- 0.1 Inisialisasi Session State ---
if "messages" not in st.session_state:
    st.session_state.messages = {} 
if "client" not in st.session_state:
    st.session_state.client = None
if "chat_session" not in st.session_state:
    st.session_state.chat_session = None
if "pdf_data" not in st.session_state:
    st.session_state.pdf_data = {"chunks": [], "embeddings": None}
if "current_pdf_name" not in st.session_state:
    st.session_state.current_pdf_name = None

# --- 0.2 Fungsi Reset Chat ---
def reset_chat(current_mode):
    """Mengatur ulang riwayat pesan dan sesi chat Gemini untuk konseling karir."""
    st.session_state.messages[current_mode] = []
    if current_mode == "💬 Konsultasi Karir Umum":
        st.session_state.chat_session = None
    st.toast(f"Mode chat {current_mode} telah direset!", icon="🗑️")

# --- 0.3 Fungsi Pemrosesan PDF (CV) ---
@st.cache_resource(show_spinner="Memproses CV (Membaca dan Membuat Embeddings)...")
def process_pdf_and_create_embeddings(pdf_file, _client):
    """Membaca PDF, membaginya menjadi chunks, dan membuat embeddings untuk analisis CV."""
    
    try:
        text_content = ""
        text_chunks = [] 
        
        reader = pypdf.PdfReader(pdf_file)
        for page in reader.pages:
            extracted_text = page.extract_text()
            if extracted_text:
                 text_content += extracted_text + "\n\n"
            
        if not text_content.strip():
            st.error("Gagal mengekstrak teks dari PDF. Pastikan isinya adalah teks yang dapat dipilih.")
            return [], None
            
        CHUNK_SIZE = 2000
        text_chunks = [text_content[i:i + CHUNK_SIZE] for i in range(0, len(text_content), CHUNK_SIZE)]
        
        st.info(f"Ditemukan {len(text_chunks)} bagian teks. Mulai membuat embeddings...")
        
        embeddings_list = []
        BATCH_SIZE = 50 
        
        for i in range(0, len(text_chunks), BATCH_SIZE):
            batch_chunks = text_chunks[i:i + BATCH_SIZE]
            
            result = _client.models.embed_content( 
                model='text-embedding-004', 
                contents=batch_chunks, 
            )

            for content_embedding in result.embeddings:
                embeddings_list.append(content_embedding.values) 
            
        embeddings_array = np.array(embeddings_list)
        
        st.success("Pemrosesan CV selesai! CV siap untuk dianalisis.")
        return text_chunks, embeddings_array
    
    except Exception as e:
        st.error(f"Terjadi kesalahan pada pemrosesan CV: {e}")
        return [], None


# --- 1. Sidebar untuk Konfigurasi dan Mode Seleksi ---
with st.sidebar:
    st.header("⚙️ Konfigurasi")
    
    gemini_api_key = st.text_input(
        "Masukkan Gemini API Key Anda:",
        type="password",
        key="gemini_api_input"
    )

    if gemini_api_key and st.session_state.client is None:
        try:
            st.session_state.client = genai.Client(api_key=gemini_api_key)
            st.success("Koneksi Gemini berhasil!")
        except Exception as e:
            st.error(f"Gagal menghubungkan ke Gemini: {e}")
            st.session_state.client = None
    elif not gemini_api_key and st.session_state.client is not None:
        st.session_state.client = None

    # Pemilihan Mode Konseling Karir
    st.header("✨ Pilih Mode Konseling Karir")
    mode = st.radio(
        "Pilih mode konsultasi Anda:",
        ("💬 Konsultasi Karir Umum", "📸 Analisis Lowongan Pekerjaan (Vision)", "📄 Analisis CV (PDF)"),
        key="mode_selection"
    )

    if mode not in st.session_state.messages:
        st.session_state.messages[mode] = []

    # Tombol Reset Chat
    st.button("🔄 Reset Chat", on_click=lambda: reset_chat(mode))

    st.markdown("---")
    st.markdown("Dapatkan [Gemini API Key di Google AI Studio](https://makersuite.google.com/app/apikey).")


# --- 2. Logika Utama: Tampilkan Chat dan Proses Input ---
if st.session_state.client:
    client = st.session_state.client
    
    for message in st.session_state.messages[mode]:
        with st.chat_message(message["role"]):
            if "image" in message and message["image"] is not None:
                st.image(message["image"], caption="Foto Lowongan Pekerjaan", width=250)
            st.markdown(message["content"])


    # --- Mode 1: Analisis Lowongan Pekerjaan (Vision) ---
    if mode == "📸 Analisis Lowongan Pekerjaan (Vision)":
        
        uploaded_image = st.file_uploader("Unggah Foto Lowongan Pekerjaan Anda:", type=["jpg", "jpeg", "png"], key="vision_uploader")
        
        if uploaded_image:
            st.image(Image.open(uploaded_image), caption="Foto Lowongan Pekerjaan Anda", width=250)

        prompt = st.chat_input("Apa yang ingin Anda ketahui tentang lowongan pekerjaan ini?")

        if prompt and uploaded_image:
            with st.chat_message("user"):
                image_to_display = Image.open(uploaded_image)
                st.image(image_to_display, caption="Lowongan Pekerjaan", width=250)
                st.markdown(prompt)
                
            st.session_state.messages[mode].append({"role": "user", "content": prompt, "image": Image.open(uploaded_image)})

            with st.chat_message("assistant"):
                with st.spinner("AI sedang menganalisis lowongan pekerjaan..."):
                    try:
                        vision_prompt = f"Berdasarkan gambar lowongan pekerjaan ini, berikan saya saran tentang keterampilan yang dibutuhkan dan bagaimana mempersiapkan diri untuk posisi ini. Instruksi pengguna: {prompt}"

                        response = client.models.generate_content(
                            model='gemini-2.5-flash',
                            contents=[vision_prompt, Image.open(uploaded_image)]
                        )
                        st.markdown(response.text)
                        st.session_state.messages[mode].append({"role": "assistant", "content": response.text})

                    except Exception as e:
                        error_msg = f"Terjadi kesalahan saat pemrosesan gambar: {e}"
                        st.error(error_msg)
                        st.session_state.messages[mode].append({"role": "assistant", "content": error_msg})


    # --- Mode 2: Analisis CV (PDF) ---
    elif mode == "📄 Analisis CV (PDF)":
        
        uploaded_pdf = st.file_uploader("Unggah CV Anda dalam format PDF:", type="pdf", key="pdf_uploader")
        
        if uploaded_pdf and (uploaded_pdf.name != st.session_state.current_pdf_name):
            st.session_state.pdf_data["chunks"], st.session_state.pdf_data["embeddings"] = \
                process_pdf_and_create_embeddings(uploaded_pdf, client) 
            st.session_state.current_pdf_name = uploaded_pdf.name
            st.session_state.messages[mode] = [{"role": "assistant", "content": f"CV '{uploaded_pdf.name}' telah diolah! Sekarang, tanyakan saran atau analisis tentang CV Anda."}]
        
        
        if st.session_state.pdf_data["embeddings"] is not None:
            
            if not st.session_state.messages[mode]:
                st.session_state.messages[mode].append({"role": "assistant", "content": f"CV '{st.session_state.current_pdf_name}' telah diolah! Sekarang, tanyakan saran atau analisis tentang CV Anda."})
            
            prompt = st.chat_input("Tanyakan analisis atau saran mengenai CV Anda...")

            if prompt:
                st.session_state.messages[mode].append({"role": "user", "content": prompt})
                with st.chat_message("user"):
                    st.markdown(prompt)

                with st.spinner("Menganalisis CV Anda..."):
                    query_embedding_result = client.models.embed_content(
                        model='text-embedding-004',
                        contents=[prompt], 
                    )
                    
                    query_embedding = np.array([query_embedding_result.embeddings[0].values]) 

                    similarities = cosine_similarity(query_embedding, st.session_state.pdf_data["embeddings"])
                    top_indices = np.argsort(similarities[0])[::-1][:3]
                    
                    retrieved_chunks = [st.session_state.pdf_data["chunks"][i] for i in top_indices]
                    context = "\n\n--KONTEKS CV--\n\n" + "\n\n".join(retrieved_chunks)
                
                with st.chat_message("assistant"):
                    with st.spinner("Memberikan saran analisis CV..."):
                        rag_prompt = f"""
                        Anda adalah asisten analisis CV yang memberi saran tentang bagaimana meningkatkan CV berdasarkan KONTEKS CV yang diberikan.
                        Jawab pertanyaan pengguna di bawah ini dengan memberikan rekomendasi yang relevan.

                        KONTEKS CV:
                        ---
                        {context}
                        ---

                        PERTANYAAN PENGGUNA: {prompt}
                        """
                        
                        response = client.models.generate_content(
                            model='gemini-2.5-flash',
                            contents=rag_prompt
                        )
                        st.markdown(response.text)
                        st.session_state.messages[mode].append({"role": "assistant", "content": response.text})

        elif uploaded_pdf is None:
            st.info("Unggah CV Anda dalam format PDF di atas untuk mengaktifkan mode Analisis CV.")

    # --- Mode 3: Konsultasi Karir Umum ---
    elif mode == "💬 Konsultasi Karir Umum":
        
        def get_chat_session(client):
            if st.session_state.chat_session is None:
                system_instruction = (
                    "Anda adalah Asisten Konseling Karir yang membantu pengguna mengembangkan karir mereka. "
                    "Bantu pengguna dengan memberikan saran tentang pencarian pekerjaan, keterampilan yang dibutuhkan, atau cara meningkatkan CV mereka."
                )
                st.session_state.chat_session = client.chats.create(
                    model='gemini-2.5-flash',
                    config=genai.types.GenerateContentConfig(system_instruction=system_instruction)
                )
                st.session_state.messages[mode].append({"role": "assistant", "content": "Halo! Masukkan pertanyaan atau diskusikan tentang karir Anda."})
            return st.session_state.chat_session

        chat = get_chat_session(client)

        if prompt := st.chat_input("Masukkan pertanyaan atau diskusi tentang karir Anda:"):
            
            st.session_state.messages[mode].append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                with st.spinner("Asisten Karir AI sedang memberikan saran..."):
                    try:
                        response = chat.send_message(prompt)
                        st.markdown(response.text)
                        st.session_state.messages[mode].append({"role": "assistant", "content": response.text})
                    
                    except Exception as e:
                        error_message = f"Terjadi kesalahan: {e}. Coba reset chat atau cek API Key Anda."
                        st.error(error_message)
                        st.session_state.messages[mode].append({"role": "assistant", "content": error_message})

else:
    st.info("Masukkan **Gemini API Key** Anda di sidebar **Konfigurasi** untuk mengaktifkan chatbot.")
