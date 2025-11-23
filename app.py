# app.py — FINAL 100% WORKING: Greetings & Thanks ONLY!
import streamlit as st
from astrapy import DataAPIClient
from astrapy.constants import VectorMetric
from astrapy.info import CollectionDefinition, CollectionVectorOptions
from sentence_transformers import SentenceTransformer
import google.generativeai as genai
import hashlib
import PyPDF2
import datetime
import re

st.set_page_config(page_title="PDF QA Chatbot", page_icon="book", layout="wide")

@st.cache_resource
def load_everything():
    client = DataAPIClient(st.secrets["ASTRA_DB_APPLICATION_TOKEN"])
    db = client.get_database_by_api_endpoint(st.secrets["ASTRA_DB_API_ENDPOINT"])
    
    if "users" not in db.list_collection_names():
        db.create_collection("users")
    
    if "pdfs" not in db.list_collection_names():
        db.create_collection("pdfs")
    
    embedder = SentenceTransformer('sentence-transformers/all-mpnet-base-v2')
    genai.configure(api_key=st.secrets["GEMINI_API_KEY"])
    gemini = genai.GenerativeModel('gemini-2.5-flash')
    
    return db, embedder, gemini

db, embedder, gemini = load_everything()

def hash_password(pwd):
    return hashlib.sha256(pwd.encode()).hexdigest()

# Login / Signup (unchanged)
if "user_id" not in st.session_state:
    st.title("PDF Question Answering System")
    tab1, tab2 = st.tabs(["Login", "Sign Up"])

    with tab1:
        email = st.text_input("Email", key="login_email")
        pwd = st.text_input("Password", type="password", key="login_pwd")
        if st.button("Login"):
            user = db.get_collection("users").find_one({"email": email, "password": hash_password(pwd)})
            if user:
                st.session_state.user_id = user["_id"]
                st.session_state.name = user.get("name", "User")
                st.rerun()
            else:
                st.error("Wrong email/password")

    with tab2:
        name = st.text_input("Full Name")
        email = st.text_input("Email", key="signup_email")
        pwd = st.text_input("Password", type="password", key="signup_pwd")
        if st.button("Create Account"):
            if db.get_collection("users").find_one({"email": email}):
                st.error("Email exists")
            else:
                db.get_collection("users").insert_one({
                    "_id": email,
                    "name": name,
                    "email": email,
                    "password": hash_password(pwd)
                })
                st.success("Account created! Login now.")
                st.balloons()

else:
    st.sidebar.success(f"Logged in: {st.session_state.name}")
    if st.sidebar.button("Logout"):
        st.session_state.clear()
        st.rerun()

    user_id = st.session_state.user_id
    pdfs_coll = db.get_collection("pdfs")

    # Load PDFs
    user_pdfs = list(pdfs_coll.find({"user_id": user_id}))
    pdf_names = [pdf["filename"] for pdf in user_pdfs]

    st.sidebar.header("Your PDFs")
    
    uploaded = st.sidebar.file_uploader("Upload New PDF", type="pdf")
    if uploaded and st.sidebar.button("Add PDF"):
        with st.spinner("Processing..."):
            filename = uploaded.name
            clean_filename = re.sub(r'[^a-zA-Z0-9_]', '_', filename.split('.')[0])
            user_hash = hashlib.md5(user_id.encode()).hexdigest()[:8]
            timestamp = int(datetime.datetime.now().timestamp())
            coll_name = f"c_{user_hash}_{clean_filename}_{timestamp}"[:48]
            
            if coll_name not in db.list_collection_names():
                vector_options = CollectionVectorOptions(dimension=768, metric=VectorMetric.COSINE)
                collection_def = CollectionDefinition(vector=vector_options)
                db.create_collection(coll_name, definition=collection_def)

            coll = db.get_collection(coll_name)

            reader = PyPDF2.PdfReader(uploaded)
            text = ""
            for page in reader.pages:
                if page.extract_text():
                    text += page.extract_text() + " "
            
            # Extract author
            author = "Unknown"
            try:
                info = reader.metadata
                if info and info.author:
                    author = info.author
            except:
                pass

            chunks = []
            for i in range(0, len(text), 700):
                chunk = text[i:i + 1000]
                if len(chunk.strip()) > 100:
                    chunks.append(chunk.strip())
            
            vectors = embedder.encode(chunks).tolist()
            documents = [{"$vector": vec, "text": chunk} for vec, chunk in zip(vectors, chunks)]
            coll.insert_many(documents)
            
            pdfs_coll.insert_one({
                "_id": coll_name,
                "user_id": user_id,
                "filename": filename,
                "author": author,
                "collection": coll_name,
                "uploaded_at": datetime.datetime.now().isoformat(),
                "messages": []
            })
            st.sidebar.success(f"Added: {filename} by {author}")
            st.rerun()

    # SELECT PDF
    selected_pdf_name = st.sidebar.selectbox("Choose a PDF to chat with", [""] + pdf_names)
    
    if selected_pdf_name:
        selected_pdf = next(p for p in user_pdfs if p["filename"] == selected_pdf_name)
        coll_name = selected_pdf["collection"]
        coll = db.get_collection(coll_name)
        messages = selected_pdf.get("messages", [])
        author = selected_pdf.get("author", "Unknown")
        
        st.title(f"Chat with: {selected_pdf_name}")
        st.caption(f"Author: {author}")
        if st.button("Delete this PDF"):
            pdfs_coll.delete_one({"_id": selected_pdf["_id"]})
            db.drop_collection(coll_name)
            st.success("PDF deleted")
            st.rerun()

        for msg in messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        if prompt := st.chat_input("Ask about this PDF..."):
            prompt_lower = prompt.lower().strip()

            # ONLY GREETINGS → PREDEFINED ANSWER
            if any(prompt_lower == g for g in ["hello", "hi", "hey", "kuzuzangpo", "kuzu zangpo", "namaste", "good morning", "good afternoon", "good evening"]):
                answer = "Kuzuzangpo la! 🙏 How can I help you with this PDF today?"
                messages.append({"role": "assistant", "content": answer})
                st.markdown(answer)

            # ONLY THANK YOU → PREDEFINED ANSWER
            elif any(t in prompt_lower for t in ["thank you", "thanks", "thank u", "dhanyabad", "tashi delek"]):
                answer = "You're very welcome la! 😊 Happy to help!"
                messages.append({"role": "assistant", "content": answer})
                st.markdown(answer)

            # AUTHOR QUESTION
            elif any(a in prompt_lower for a in ["who is the author", "author", "who wrote", "writer"]):
                answer = f"This PDF was written by **{author}**."
                messages.append({"role": "assistant", "content": answer})
                st.markdown(answer)

            # ALL OTHER QUESTIONS → SEARCH PDF (NORMAL QA)
            else:
                messages.append({"role": "user", "content": prompt})
                with st.chat_message("user"):
                    st.markdown(prompt)

                with st.chat_message("assistant"):
                    with st.spinner("Searching this PDF..."):
                        q_vec = embedder.encode([prompt]).tolist()[0]
                        cursor = coll.find(sort={"$vector": q_vec}, limit=6)
                        results = list(cursor)
                        context = "\n\n".join([r["text"] for r in results if "text" in r])

                        if not context.strip():
                            answer = "I couldn't find relevant information in this PDF."
                        else:
                            response = gemini.generate_content(
                                f"Answer using ONLY this text:\n\n{context}\n\nQuestion: {prompt}\nAnswer:"
                            )
                            answer = response.text.strip()

                    st.markdown(answer)
                    messages.append({"role": "assistant", "content": answer})
            
            # SAVE MESSAGES
            pdfs_coll.update_one({"_id": selected_pdf["_id"]}, {"$set": {"messages": messages}})

    else:
        st.info("Upload a PDF to start chatting!")

st.markdown("---")
st.caption("Built with love by Group3 — Kuzuzangpo la!")