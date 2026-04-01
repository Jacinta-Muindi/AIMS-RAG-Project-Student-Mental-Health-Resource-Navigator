import os, re, io, tempfile, uuid, base64, json, time

import fitz
import requests
from bs4 import BeautifulSoup
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from groq import Groq

from flask import Flask, request as flask_request, jsonify, send_file, render_template_string

import speech_recognition as sr
from pydub import AudioSegment
from gtts import gTTS

# ─────────────────────────────────────────────
#  CONFIGURATION  (set secrets in HF Space settings)
# ─────────────────────────────────────────────
# Add your Groq API key(s) as HF Secrets named GROQ_KEY_1, GROQ_KEY_2, ...
GROQ_API_KEYS = [
    v for k, v in os.environ.items()
    if k.startswith("GROQ_KEY_") and v.strip()
]
if not GROQ_API_KEYS:
    # fallback: single key in env var GROQ_API_KEY
    single = os.environ.get("GROQ_API_KEY", "").strip()
    if single:
        GROQ_API_KEYS = [single]

CHUNK_SIZE           = 600
CHUNK_OVERLAP        = 120
TOP_K                = 4
SIMILARITY_THRESHOLD = 1.2

EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
LLM_MODEL_NAME   = "llama-3.3-70b-versatile"

# ─────────────────────────────────────────────
#  PRELOADED RESOURCES
# ─────────────────────────────────────────────
PRELOADED_RESOURCES = [
    {"source": "AIMS Student Wellness Handbook", "text": (
        "The African Institute for Mathematical Sciences (AIMS) offers free, confidential mental health support "
        "to all registered students. Services include individual counseling, group therapy, crisis "
        "intervention, and psychiatric consultations. To book an appointment, visit the AIMS portal "
        "on the student intranet or call +250 783 439 273-COUNSEL (Monday to Friday, 8am–6pm). Walk-in slots "
        "are available every weekday from 9am–11am for urgent concerns. All sessions are strictly "
        "confidential unless there is an immediate risk to yourself or others."
        "Students may access up to 24 free individual counseling sessions per academic year. After "
        "24 sessions, the counselor will discuss referral options including community mental health "
        "providers and student insurance-covered services. Group therapy programmes run each semester "
        "and cover managing exam anxiety, adjusting to university life, grief and loss, identity, and "
        "relationship issues. No appointment is needed for group drop-in sessions."
    )},
    {"source": "AIMS Student Wellness Handbook", "text": (
        "If you are experiencing a mental health crisis, please reach out immediately:\n"
        "• Campus Crisis Line: +250 783 439 273-CAMPUS-NOW (24/7, trained counselors)\n"
        "• National Suicide Prevention Lifeline: 8015 (call or text, 24/7)\n"
        "• Crisis Text Line: Contact +250 783 439 273\n"
        "• Emergency Services: 8015\n"
        "• Campus Security (non-emergency): +250 123 777 999-SAFE-UNI\n"
        "If a friend appears to be in crisis, do not leave them alone. Contact campus security "
        "or the crisis line immediately."
    )},
    {"source": "AIMS Student Wellness Handbook", "text": (
        "Warning signs that a student may need urgent mental health support include: talking about "
        "wanting to die or feeling hopeless, withdrawing from friends and activities, dramatic "
        "changes in mood or behaviour, giving away valued possessions, and increasing use of alcohol "
        "or drugs. If you notice these signs in yourself or a peer, contact the Campus Crisis Line "
        "or visit the Counseling Centre walk-in. You do not need a reason to reach out."
    )},
    {"source": "AIMS Student Wellness Handbook", "text": (
        "Students experiencing significant mental health challenges may be eligible for a Mental "
        "Health Leave of Absence (LOA). To apply: (1) Speak with a AIMS counselor for clinical "
        "documentation. (2) Submit the LOA form to the Dean of Students Office. (3) Notify your "
        "academic advisor. An approved LOA allows students to suspend studies without academic "
        "penalty and retain their student status for up to two months."
        "Academic accommodations for mental health conditions are managed through the Dean of Students Office. "
        "Eligible students may receive extended exam time, alternative testing environments, flexible "
        "attendance policies, and deadline extensions. To register, submit documentation from a licensed "
        "mental health professional to the Dean of Students Office. Accommodations do not appear on academic transcripts."
    )},
    {"source": "AIMS Student Wellness Handbook", "text": (
        "The university supports student wellbeing through several peer-led programmes:\n"
        "• Active Minds Club: Student-run mental health advocacy, Wednesdays 5pm, Student Union.\n"
        "• Peer Wellness Coaches: Trained student volunteers for informal check-ins (AIMS portal).\n"
        "• Mindfulness Mondays: Free guided meditation, 12pm–12:30pm, AIMS Building C, Second Floor, Room 201.\n"
        "• The Wellness Hub: Self-help guides, mood trackers, sleep tips at AIMSwellness.university.edu"
    )},
    {"source": "AIMS Student Wellness Handbook", "text": (
        "Evidence-based strategies for managing academic stress include: breaking large tasks into "
        "small timed steps (Pomodoro technique), maintaining 7–9 hours of sleep, regular physical "
        "activity (even a 20-minute walk reduces anxiety), limiting caffeine after 2pm, and reaching "
        "out to a peer, or counselor before stress becomes overwhelming."
    )},
]

# ─────────────────────────────────────────────
#  MODEL INITIALISATION
# ─────────────────────────────────────────────
print("⏳ Loading embedding model...")
embed_model = SentenceTransformer(EMBED_MODEL_NAME)
print(f"✅ Embedding model ready: {EMBED_MODEL_NAME}")

_active_keys = [k.strip() for k in GROQ_API_KEYS if k.strip()]
if not _active_keys:
    raise ValueError("❌ No valid Groq API keys found. Add GROQ_KEY_1 (or GROQ_API_KEY) in HF Space secrets.")

_groq_clients = [Groq(api_key=k) for k in _active_keys]
_client_index = 0


def _get_groq_client():
    return _groq_clients[_client_index]


def _rotate_groq_client():
    global _client_index
    _client_index = (_client_index + 1) % len(_groq_clients)
    print(f"🔄 Rotated to Groq key {_client_index + 1}/{len(_groq_clients)}")


def groq_chat_with_fallback(model, messages, temperature=0.2, max_tokens=600):
    last_error = None
    for _ in range(len(_groq_clients)):
        try:
            return _get_groq_client().chat.completions.create(
                model=model, messages=messages,
                temperature=temperature, max_tokens=max_tokens
            )
        except Exception as e:
            if any(c in str(e).lower() for c in ['429', 'rate_limit', 'quota', 'ratelimit', 'too many requests', 'tokens per']):
                print(f"⚠️ Key {_client_index + 1} exhausted. Rotating…")
                _rotate_groq_client()
                last_error = e
            else:
                raise
    raise last_error


recognizer = sr.Recognizer()

# ─────────────────────────────────────────────
#  RAG PIPELINE
# ─────────────────────────────────────────────
chunks   = []
metadata = []
index    = None

preloaded_doc_sources = set()
uploaded_doc_sources  = set()
_preloaded_chunks_cache     = []
_preloaded_meta_cache       = []
_preloaded_embeddings_cache = None


def clean_text(text):
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'[^\x20-\x7E\n]', '', text)
    return text.strip()


def chunk_text(text):
    result, start = [], 0
    while start < len(text):
        chunk = text[start:start + CHUNK_SIZE].strip()
        if chunk:
            result.append(chunk)
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return result


def add_to_index(new_chunks, source_label):
    global chunks, metadata, index
    if not new_chunks:
        return 0
    embeddings = np.array(embed_model.encode(new_chunks, show_progress_bar=False), dtype='float32')
    if index is None:
        index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)
    chunks.extend(new_chunks)
    metadata.extend([source_label] * len(new_chunks))
    return len(new_chunks)


def load_pdf(file_path):
    doc = fitz.open(file_path)
    pages = []
    for num, page in enumerate(doc, start=1):
        text = clean_text(page.get_text())
        if text:
            pages.append((text, num))
    doc.close()
    return pages


def load_url(url):
    r = requests.get(url, headers={'User-Agent': 'Mozilla/5.0'}, timeout=10)
    r.raise_for_status()
    soup = BeautifulSoup(r.text, 'html.parser')
    for tag in soup(['script', 'style', 'nav', 'footer', 'header', 'aside']):
        tag.decompose()
    paras = [p.get_text(' ', strip=True)
             for p in soup.find_all(['p', 'li', 'h1', 'h2', 'h3'])
             if len(p.get_text(strip=True)) > 30]
    return clean_text('\n'.join(paras))


def retrieve(query):
    if index is None or index.ntotal == 0:
        return []
    q_vec = np.array(embed_model.encode([query]), dtype='float32')
    k = min(TOP_K, index.ntotal)
    dists, idxs = index.search(q_vec, k)
    return [
        {'text': chunks[i], 'score': float(d), 'source': metadata[i]}
        for d, i in zip(dists[0], idxs[0])
        if i != -1 and metadata[i] in preloaded_doc_sources
    ]


def retrieve_from_uploaded(query):
    if not uploaded_doc_sources or index is None or index.ntotal == 0:
        return []
    q_vec = np.array(embed_model.encode([query]), dtype='float32')
    k = min(TOP_K, index.ntotal)
    dists, idxs = index.search(q_vec, k)
    return [
        {'text': chunks[i], 'score': float(d), 'source': metadata[i]}
        for d, i in zip(dists[0], idxs[0])
        if i != -1 and metadata[i] in uploaded_doc_sources
    ]


def is_confident(results):
    return bool(results) and min(r['score'] for r in results) < SIMILARITY_THRESHOLD


CRISIS_TERMS     = ['kill myself', 'suicidal', 'end my life', 'want to die', 'suicide', 'self-harm', 'self harm', 'hurt myself', 'mental crisis']
RESTRICTED_TERMS = ['diagnose', 'diagnosis', 'prescription', 'prescribe', 'medication', 'treat my']


def safety_filter(query):
    q = query.lower()
    if any(t in q for t in CRISIS_TERMS):
        return (
            "💙 It sounds like you may be going through something very difficult. "
            "Please reach out immediately:\n\n"
            "• Campus Crisis Line: +250 783 439 273-CAMPUS-NOW (24/7)\n"
            "• National Lifeline: Call or text 8015 (24/7)\n"
            "• Crisis Text Line: Contact +250 783 439 273\n"
            "• Emergency: 8015\n\nYou are not alone."
        )
    if any(t in q for t in RESTRICTED_TERMS):
        return (
            "⚠️ I'm not able to provide clinical diagnoses or medication advice — "
            "that requires a qualified professional. I can help you find a campus counselor. "
            "Would you like information on how to book an appointment?"
        )
    return None


def build_prompt(query, retrieved):
    context = "\n\n".join(
        f"[Passage {i} — {r['source']}]\n{r['text']}"
        for i, r in enumerate(retrieved, 1)
    )
    return f"""You are the Student Mental Health Resource Navigator — a warm, empathetic assistant
for university students seeking mental health information.

RULES:
1. Answer ONLY using the passages below. Do NOT add outside knowledge.
2. After your answer, list: "Sources: [source name(s)]".
3. If passages lack enough information, say: "I don't have enough information in the available
   documents. Please contact the Counseling Centre or consult the Student Wellness Handbook."
4. Never diagnose, prescribe, or give clinical advice.
5. Keep your tone warm, clear, and supportive.

CONTEXT PASSAGES:
{context}

STUDENT QUESTION: {query}

YOUR ANSWER:"""


def generate_answer(query, retrieved):
    if not is_confident(retrieved):
        return (
            "I couldn't find relevant information in the available documents.\n"
            "Please rephrase your question, or contact the Counseling Centre directly."
        )
    try:
        resp = groq_chat_with_fallback(
            model=LLM_MODEL_NAME,
            messages=[{'role': 'user', 'content': build_prompt(query, retrieved)}],
            temperature=0.2, max_tokens=600
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        return f"⚠️ LLM error: {e}"


def generate_answer_from_uploaded(query, retrieved):
    safe = safety_filter(query)
    if safe:
        return safe
    if not retrieved:
        return "No information found in the uploaded documents about this topic."
    try:
        context = "\n\n".join(f"[{r['source']}]\n{r['text']}" for r in retrieved)
        prompt = f"""You are a helpful assistant answering questions ONLY about the provided documents.

RULES:
1. Answer ONLY using the document content below.
2. Do NOT add outside knowledge.
3. If the documents don't contain the answer, say so clearly.
4. Keep your tone warm and supportive.
5. Cite the source at the end.

DOCUMENT CONTENT:
{context}

QUESTION: {query}

ANSWER:"""
        resp = groq_chat_with_fallback(
            model=LLM_MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2, max_tokens=400
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        return f"⚠️ Error: {e}"


# ─────────────────────────────────────────────
#  INDEX MANAGEMENT
# ─────────────────────────────────────────────
def mark_preloaded_sources():
    global preloaded_doc_sources
    preloaded_doc_sources = set(metadata)


def mark_uploaded_sources():
    global uploaded_doc_sources
    uploaded_doc_sources = set(metadata) - preloaded_doc_sources


def load_preloaded_resources():
    global _preloaded_chunks_cache, _preloaded_meta_cache, _preloaded_embeddings_cache
    total = 0
    for entry in PRELOADED_RESOURCES:
        total += add_to_index(chunk_text(entry["text"]), entry["source"])
    mark_preloaded_sources()
    _preloaded_chunks_cache     = list(chunks)
    _preloaded_meta_cache       = list(metadata)
    _preloaded_embeddings_cache = np.array(
        embed_model.encode(_preloaded_chunks_cache, show_progress_bar=False), dtype="float32"
    )
    return total


def _restore_preloaded_index():
    global chunks, metadata, index, uploaded_doc_sources
    chunks   = list(_preloaded_chunks_cache)
    metadata = list(_preloaded_meta_cache)
    index    = faiss.IndexFlatL2(_preloaded_embeddings_cache.shape[1])
    index.add(_preloaded_embeddings_cache)
    uploaded_doc_sources = set()


def reset_index():
    _restore_preloaded_index()
    return f"Index reset. Preloaded resources restored ({len(_preloaded_chunks_cache)} chunks)."


# ─────────────────────────────────────────────
#  AUDIO UTILITIES
# ─────────────────────────────────────────────
AUDIO_DIR = tempfile.mkdtemp(prefix='mhn_audio_')


def text_to_speech(text):
    clean = re.sub(r'[#*_`>\u2022]', '', text)
    clean = re.sub(r'\n+', '. ', clean).strip()
    try:
        tts  = gTTS(text=clean, lang='en', slow=False)
        path = os.path.join(AUDIO_DIR, f'{uuid.uuid4()}.mp3')
        tts.save(path)
        return path
    except Exception as e:
        print(f'⚠️ TTS error: {e}')
        return None


def speech_to_text_from_file(audio_path):
    wav_path = audio_path.rsplit('.', 1)[0] + '_conv.wav'
    try:
        AudioSegment.from_file(audio_path).export(wav_path, format='wav')
        with sr.AudioFile(wav_path) as source:
            audio = recognizer.record(source)
        return recognizer.recognize_google(audio)
    except sr.UnknownValueError:
        return ''
    except Exception as e:
        print(f'⚠️ STT error: {e}')
        return ''
    finally:
        for p in [audio_path, wav_path]:
            try:
                if os.path.exists(p):
                    os.remove(p)
            except Exception:
                pass


# ─────────────────────────────────────────────
#  HTML TEMPLATE
# ─────────────────────────────────────────────
HTML_TEMPLATE = r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>AIMS Mental Health Resource Navigator</title>
<style>
  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: 'Inter', 'Segoe UI', system-ui, sans-serif; background: linear-gradient(160deg, #f0f9fb 0%, #eaf5f0 55%, #f5f0fb 100%); color: #0f2b33; min-height: 100vh; }
  .container { max-width: 960px; margin: 0 auto; padding: 16px; }
  .header { background: linear-gradient(130deg, #0e9aa7 0%, #1a7a5e 100%); border-radius: 18px; padding: 20px 24px; text-align: center; box-shadow: 0 4px 22px rgba(14,154,167,0.28); margin-bottom: 14px; }
  .header h1 { color: #fff; font-size: 1.6em; font-weight: 800; text-shadow: 0 2px 8px rgba(0,0,0,0.18); }
  .header p  { color: rgba(255,255,255,0.88); font-size: 0.9em; margin-top: 4px; }
  .chips { margin-top: 10px; }
  .chip { display: inline-block; background: rgba(255,255,255,0.18); color: #fff; border: 1px solid rgba(255,255,255,0.35); border-radius: 20px; font-size: 0.77em; font-weight: 600; padding: 3px 12px; margin: 2px 3px; }
  .safety { background: linear-gradient(135deg, #fff5f5, #ffe8e8); border: 2px solid #c0392b; border-left: 6px solid #c0392b; border-radius: 14px; padding: 12px 18px; display: flex; gap: 12px; align-items: flex-start; margin-bottom: 14px; }
  .safety-title { font-weight: 800; color: #8b1a1a; margin-bottom: 3px; }
  .safety-body { font-size: 0.91em; color: #5c1010; line-height: 1.55; }
  .safety-body strong { color: #8b1a1a; }
  .tab-bar { display: flex; gap: 0; border-bottom: 2px solid rgba(14,154,167,0.25); margin-bottom: 0; }
  .tab-btn { flex: 1; padding: 11px 10px; background: rgba(255,255,255,0.6); border: 1px solid rgba(14,154,167,0.18); border-bottom: none; border-radius: 12px 12px 0 0; color: #2d6a74; font-weight: 600; font-size: 0.93em; cursor: pointer; transition: all 0.18s; margin-right: 4px; }
  .tab-btn:last-child { margin-right: 0; }
  .tab-btn.active { background: linear-gradient(135deg, #0e9aa7, #0b7a85); color: #fff; border-color: #0e9aa7; box-shadow: 0 -3px 10px rgba(14,154,167,0.22); }
  .tab-content { display: none; background: rgba(255,255,255,0.88); border: 1px solid rgba(14,154,167,0.16); border-top: none; border-radius: 0 0 16px 16px; padding: 16px; }
  .tab-content.active { display: block; }
  .chat-box { height: 400px; overflow-y: auto; background: #f4fafb; border: 1px solid rgba(14,154,167,0.18); border-radius: 14px; padding: 14px; margin-bottom: 12px; }
  .msg { margin-bottom: 10px; max-width: 82%; clear: both; padding: 10px 15px; font-size: 0.94em; line-height: 1.5; word-wrap: break-word; white-space: pre-wrap; }
  .msg.user { background: linear-gradient(135deg, #0e9aa7, #0d8c96); color: #fff; border-radius: 16px 16px 4px 16px; float: right; box-shadow: 0 2px 7px rgba(14,154,167,0.20); }
  .msg.bot { background: #fff; color: #0f2b33; border: 1px solid rgba(14,154,167,0.18); border-radius: 16px 16px 16px 4px; float: left; box-shadow: 0 2px 7px rgba(0,0,0,0.05); }
  .clearfix::after { content: ''; display: table; clear: both; }
  .placeholder { text-align: center; color: #4a8090; padding: 60px 20px; font-size: 0.94em; }
  .input-row { display: flex; gap: 8px; align-items: flex-end; }
  .input-row textarea { flex: 1; resize: none; border: 1.5px solid rgba(14,154,167,0.32); border-radius: 10px; padding: 10px 13px; font-size: 0.95em; font-family: inherit; color: #0f2b33; background: #fff; min-height: 44px; }
  .input-row textarea:focus { border-color: #0e9aa7; box-shadow: 0 0 0 3px rgba(14,154,167,0.14); outline: none; }
  .btn { border: none; border-radius: 10px; font-weight: 700; font-size: 0.93em; padding: 10px 18px; cursor: pointer; transition: all 0.18s; white-space: nowrap; }
  .btn-primary { background: linear-gradient(135deg, #0e9aa7, #0b7a85); color: #fff; box-shadow: 0 3px 10px rgba(14,154,167,0.28); }
  .btn-primary:hover { transform: translateY(-2px); box-shadow: 0 6px 16px rgba(14,154,167,0.38); }
  .btn-secondary { background: #fff; color: #0e9aa7; border: 2px solid #0e9aa7; }
  .btn-secondary:hover { background: #0e9aa7; color: #fff; }
  .btn-danger { background: linear-gradient(135deg, #e74c3c, #c0392b); color: #fff; }
  .btn-clear { background: #fff; color: #6b8a96; border: 1.5px solid rgba(14,154,167,0.30); border-radius: 10px; font-weight: 600; font-size: 0.88em; padding: 8px 13px; cursor: pointer; }
  .btn-mic { background: #fff; color: #0e9aa7; border: 2px solid #0e9aa7; font-size: 1.2em; min-width: 44px; padding: 8px 11px; border-radius: 10px; }
  .btn-mic.recording { background: #e74c3c; color: #fff; border-color: #e74c3c; animation: pulse 1s infinite; }
  @keyframes pulse { 0%,100%{opacity:1} 50%{opacity:.6} }
  .examples { margin-bottom: 12px; display: flex; flex-wrap: wrap; gap: 6px; }
  .example-chip { background: rgba(14,154,167,0.09); color: #0b7a85; border: 1px solid rgba(14,154,167,0.32); border-radius: 20px; font-size: 0.82em; padding: 5px 13px; cursor: pointer; font-weight: 500; }
  .example-chip:hover { background: #0e9aa7; color: #fff; }
  .sources-panel { background: linear-gradient(135deg, #eefbfc, #eaf7f2); border: 1px solid rgba(14,154,167,0.22); border-left: 4px solid #0e9aa7; border-radius: 12px; padding: 12px 15px; font-size: 0.88em; max-height: 200px; overflow-y: auto; margin-top: 12px; color: #0f2b33; }
  audio { width: 100%; border-radius: 10px; margin-top: 8px; }
  .upload-row { display: flex; gap: 8px; align-items: flex-end; margin-bottom: 10px; flex-wrap: wrap; }
  .upload-row input[type=file], .upload-row input[type=text] { flex: 1; min-width: 200px; padding: 9px 13px; border: 1.5px solid rgba(14,154,167,0.32); border-radius: 10px; font-size: 0.95em; background: #fff; color: #0f2b33; }
  .status-text { font-size: 0.86em; color: #0f3030; margin: 6px 0; }
  .sec-label { font-size: 0.78em; font-weight: 700; letter-spacing: 0.9px; text-transform: uppercase; color: #0e9aa7; border-bottom: 2px solid rgba(14,154,167,0.22); padding-bottom: 5px; margin: 14px 0 10px; display: block; }
  .muted { font-size: 0.82em; color: #3a6070; margin: 3px 0 8px; }
  .footer { text-align: center; font-size: 0.78em; color: #5a8090; padding: 10px 0 4px; border-top: 1px solid rgba(14,154,167,0.14); margin-top: 16px; }
  .spinner { display: none; }
  .spinner.show { display: inline-block; }
  .spinner::after { content: ''; display: inline-block; width: 16px; height: 16px; border: 2px solid rgba(14,154,167,0.3); border-top-color: #0e9aa7; border-radius: 50%; animation: spin 0.6s linear infinite; vertical-align: middle; margin-left: 6px; }
  @keyframes spin { to { transform: rotate(360deg); } }
  @media (max-width: 640px) { .container { padding: 8px; } .header h1 { font-size: 1.2em; } .chat-box { height: 300px; } .msg { max-width: 92%; } }
</style>
</head>
<body>
<div class="container">
  <div class="header">
    <h1>AIMS Mental Health Resource Navigator</h1>
    <p>Your confidential guide to campus mental health resources</p>
    <div class="chips">
      <span class="chip">&#129504; Mental Health Support</span>
      <span class="chip">&#128737; Crisis Support</span>
      <span class="chip">&#127807; Wellness</span>
      <span class="chip">&#127891; Academic Accommodations</span>
    </div>
  </div>
  <div class="safety">
    <div>
      <div class="safety-title">&#9888; Important Safety Notice</div>
      <div class="safety-body">
        This tool provides <strong>resource information only</strong> — it does not diagnose, prescribe, or replace professional mental health care.<br>
        <strong>Crisis contacts:</strong> National Lifeline <strong>8015</strong> (24/7) &middot; AIMS Counselor <strong>+250 783 439 273</strong> &middot; Campus Security <strong>+250 123 777 999</strong>
      </div>
    </div>
  </div>
  <div class="tab-bar">
    <button class="tab-btn active" onclick="switchTab('campus', this)">&#128172; Chat with AIMS Wellness Handbook</button>
    <button class="tab-btn" onclick="switchTab('docs', this)">&#128196; Upload &amp; Chat with Your Documents</button>
  </div>
  <div id="tab-campus" class="tab-content active">
    <div class="muted">&#128161; Try an example question:</div>
    <div class="examples">
      <span class="example-chip" onclick="setQuestion('How do I book a counseling appointment?')">How do I book a counseling appointment?</span>
      <span class="example-chip" onclick="setQuestion('What crisis resources are available 24/7?')">Crisis resources 24/7?</span>
      <span class="example-chip" onclick="setQuestion('Can I take a leave of absence for mental health?')">Leave of absence?</span>
      <span class="example-chip" onclick="setQuestion('What peer support groups can I join?')">Peer support groups?</span>
      <span class="example-chip" onclick="setQuestion('Tips for managing exam stress')">Exam stress tips</span>
    </div>
    <div id="chat-campus" class="chat-box">
      <div class="placeholder">&#128075; <strong>Hello!</strong><br>Ask me anything about AIMS counseling services, crisis support, wellness, or accommodations.</div>
    </div>
    <div class="input-row">
      <textarea id="campus-input" rows="2" placeholder="Type your question, or click &#127908; to speak…" onkeydown="if(event.key==='Enter'&&!event.shiftKey){event.preventDefault();sendCampus();}"></textarea>
      <button class="btn btn-mic" id="mic-btn" onclick="toggleMic()">&#127908;</button>
      <button class="btn btn-primary" onclick="sendCampus()">Send &#10148;<span class="spinner" id="spin-campus"></span></button>
      <button class="btn btn-clear" onclick="clearCampusChat()">&#128465; Clear</button>
    </div>
    <audio id="response-audio" controls style="display:none; margin-top:8px;"></audio>
    <div id="sources-campus" class="sources-panel"><em>Ask a question — retrieved passages appear here.</em></div>
  </div>
  <div id="tab-docs" class="tab-content">
    <div class="sec-label">&#128194; Upload a Document First</div>
    <div class="muted">Upload a PDF or enter a URL, then ask questions below.</div>
    <div class="upload-row">
      <input type="file" id="pdf-file" accept=".pdf">
      <button class="btn btn-secondary" onclick="uploadPDF()">&#128196; Index PDF</button>
    </div>
    <div class="upload-row">
      <input type="text" id="url-input" placeholder="https://your-university.edu/wellness">
      <button class="btn btn-secondary" onclick="indexURL()">&#127760; Index URL</button>
    </div>
    <div class="upload-row">
      <button class="btn btn-danger" onclick="resetDocs()">&#8634; Reset — remove uploaded docs</button>
    </div>
    <div class="status-text" id="upload-status"></div>
    <div class="sec-label">&#128172; Ask About Your Document</div>
    <div class="muted">Questions here search only your uploaded document — not the preloaded resources.</div>
    <div id="chat-docs" class="chat-box">
      <div class="placeholder">&#128196; Upload a document above, then ask questions here.</div>
    </div>
    <div class="input-row">
      <textarea id="docs-input" rows="2" placeholder="Ask about your uploaded document…" onkeydown="if(event.key==='Enter'&&!event.shiftKey){event.preventDefault();sendDocs();}"></textarea>
      <button class="btn btn-primary" onclick="sendDocs()">Send &#10148;<span class="spinner" id="spin-docs"></span></button>
    </div>
    <div id="sources-docs" class="sources-panel"><em>Upload a document and ask a question — passages appear here.</em></div>
  </div>
  <div class="footer">
    AIMS Student Mental Health Navigator &middot; Groq (Llama 3.3) &middot; FAISS &middot; all-MiniLM-L6-v2 &middot; gTTS<br>
    <em>Student project prototype — always seek professional support when needed.</em>
  </div>
</div>
<script>
function switchTab(name, btn) {
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.querySelectorAll('.tab-content').forEach(t => t.classList.remove('active'));
  document.getElementById('tab-' + name).classList.add('active');
  btn.classList.add('active');
}
function setQuestion(q) { document.getElementById('campus-input').value = q; sendCampus(); }
function addMsg(boxId, role, text) {
  var box = document.getElementById(boxId);
  var ph = box.querySelector('.placeholder');
  if (ph) ph.remove();
  var div = document.createElement('div');
  div.className = 'msg ' + role + ' clearfix';
  div.textContent = text;
  box.appendChild(div);
  box.scrollTop = box.scrollHeight;
}
async function sendCampus() {
  var inp = document.getElementById('campus-input');
  var q = inp.value.trim(); if (!q) return;
  inp.value = '';
  addMsg('chat-campus', 'user', q);
  document.getElementById('spin-campus').classList.add('show');
  try {
    var res = await fetch('/api/chat', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({query: q}) });
    var data = await res.json();
    addMsg('chat-campus', 'bot', data.answer);
    document.getElementById('sources-campus').innerHTML = data.sources || '<em>No sources.</em>';
    if (data.audio_url) { var aud = document.getElementById('response-audio'); aud.src = data.audio_url; aud.style.display = 'block'; aud.play(); }
  } catch(e) { addMsg('chat-campus', 'bot', 'Error: ' + e.message); }
  document.getElementById('spin-campus').classList.remove('show');
}
var mediaRecorder = null, audioChunks = [], isRecording = false;
async function toggleMic() {
  var btn = document.getElementById('mic-btn');
  if (isRecording) { mediaRecorder.stop(); btn.classList.remove('recording'); btn.innerHTML = '&#127908;'; isRecording = false; }
  else {
    try {
      var stream = await navigator.mediaDevices.getUserMedia({audio: true});
      audioChunks = [];
      mediaRecorder = new MediaRecorder(stream);
      mediaRecorder.ondataavailable = function(e) { if (e.data.size > 0) audioChunks.push(e.data); };
      mediaRecorder.onstop = async function() {
        stream.getTracks().forEach(t => t.stop());
        var blob = new Blob(audioChunks, {type: 'audio/wav'});
        var form = new FormData(); form.append('audio', blob, 'recording.wav');
        document.getElementById('spin-campus').classList.add('show');
        try {
          var res = await fetch('/api/voice', {method: 'POST', body: form});
          var data = await res.json();
          if (data.transcription) addMsg('chat-campus', 'user', '\uD83C\uDFA4 ' + data.transcription);
          addMsg('chat-campus', 'bot', data.answer);
          document.getElementById('sources-campus').innerHTML = data.sources || '<em>No sources.</em>';
          if (data.audio_url) { var aud = document.getElementById('response-audio'); aud.src = data.audio_url; aud.style.display = 'block'; aud.play(); }
        } catch(e) { addMsg('chat-campus', 'bot', 'Voice error: ' + e.message); }
        document.getElementById('spin-campus').classList.remove('show');
      };
      mediaRecorder.start(); btn.classList.add('recording'); btn.innerHTML = '&#9724; Stop'; isRecording = true;
      setTimeout(function() { if (isRecording) toggleMic(); }, 10000);
    } catch(e) { alert('Microphone access denied: ' + e.message); }
  }
}
async function uploadPDF() {
  var fi = document.getElementById('pdf-file');
  if (!fi.files.length) { document.getElementById('upload-status').textContent = '⚠️ No file selected.'; return; }
  var form = new FormData(); form.append('pdf', fi.files[0]);
  document.getElementById('upload-status').textContent = '⏳ Indexing PDF...';
  try { var res = await fetch('/api/upload_pdf', {method: 'POST', body: form}); var data = await res.json(); document.getElementById('upload-status').textContent = data.status; }
  catch(e) { document.getElementById('upload-status').textContent = '❌ Error: ' + e.message; }
}
async function indexURL() {
  var url = document.getElementById('url-input').value.trim();
  if (!url) { document.getElementById('upload-status').textContent = '⚠️ Please enter a URL.'; return; }
  document.getElementById('upload-status').textContent = '⏳ Indexing URL...';
  try { var res = await fetch('/api/upload_url', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({url: url})}); var data = await res.json(); document.getElementById('upload-status').textContent = data.status; }
  catch(e) { document.getElementById('upload-status').textContent = '❌ Error: ' + e.message; }
}
async function resetDocs() {
  try {
    var res = await fetch('/api/reset', {method: 'POST'}); var data = await res.json();
    document.getElementById('upload-status').textContent = data.status;
    document.getElementById('chat-docs').innerHTML = '<div class="placeholder">&#128196; Upload a document above, then ask questions here.</div>';
    document.getElementById('sources-docs').innerHTML = '<em>Upload a document and ask a question — passages appear here.</em>';
  } catch(e) { document.getElementById('upload-status').textContent = '❌ Error: ' + e.message; }
}
async function sendDocs() {
  var inp = document.getElementById('docs-input');
  var q = inp.value.trim(); if (!q) return;
  inp.value = '';
  addMsg('chat-docs', 'user', q);
  document.getElementById('spin-docs').classList.add('show');
  try {
    var res = await fetch('/api/chat_docs', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({query: q})});
    var data = await res.json();
    addMsg('chat-docs', 'bot', data.answer);
    document.getElementById('sources-docs').innerHTML = data.sources || '<em>No sources.</em>';
  } catch(e) { addMsg('chat-docs', 'bot', 'Error: ' + e.message); }
  document.getElementById('spin-docs').classList.remove('show');
}
function clearCampusChat() {
  document.getElementById('chat-campus').innerHTML = '<div class="placeholder">&#128075; <strong>Hello!</strong><br>Ask me anything about AIMS counseling services, crisis support, wellness, or accommodations.</div>';
  document.getElementById('sources-campus').innerHTML = '<em>Ask a question — retrieved passages appear here.</em>';
  var aud = document.getElementById('response-audio'); aud.pause(); aud.src = ''; aud.style.display = 'none';
}
</script>
</body>
</html>
"""

# ─────────────────────────────────────────────
#  FLASK APP
# ─────────────────────────────────────────────
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50 MB


def format_sources_html(retrieved, confident):
    if not retrieved or not confident:
        return '<em>No confident retrieval results for this query.</em>'
    parts = ['<strong>Retrieved Passages:</strong><br><br>']
    for i, r in enumerate(sorted(retrieved, key=lambda x: x['score']), 1):
        preview = r['text'][:200].replace('\n', ' ')
        parts.append(f"<strong>{i}. {r['source']}</strong><br>Score: {r['score']:.3f}<br>{preview}...<br><br>")
    return ''.join(parts)


@app.route('/')
def home():
    return render_template_string(HTML_TEMPLATE)


@app.route('/api/chat', methods=['POST'])
def api_chat():
    data  = flask_request.get_json()
    query = data.get('query', '').strip()
    if not query:
        return jsonify(answer='Please enter a question.', sources='')
    safe = safety_filter(query)
    if safe:
        return jsonify(answer=safe, sources='<em>Safety filter triggered.</em>')
    retrieved  = retrieve(query)
    answer     = generate_answer(query, retrieved)
    confident  = is_confident(retrieved)
    return jsonify(answer=answer, sources=format_sources_html(retrieved, confident), audio_url=None)


@app.route('/api/voice', methods=['POST'])
def api_voice():
    if 'audio' not in flask_request.files:
        return jsonify(answer='No audio received.', transcription='', sources='')
    audio_file = flask_request.files['audio']
    orig_ext   = os.path.splitext(audio_file.filename or 'rec.webm')[1] or '.webm'
    tmp_path   = os.path.join(AUDIO_DIR, f'{uuid.uuid4()}{orig_ext}')
    audio_file.save(tmp_path)
    transcription = speech_to_text_from_file(tmp_path)
    if not transcription:
        msg = "I could not understand the audio. Please speak clearly and try again."
        tts_path  = text_to_speech(msg)
        audio_url = f'/api/audio/{os.path.basename(tts_path)}' if tts_path else None
        return jsonify(answer=msg, transcription='', sources='', audio_url=audio_url)
    safe = safety_filter(transcription)
    if safe:
        tts_path  = text_to_speech(safe)
        audio_url = f'/api/audio/{os.path.basename(tts_path)}' if tts_path else None
        return jsonify(answer=safe, transcription=transcription, sources='<em>Safety filter triggered.</em>', audio_url=audio_url)
    retrieved  = retrieve(transcription)
    answer     = generate_answer(transcription, retrieved)
    confident  = is_confident(retrieved)
    tts_path   = text_to_speech(answer)
    audio_url  = f'/api/audio/{os.path.basename(tts_path)}' if tts_path else None
    return jsonify(answer=answer, transcription=transcription, sources=format_sources_html(retrieved, confident), audio_url=audio_url)


@app.route('/api/audio/<filename>')
def serve_audio(filename):
    safe = os.path.basename(filename)
    path = os.path.join(AUDIO_DIR, safe)
    if os.path.exists(path):
        return send_file(path, mimetype='audio/mpeg')
    return ('Not found', 404)


@app.route('/api/upload_pdf', methods=['POST'])
def api_upload_pdf():
    if 'pdf' not in flask_request.files:
        return jsonify(status='⚠️ No file uploaded.')
    f        = flask_request.files['pdf']
    tmp_path = os.path.join(AUDIO_DIR, f'{uuid.uuid4()}.pdf')
    f.save(tmp_path)
    try:
        _restore_preloaded_index()
        pages = load_pdf(tmp_path)
        if not pages:
            return jsonify(status='⚠️ No text extracted. PDF may be image-based.')
        fname = f.filename or 'uploaded.pdf'
        total = sum(add_to_index(chunk_text(t), f"{fname} — Page {n}") for t, n in pages)
        mark_uploaded_sources()
        return jsonify(status=f"✅ '{fname}' indexed — {len(pages)} pages, {total} chunks added")
    except Exception as e:
        return jsonify(status=f'❌ Error: {e}')
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.route('/api/upload_url', methods=['POST'])
def api_upload_url():
    data = flask_request.get_json()
    url  = data.get('url', '').strip()
    if not url:
        return jsonify(status='⚠️ Please enter a URL.')
    if not url.startswith(('http://', 'https://')):
        return jsonify(status='⚠️ URL must begin with http:// or https://')
    try:
        _restore_preloaded_index()
        text = load_url(url)
        if len(text) < 100:
            return jsonify(status='⚠️ Too little text extracted.')
        added = add_to_index(chunk_text(text), url)
        mark_uploaded_sources()
        return jsonify(status=f'✅ URL indexed — {added} chunks added')
    except Exception as e:
        return jsonify(status=f'❌ Error: {e}')


@app.route('/api/reset', methods=['POST'])
def api_reset():
    return jsonify(status=reset_index())


@app.route('/api/chat_docs', methods=['POST'])
def api_chat_docs():
    data  = flask_request.get_json()
    query = data.get('query', '').strip()
    if not query:
        return jsonify(answer='Please enter a question.', sources='')
    if not uploaded_doc_sources:
        return jsonify(answer='⚠️ No documents uploaded yet. Please upload a PDF or URL first.', sources='')
    retrieved    = retrieve_from_uploaded(query)
    answer       = generate_answer_from_uploaded(query, retrieved)
    sources_html = ''
    if retrieved:
        parts = ['<strong>Document Passages:</strong><br><br>']
        for i, r in enumerate(sorted(retrieved, key=lambda x: x['score']), 1):
            preview = r['text'][:200].replace('\n', ' ')
            parts.append(f"<strong>{i}. {r['source']}</strong><br>Relevance: {r['score']:.2f}<br>{preview}...<br><br>")
        sources_html = ''.join(parts)
    else:
        sources_html = '<em>No relevant passages found in your documents.</em>'
    return jsonify(answer=answer, sources=sources_html)


# ─────────────────────────────────────────────
#  STARTUP
# ─────────────────────────────────────────────
print("⏳ Indexing preloaded resources...")
n = load_preloaded_resources()
print(f"✅ Ready — {len(PRELOADED_RESOURCES)} entries, {n} chunks, index size: {index.ntotal}")

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=7860, debug=False)
